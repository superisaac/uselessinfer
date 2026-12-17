# M3: Engine Core + KV Options

Milestone plan for M3 of [`initiative.md`](initiative.md) (§6.9, §6.10, §8, §9). It fixes the interfaces and the test
list before the code is written; the "As built" section at the end is filled in when the milestone lands.

## 1. Goal and starting point

Turn the single-stream `Runner` into an engine that serves many sequences at once, and make the KV cache a
configuration instead of a code path:

- **Engine.** Requests are queued, scheduled under a per-step token budget (running sequences first, then waiting ones
  in FCFS order, long prompts in chunks), preempted by recompute when the cache is full, sampled with a complete
  sampler, and finished by stop token, length or context limit. `run --parallel N` drives N requests at once.
- **KV options.** Layout (contiguous / paged) x element type (f16 / bf16 / f32 / q8_0 / q4_0, K and V separately) x
  window (full / sliding) are chosen by `KVConfig`; the attention kernel does not change. Hybrid models (some layers
  sliding, some full) are supported through KV groups.

Already in place from M1/M2 and reused as is: `KVLayer` and `AttnMeta` (block table, `ctx_len`, `q_start`, `window`),
the CPU attention that walks block tables and only reads the blocks inside the window, and `kv_write` through the
format table. What is missing is everything above them: block accounting, scheduling, multi-sequence batches, the q4_0
encoder, the sampler's remaining stages, and the options plumbing.

Acceptance (initiative §9) and the §8 targets:

| Item | Target |
|---|---|
| Concurrency | greedy outputs of concurrent requests are identical to running each alone (token for token, and the logits bit for bit on the CPU backend) |
| Preemption | outputs after a preemption and recovery are identical to uninterrupted ones |
| BlockPool / Manager | random operation sequences keep ref counts, the free queue and the tables consistent |
| KV option matrix | layout x dtype x window x chunking x threads, end to end against the single-stream runner; against the f64 oracle for every dtype and window |
| Throughput | 8 concurrent requests >= 3x one stream (SmolLM2 Q8_0 tg); paged overhead vs. contiguous < 3% |

Not in M3: prefix cache and tiers (M6), Metal (M4), MoE (M5), HTTP and threads around the engine (M6), stop *strings*
(they need detokenized text; M6), speculative decoding, copy-on-write (see 2.2: not needed before the prefix cache).

## 2. Design

### 2.1 KV specs, groups and the plan (`src/kv/spec.zig`)

```zig
pub const KVSpec = union(enum) {
    full: struct { n_kv_heads: u32, dk: u32, dv: u32 },
    sliding: struct { n_kv_heads: u32, dk: u32, dv: u32, window: u32 },
    // reserved: mla, state
};

pub const KVConfig = struct {
    layout: enum { contiguous, paged } = .paged,
    block_size: u32 = 16, // paged only; contiguous uses one block of max_model_len per sequence
    dtype_k: DType = .f16, // f32 / f16 / bf16 / q8_0 / q4_0
    dtype_v: DType = .f16,
    window: u32 = 0, // attend to at most this many recent tokens in every layer (0: what the model says); lossy
    budget: union(enum) { fraction: f32, bytes: usize, n_blocks: u32 } = .{ .fraction = 0.5 },
};
```

- Layers with equal specs form a **KV group** and share one block table and one `BlockPool`. A model reports one
  `KVSpec` per layer (`Decoder.kvSpecs`); a plain llama has one group, a gemma-style hybrid has two.
- `plan(gpa, specs, cfg, limits, memory_bytes)` groups the layers, applies the window override, and sizes every pool.
  A group needs at most `max_num_seqs x max_blocks_per_seq` blocks, where `max_blocks_per_seq` is
  `ceil(max_model_len / block_size)` for full attention and
  `min(that, ceil((window + max_num_batched_tokens) / block_size) + 1)` for a sliding window (the live span of a
  sequence during one chunk). A `fraction` or `bytes` budget never allocates more than that need; when it is smaller,
  the groups are scaled down proportionally to their need in bytes, but never below one sequence's worst case
  (`error.BudgetTooSmall` if even that does not fit). `n_blocks` is taken literally for every group.
- `bytes/token = sum_layers n_kv_heads * (rowBytes(dtype_k, dk) + rowBytes(dtype_v, dv))` (the §6.9 table).

### 2.2 BlockPool and Manager (`src/kv/block_pool.zig`, `src/kv/manager.zig`)

- `BlockPool`: `n` blocks, ids `0 .. n-1`; per block a ref count and the links of an intrusive doubly-linked free queue
  (O(1) unlink). `allocate()` pops the head (the least recently freed block) and sets the count to 1; `release(id)`
  drops a reference and appends the block to the tail when the count reaches 0; `touch(id)` takes an additional
  reference (a free block leaves the queue). Releasing a sequence appends its blocks in reverse order, so the newest
  block is reused first (the order the prefix cache of M6 wants; harmless until then).
- **No reserved null block.** vLLM reserves block 0 so that kernels may read table entries outside the window. Our
  kernels never read them (the attention op validates and reads only the blocks of the attended range), so the
  contract of `AttnMeta.block_table` is: *entries outside the attended range are ignored and may hold any value; the
  manager writes 0*. This saves a block of storage per group, which for a contiguous layout would otherwise double
  the cache of a single stream.
- **No copy-on-write.** Tables are append-only and only *full* blocks are ever shared (by the prefix cache of M6, and
  a fork recomputes the partial tail), so a shared block is never written. The ref counts are the whole mechanism.
- `Manager` owns one pool per group and, per sequence slot and group, a block table (`blocks` + `first_live`: entries
  below it were released by the window):

```zig
pub fn open(m) ?SeqId // claim a sequence slot (null when max_seqs are in use)
pub fn close(m, seq) void // release every block, newest first
pub fn trim(m, seq, n_computed) void // sliding groups: release the blocks wholly before the window of position n_computed
pub fn canGrow(m, seq, n_tokens) bool // can every group's table cover positions [0, n_tokens)?
pub fn grow(m, seq, n_tokens) error{OutOfBlocks}!void // all groups or none
pub fn fillTable(m, seq, group, out: []i32) usize // table entries for the device, 0 for released ones
pub fn slot(m, seq, group, pos) u32 // table[pos / bs] * bs + pos % bs
```

  The earliest key a sequence will ever need again is `n_computed + 1 - window` (the first token of the next step),
  so `trim` releases block `b` when `(b + 1) * block_size <= n_computed + 1 - window`. A contiguous layout has one
  block per sequence, so `trim` has nothing to release there: the window only saves compute.

### 2.3 Store (`src/kv/store.zig`)

`Store.init(gpa, be, plan, ...)` allocates K and V buffers per layer with `n_blocks(group) x block_size` slots of the
layer's group and exposes `layers: []KVLayer` (indexed by model layer) and `layer_group: []u32`. Slot `s` is in block
`s / block_size`. The `q4_0` encoder (`quantizeRow`, following the format definition: scale `max / -8` taken from the
signed maximum, nibbles `min(15, trunc(x / d + 8.5))`) is new; `kv_write` already encodes through the format table.

### 2.4 Model side (`decoder.zig`, `arch.zig`, `hparams.zig`)

- `Batch` carries, per KV group, `{ slots, meta }` (slot mapping and block tables differ per group; `meta.window` too).
  At most `max_groups = 4` groups. `forward` takes a `KVView { layers, layer_group }` and uses the inputs of the layer's
  group for its `kv_write` and `attention`.
- `HParams.sliding_window` (`{arch}.attention.sliding_window`, 0 when absent) and `Arch.swa_pattern: u32 = 0`:
  0 = no layer slides (llama, whatever the file says), 1 = every layer slides, `n > 1` = layer `i` is full attention
  when `(i + 1) % n == 0` and slides otherwise (gemma2: 2, gemma3: 6). `Decoder.kvSpecs` turns that into the per-layer
  specs. No registered architecture uses it yet; tests build their own `Arch` value for the hybrid case.

### 2.5 Executor and Runner (`src/engine/executor.zig`, `runner.zig`)

`Executor` runs one step for any set of sequences: given `SeqStep { seq, tokens, pos0, want_logits }` entries and the
`Manager` it builds the flat `tokens` / `pos`, the per-group `slots` and block tables, `q_start`, `ctx_len` and
`logits_idx`, uploads them, records `Decoder.forward`, submits, syncs and returns one logits row per sequence that
asked for one. Staging memory and the workspace are sized at init from the limits (no allocation per step).
`Runner` stays as the single-stream API (`eval`, `reset`) used by `bench` and as the "each alone" reference of the
tests; it is now a one-sequence contiguous `Manager` plus an `Executor`, and gains the KV options (`dtype_k`,
`dtype_v`, `window`).

### 2.6 Requests and scheduler (`src/engine/request.zig`, `scheduler.zig`)

A request has `tokens` (prompt, then everything generated), `n_computed` (tokens whose KV is in the cache), a status
and its sampler. **Prefill, decode and recompute are the same thing**: every step computes
`min(tokens.len - n_computed, budget)` new tokens of a request, and a token is sampled only when that reaches the end
of `tokens`. Chunked prefill and recompute after a preemption need no extra code.

`schedule()` (vLLM v1 order): with `budget = max_num_batched_tokens`,

1. each running request, in admission order, takes `min(pending, budget)` tokens; `trim`, then `grow`. If the pools
   cannot cover it, the **last** running request is preempted (`close`, `n_computed = 0`, pushed to the *front* of the
   waiting queue) and the allocation is retried; if the victim is the request itself, scheduling of running requests
   stops;
2. only when nothing was preempted in this step, waiting requests are admitted FCFS while budget, a free sequence slot
   and blocks remain; the last one is truncated by the budget; a head that does not fit blocks the queue.

The oldest running request can always preempt every other one, and a pool holds at least one full-length sequence
(the plan guarantees it), so some request always finishes: no livelock. `schedule` reports `error.NoProgress` rather
than spinning if work exists but nothing could be scheduled.

### 2.7 Sampler (`src/engine/sampler.zig`)

Per-request state is `Params` + a PRNG; the scratch memory (candidates, penalty counters, a penalized copy of the
logits) is shared by all requests of an engine (`Scratch`). Order, as llama.cpp: penalties, then top-k, top-p, min-p,
temperature, then the draw; `temp <= 0` is argmax of the penalized logits.

- `repetition_penalty` (divide positive / multiply negative logits) over prompt and output; `presence_penalty` and
  `frequency_penalty` (OpenAI semantics) over the output. Counting is O(tokens) per sample, only when enabled.
- `logprobs`: the log-probability of the sampled token and of the top N tokens, from the raw logits (before penalties
  and temperature), accumulated in f64.

### 2.8 Engine (`src/engine/engine.zig`)

```zig
pub const Options = struct {
    max_num_seqs: u32 = 8,
    max_num_batched_tokens: u32 = 512,
    max_model_len: u32,
    kv: KVConfig = .{},
    memory_bytes: usize = 0, // what `kv.budget.fraction` refers to; 0 asks the system
    observer: ?Observer = null, // sees every logits row that is sampled (debug options, tests)
};
pub fn create(gpa, be, dec, o) !*Engine // internals point at each other, so the engine lives on the heap
pub fn add(e, prompt: []const u32, p: RequestParams) !RequestId
pub fn abort(e, id) void
pub fn step(e) !void // schedule, execute, sample; the events of the step are in `e.events()`
pub fn hasWork(e) bool
```

`Event { id, token, logprob, top, finish }` is emitted for every sampled token; the stop token is included (the
consumer decides what to print) and carries `finish = .stop`. `RequestParams { max_tokens, sampling, stop_ids,
logprobs }`. `Stats` counts steps, prefill and decode tokens, preemptions and the peak batch, so tests and `bench`
can assert on them.

### 2.9 CLI

- `run`: now on the engine. New options `--parallel N`, `--kv-layout`, `--kv-dtype-k`, `--kv-dtype-v`,
  `--kv-block-size`, `--kv-window`, `--min-p`, `--repeat-penalty`, `--presence-penalty`, `--frequency-penalty`. One
  request streams as before; N > 1 prints each request's text when all are done, then aggregate speed. The debug
  options (`--logits-stats`, `--logits-at`, `--prompt-ids`) keep working through the observer, so
  `tools/compare_generate.py` is unchanged.
- `bench`: `--parallel N` runs the tg (and pp) tests as N concurrent requests through the engine and reports aggregate
  tokens/s; `--kv-layout`, `--kv-dtype-*`, `--kv-block-size` apply to that path. Without `--parallel` it measures the
  `Runner` exactly as in M2, so the M2 numbers stay comparable.

## 3. Tests

Unit tests next to the code, end-to-end tests in `tests/engine_e2e.zig`, kernel conformance in `tests/conformance.zig`.

- **BlockPool:** FIFO reuse order; reverse release order; `touch` of a free block unlinks it; a random sequence of
  allocate / release / touch against a model (ref counts, free set) with the full invariant check after every
  operation (queue links in both directions, `n_free`, no block both free and referenced).
- **Manager:** tables grow append-only and slots follow `table[pos / bs] * bs + pos % bs`; `grow` is atomic across
  groups (a failing group leaves the others untouched); `trim` releases exactly the blocks wholly before the window,
  never one that a later position still reads; `close` returns the pool to full; two sequences never share a block;
  a random mix of open / grow / trim / close across a hybrid (full + sliding) plan keeps every pool consistent.
- **Plan:** the §6.9 bytes-per-token table (OLMoE-like 128 KiB, Qwen3-30B-A3B-like 96 KiB at f16), grouping of a
  hybrid pattern, proportional scaling, `BudgetTooSmall`, contiguous = one block per sequence, the window override.
- **Scheduler (fake model, no forward pass):** the budget is never exceeded; prompts are chunked; running requests go
  before waiting ones; FCFS; preemption takes the youngest and requeues at the front; a finished request releases its
  blocks; random workloads on a tight pool all finish within a bounded number of steps (property test).
- **Sampler:** min-p, repetition / presence / frequency penalties against hand-computed values, logprobs against an f64
  reference, determinism per seed, greedy with penalties, parameter validation.
- **Quantized KV:** the q4_0 encoder against an independent oracle quantizer (bytes) and its round-trip error bound;
  `kv_write` + `attention` conformance for f32, f16, q8_0 and q4_0 caches (with released out-of-window table entries
  set to -1 to prove they are never read).
- **Engine end to end** (tiny generated models, CPU): concurrent requests == each alone through `Runner` (tokens and
  logits bit-identical) over layout {contiguous, paged bs 1/3/4/16} x dtype {f16/f16, f32/f32, q8_0/q8_0, q4_0/q4_0,
  q8_0/f16} x window {0, 7} x chunk budget {3, 64} x threads {1, 3}; a pool tight enough to force preemptions (asserted
  through `Stats`) changes nothing, greedy and seeded sampling; a sliding window bounds the blocks a long sequence
  holds; a hybrid arch (two groups) matches the f64 oracle with per-layer windows; stop ids, `max_tokens`, context
  limit, abort, input errors; Runner against the f64 oracle for every KV dtype and window.
- **Against llama.cpp** (model-gated, local): SmolLM2 Q8_0 with 4 concurrent requests equals the golden single-request
  text; `compare_generate.py` is unchanged and still passes.

## 4. Steps

Each step ends green (`zig build test`, `fmt-check`).

1. q4_0 encoder; conformance of attention over quantized caches and released table entries.
2. `kv/spec.zig` (plan), `block_pool.zig`, `manager.zig` with their tests.
3. `Store` over a plan; `Decoder` groups (`Batch`, `KVView`, `kvSpecs`), `HParams.sliding_window`, `Arch.swa_pattern`.
4. `Executor`; `Runner` rebuilt on it (existing tests stay green and prove nothing regressed); Runner KV options.
5. Sampler (`Scratch`, min-p, penalties, logprobs).
6. `Request`, `Scheduler` with the fake-model tests; `Engine`.
7. `tests/engine_e2e.zig`: the option matrix, preemption, hybrid.
8. CLI: `run` on the engine, `--parallel` and the KV options; `bench --parallel`.
9. Measure; docs (AGENTS.md, README, initiative.md: tick M3 and "As built"), this file's "As built".

## 5. Acceptance

```bash
zig build test && zig build fmt-check && zig build -Dtarget=x86_64-linux
USELESSINFER_MODELS=<dir> zig build test -Doptimize=ReleaseFast
zig build -Doptimize=ReleaseFast
zig-out/bin/uselessinfer run -m SmolLM2-135M-Instruct-Q8_0.gguf -p "The capital of France is" -n 32 --temp 0 --parallel 8
zig-out/bin/uselessinfer bench -m SmolLM2-135M-Instruct-Q8_0.gguf -p 512 -n 128 -r 5 --parallel 1
zig-out/bin/uselessinfer bench -m SmolLM2-135M-Instruct-Q8_0.gguf -p 512 -n 128 -r 5 --parallel 8
python3 -I tools/compare_generate.py SmolLM2-135M-Instruct-Q8_0.gguf -n 32 --direct
```

If a performance target is missed, report the measured number and the profile in "As built" and name the next
optimization; do not weaken the target silently.

## 6. Risks and open questions

| Risk | Mitigation |
|---|---|
| Logits are not bit-identical between a batch and a single stream (a kernel whose float order depends on the batch) | The tests compare bits on purpose; the M2 kernels are designed batch-invariant, and a failure names the op to fix. Tolerances are a last resort and would have to be justified in "As built" |
| Preemption thrash on a very tight pool | The oldest request always progresses (2.6); `Stats.preemptions` is reported by `run` / `bench` so thrash is visible |
| Table upload cost grows with context for sliding windows (released entries are still sent as 0) | `n_seqs x max_blocks` i32 per group per step is tens of KB at 100k tokens; trimming the leading zeros with an offset is a later optimization |
| Quantized-KV attention runs the scalar reference path (no SIMD for q8_0 / q4_0) | Correct first; a dedicated path is on the §8 optimization list. `bench` reports the cost |
| A hybrid model needs a per-layer window that the generic decoder does not know | `Arch.swa_pattern` covers the known families; anything else is a new `Arch` field, not a scheduler change |

## 7. As built

Everything in the scope landed; the acceptance commands of section 5 pass. The M3 targets of initiative.md section 8 are
met, the throughput one with a small margin (below).

**Tests.** `zig build test`: 193 tests, 186 pass and 7 are model-gated skips; with `USELESSINFER_MODELS` 190 pass and the
3 skips are llama.cpp's vocabulary-only files, which are not on this machine. The engine tests are in
`tests/engine_e2e.zig` on a shared `tests/engine_harness.zig` (a request, its trace, the single-stream reference, and a
driver that checks the block pools after every step). What they establish, all by comparing bits (tokens and the logits
they were sampled from) with the same requests run alone on a `Runner`:

- 200 configurations of layout x cache types x window x chunk budget x threads, four requests of which one waits for a
  slot, two of them sampled (min-p, top-k, repetition penalty);
- preemption: four pools (full and sliding, block sizes 2, 3, 4), greedy and sampled, with `Stats.preemptions > 0` and
  more tokens computed than there are tokens (the recomputation) asserted; and a mixed run with stop ids, token and
  context limits, an abort while waiting and one in the middle, on the smallest legal pool;
- a sliding window bounds the pool to 5 blocks for a 55-token sequence of 14;
- a hybrid model (two groups, `swa_pattern = 2`) against the f64 oracle with per-layer windows (below 1e-4 of the largest
  logit; the same oracle without windows differs by more than 1e-2, so the windows are really tested), and the same model
  squeezed into a pool that preempts in both groups;
- eight random workloads (random prompts, sampling, block size, chunk budget, pool size, cache types, window);
- the runner against the f64 oracle for eight K/V type pairs and two windows;
- SmolLM2 Q8_0 (model-gated): four concurrent requests, chunked prompts, one sampled, equal to each alone, and the golden
  prompt's tokens are llama.cpp's.

Deliberately broken code was caught: a `trim` that releases a block one position early fails six of the engine tests, a
preemption that keeps `n_computed` aborts four on the scheduler's assertions, and a q4_0 encoder with a different rounding
constant fails the conformance suite. The 20 000-operation random tests of `BlockPool` and `Manager` and the 40 random
workloads of the scheduler's fake-model tests are unit tests next to the code.

**Speed** (SmolLM2-135M Q8_0, M2 Max, 8 threads, ReleaseFast, `bench -p 512 -n 128 -r 5`):

| Path | pp512 t/s | tg128 t/s |
|---|---|---|
| single-stream runner | 1809 +- 11 | 330 +- 13 |
| engine, 1 request, paged | 1835 +- 22 | 319 +- 17 |
| engine, 8 requests, paged (aggregate) | 1730 +- 17 | 991 +- 20 |

- *Concurrency.* 8 requests give 3.1x one request (3.06 to 3.13 in four alternating rounds of the final build; 2.95 to 3.13
  before the greedy argmax was vectorized, which gained 4 to 6%). The target is 3x, so the margin is thin. The profile of a
  decode step shows where batching stops paying: the matmul amortizes well (88 us per call for 8 tokens, 39 for one), the
  `act_mul` call does not (34 us against 7: its 8192-element chunks put 12288 elements on two threads), nor does the
  sampler's work per request. Smaller `act_mul` chunks were tried and reverted: the thread hand-off (about 10 us per
  parallel region) made the single-token step slower, which raised the ratio only because the baseline got worse. The
  next optimization is cheaper small parallel regions (or fusing `act_mul` into the gate/up matmul), not finer chunks.
- *Paged against contiguous.* No measurable overhead: four alternating rounds give paged 1786 / 335 and contiguous
  1756 / 331 (pp / tg), within the noise of 1 to 2%.
- *M2 not regressed.* Alternating runs of the M2 commit and this one on the runner path: pp 1795 / 1740 / 1684 against
  1833 / 1729 / 1658, tg 327 / 317 / 338 against 324 / 327 / 338; the machine drifts by more than the difference. The two
  binaries print identical greedy ids and the same logit sum (-160649.430240) for the golden prompt.
- *Quantized caches.* With 8 requests a q8_0 cache gives 762 t/s and q4_0 755, against 991 for f16: attention over a
  quantized cache runs the scalar reference path. A SIMD path for q8_0 and q4_0 is the next optimization there.

**Oracle.** `compare_generate.py --direct` on SmolLM2 Q8_0 is unchanged from M2: largest logit difference 0.4222, greedy
tokens equal up to token 11, where a near-tie of 0.0098 decides (the section 7 rule).

**Deviations from the design above.**

- *No null block.* A pool has no reserved block 0: that would double the memory of a contiguous cache with one
  sequence. A table entry that was released is written as 0, and the contract of `AttnMeta.block_table` is that entries
  outside the attended range are ignored and may hold anything. The conformance suite poisons them with -1 to prove it.
- *No copy-on-write.* Only full blocks are ever shared (by the prefix cache, M6) and tables are append-only, so a block
  that is written is never shared. `BlockPool.touch` is there for sharing; parallel sampling and beam search would need a copy.
- *The hash index is M6's.* `BlockPool` keeps the free queue and the reference counts; the hash chain arrives with the
  prefix cache, where its design is easier to judge. The same goes for prefix matching in `Manager`.
- *Budget.* `Budget.fraction` is a fraction of the memory for the KV cache alone (weights and workspace are not
  subtracted), and `fraction` and `bytes` never allocate more than `max_num_seqs x max_live_blocks`; `n_blocks` is taken
  literally per group. A budget that cannot hold one full-length sequence is `error.BudgetTooSmall`.
- *Sliding windows.* A sequence holds at most `min(table_len, ceil((window + max_num_batched_tokens) / block_size) + 1)`
  blocks of such a group; `Manager.trim` releases block `b` once `(b + 1) * block_size <= n_computed + 1 - window`.
  `KVConfig.window` is a lossy override that makes every layer slide (a layer with a smaller window keeps it).
  `Arch.swa_pattern` says which layers slide (0 none, 1 all, `n` all but each `n`-th); no registered architecture uses it
  yet, the tests build their own `Arch` value.
- *Scheduler.* No request is admitted in a step that preempted; the head of the waiting queue blocks the ones behind it
  (FCFS), and `error.NoProgress` reports work that does not fit, which a valid plan makes impossible.
- *Sampler.* Order: penalties, top-k, top-p, min-p, temperature, draw. The repetition penalty (Hugging Face, vLLM)
  covers the prompt and the output; presence and frequency penalties (OpenAI) cover the output only. Logprobs come from the
  raw logits, accumulated in f64. A stop token is reported with `finish = .stop`; stop *strings* wait for M6.
- *Numerics.* Batch invariance held without a single tolerance: every comparison between an engine and a solo run is
  bit for bit. Against the f64 oracle a model with Q8_0 weights and four layers differs by 1e-2 of the largest logit where
  one with f32 weights differs by 1e-4 (a quantized activation on a rounding boundary flips in one pipeline and not in
  the other), so the hybrid test uses f32 weights.
- *CLI.* `run` goes through the engine: `--parallel`, the `--kv-*` options, `--min-p` and the three penalties are new, `-b`
  is the token budget of a step over all requests, the default context is the prompt plus `-n` (within the model's
  context and 4096), and `-n 0` still evaluates the prompt for the debug options. `bench --parallel N` measures the
  engine; without it `bench` keeps the runner path so that M2's numbers stay comparable. `zig build test` takes
  `-Dtest-filter=<name>`.
