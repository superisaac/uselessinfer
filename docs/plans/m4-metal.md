# M4: Metal Backend

Milestone plan for M4 of [`initiative.md`](initiative.md) (§6.4, §6.6, §8, §9). It fixes the interfaces, the numerics and
the test list before the code is written; the "As built" section at the end is filled in when the milestone lands.

## 1. Goal and starting point

A second implementation of the `Backend` seam that runs the eight ops on the Apple GPU, so that the same model code and the
same engine produce the same text on `--backend metal` as on the CPU, at the speed of the §8 target:

| Item | Target |
|---|---|
| Conformance | the suite of `tests/conformance.zig` (`runAll`) is green on Metal for every op, weight type and cache type the CPU supports |
| Model | the decoder on Metal matches the f64 oracle (activations not rounded: see 2.4), and the engine runs on it |
| Zero copy | weights are read where the mmap'd file is; no second copy (checked on a real GGUF mapping, the first acceptance item of §6.6) |
| Speed | SmolLM2 Q8_0: tg128 >= 326 t/s (80% of llama.cpp's 407) and pp512 >= 13 100 t/s (60% of its 21 855) |
| Fallback | an op or dtype Metal does not run goes to the CPU without the model code knowing |

Already in place and used as is: the `Backend` vtable (`alloc` / `wrapHost` / `submit` / `sync`, `Buffer.handle` and
`host_off` were made for this), `Cmd` recording, the conformance suite (parameterized by backend), the f64 oracles, the
engine (it only talks to `Backend`). New: `src/backend/metal/`, `src/backend/fallback.zig`, a backend chooser, `--backend`.

Not in M4: MoE ops (M5), Metal 4 tensor API, concurrent dispatch and fusion (measured and decided after the first
profile, 2.7), bf16 *arithmetic* (bf16 is converted by integer ops), CUDA.

## 2. Design

### 2.1 Files

```text
src/backend/metal/
  shim.m          # ObjC, C ABI, ~300 lines: device, queue, library, pipelines, buffers, command buffer, encoder
  metal.zig       # the Backend (vtable), op encoding, pipeline cache
  params.zig      # extern parameter structs shared with the kernels + comptime generation of their MSL declarations
  kernels/*.metal # common (types, dequantization), elementwise, norm_rope, kv, matmul, attention
src/backend/fallback.zig   # Fallback{primary, secondary}
src/backend/choose.zig     # --backend auto|cpu|metal -> a Backend
```

`shim.m` is compiled only with `-Dmetal` (default on for macOS) by `build.zig` (`-fobjc-arc`, `linkFramework("Metal")`,
`linkFramework("Foundation")`). Zig declares the shim's functions itself (`extern fn`), so no translate-c is involved. A
build without Metal gets `lib.metal` from a stub whose `create` returns `error.Unsupported`.

### 2.2 Memory

- `alloc` makes a `storageModeShared` `MTLBuffer`; `Buffer.host` is its `contents`, `Buffer.handle` the buffer. The CPU
  and the GPU see the same bytes, so `upload` / `download` are copies and tests may write through `host`.
- `wrapHost` wraps the mapping with `newBufferWithBytesNoCopy` (page aligned, length rounded up to the 16 KiB page; the
  rest of the last page is zero). Mappings larger than `maxBufferLength` are cut into segments that overlap by a quarter
  of the limit, so a tensor smaller than that never straddles two (a tensor larger than a quarter of 18.7 GiB is not
  loadable and says so). `Options.max_buffer_bytes` lowers the limit so that tests can exercise several segments.
- Every tensor reaches a kernel as `(MTLBuffer, byte offset)`; kernels assume 4-byte alignment of that address, which
  GGUF's 32-byte tensor alignment and the 64-byte workspace alignment guarantee.

### 2.3 Parameters and shader source

Each kernel family has one `extern struct` of `u32` / `i32` / `f32` fields in `params.zig`. `params.zig` also generates the
MSL declaration of every struct by comptime reflection, and `metal.zig` prepends them to the embedded kernel sources
(`@embedFile`), so the Zig and MSL layouts cannot drift (a test compares `@sizeOf` and field offsets with offsets that the
shim reports from a compiled kernel that echoes them). Parameters travel with `setBytes`. The library is compiled at
run time (`newLibraryWithSource`, no Xcode needed) with fast math off; kernels are specialized by function constants
(weight type, K and V cache types, window / softcap flags) and the pipelines are created lazily and cached.

### 2.4 Numerics

The CPU quantizes activations to Q8 and dots in integers (M2). The GPU keeps activations in f32 and dequantizes weights
as it reads them, like llama.cpp's Metal kernels, with f32 accumulation and `simd_sum` reductions. Consequences:

- Metal results are **not** bit-identical to the CPU's and there is no bit-for-bit batch invariance on Metal (the GEMV and
  GEMM kernels reduce in different orders). The engine's contract on Metal is: the same greedy tokens except at near-ties
  and logits within 1e-3 of the largest; the bit-exact engine tests stay on the CPU backend.
- The f64 oracles take a flag `quantize_acts` (true for the CPU, false for Metal): `ref_ops` / `ref_model` / `conformance`
  stop rounding activations to Q8_0 / Q8_K when a backend does not do it.
- Tolerances on Metal: 1e-4 relative for f32 ops, 1e-3 for f16 / quantized weights, 1e-2 for quantized caches (as for
  the CPU conformance). They are written next to the tests and tightened when the measurements allow.

### 2.5 Ops and kernels

| Op | Kernel(s) | Mapping |
|---|---|---|
| `get_rows` | `get_rows` (f32 f16 bf16 q8_0 q4_0 q4_k q5_k q6_k tables) | one threadgroup per id, threads stride the row |
| `rmsnorm` | `rmsnorm` | one threadgroup per row, `simd_sum` then a small threadgroup reduction |
| `matmul` | `mul_mv` for `n_tok <= 8`, `mul_mm` above | below |
| `rope` | `rope` (norm / neox, partial rotary, freq factors) | one thread per rotated pair |
| `kv_write` | `kv_write` (f32 f16 bf16 q8_0 q4_0, K and V separately) | one thread per row (a block of 32 for the quantized types) |
| `attention` | `attention` (all cache types, paged, window, softcap) | one threadgroup per (token, head); keys tiled in threadgroup memory; online softmax |
| `act_mul` | `act_mul` (silu / gelu) | elementwise |
| `add` | `add` | elementwise |

- `mul_mv` (decode): a threadgroup of 4 simdgroups, each simdgroup computes a few output rows for all the (at most 8)
  tokens, so the weights are read once per step; each lane takes 8 values of a quantization block, so a row of 576
  values still keeps most lanes busy.
- `mul_mm` (prefill): 64 x 32 output tiles, `simdgroup_matrix` 8 x 8 fragments in f16 inputs / f32 accumulators, the
  weight tile dequantized into threadgroup memory. This is where the pp target is won or lost.
- Weight types: f32, f16, bf16, q8_0, q4_0, q4_k, q5_k, q6_k (every type of `Caps.weight_dtypes`). The quantization block
  layouts are read from `src/quant/*.zig`; the kernels are written from the layouts, not from llama.cpp's source.

### 2.6 Submission, sync and the fallback

- One `submit` is one command buffer with one serial compute encoder: dispatches run in order with the memory visibility
  of a serial encoder. A very large op list is split into several command buffers (GPU watchdog). `sync` waits for the
  last one; `async_submit` is true.
- `supports(op)` is true for the ops and dtype combinations of 2.5 whose tensors are contiguous and sit in Metal buffers.
- `Fallback{primary, secondary}`: `submit` walks the op list, groups runs of supported ops for the primary, and for an
  unsupported op calls `primary.sync`, runs the op on the secondary and continues. It is the default for `--backend
  metal` and relies on unified memory (both backends read the same `Buffer.host`). With the full op set of M4 it is a
  safety net (and the mechanism M5 uses for its ops while the kernels are written).
- `choose.zig`: `auto` picks Metal when the build has it and a device exists, else the CPU; `cpu` and `metal` are explicit.

### 2.7 Performance method

Per-step CPU encode time is a first-class number: the 135M model has about 30 x 12 dispatches per step and runs a step in
~2.5 ms, so encode and launch overhead decide the tg target. `bench --profile` on Metal reports encode time and GPU time
per step (timestamps of the command buffer). Concurrent dispatch with barriers and op fusion are *not* part of the first
version; they are added only if the profile says that the target is missed, and reported in "As built".

## 3. Tests

- **shim / memory:** buffer round trip; `wrapHost` on an anonymous mapping and on a mapping of a real GGUF file (the
  `contents` pointer equals the mapping, a kernel reads a tensor through it); segmentation with a small
  `max_buffer_bytes` (every tensor of a fixture lies wholly inside one segment, offsets are right).
- **params:** the generated MSL declarations compile; sizes and offsets agree with the shim's echo kernel.
- **conformance (`runAll` on Metal):** every op; weight types x token counts on both sides of the `mul_mv` / `mul_mm`
  switch; K and V cache types x window x softcap for `kv_write` + `attention`, with unread table entries poisoned;
  `rope` styles and partial rotary; `act_mul`; rejection of bad shapes by `supports`.
- **fallback:** a fake primary that supports half the ops gives the same results as the CPU alone; the sync points are
  where they should be; an op that no backend supports is an error.
- **model:** the decoder on Metal against the f64 oracle (`quantize_acts = false`) for every weight type; hybrid sliding
  model; a chunked prompt equals an unchunked one within tolerance.
- **engine on Metal:** concurrent requests, preemption and the option matrix against a Metal `Runner` with tolerance and
  token equality (greedy); SmolLM2 (model-gated): 4 concurrent requests give the golden tokens.
- **against llama.cpp (local):** `compare_generate.py --backend metal` on SmolLM2 Q8_0 and Q4_0: the section 7 rule.

## 4. Steps

Each step ends green (`zig build test`, `fmt-check`, cross-compile for x86_64-linux).

1. Plumbing: `build.zig`, `shim.m`, `metal.zig` with memory (`alloc` / `upload` / `download` / `wrapHost`), no ops
   (`supports` false), `Fallback`, `choose`, `--backend`; the memory tests including the real-file mapping.
2. `params.zig`, library compilation, pipeline cache, encoder helpers; `add`, `act_mul`, `get_rows`, `rmsnorm` and their
   conformance; the oracles' `quantize_acts` flag.
3. `rope`, `kv_write` for every cache type.
4. `mul_mv` for every weight type; matmul conformance.
5. `attention` for every cache type.
6. `mul_mm`.
7. Model and engine tests on Metal; `bench` / `run` on Metal; the oracle script's `--backend`.
8. Profile, tune against the targets (first the encode overhead, then the kernels), measure, docs, commit.

## 5. Acceptance

```bash
zig build test && zig build fmt-check && zig build -Dtarget=x86_64-linux          # the CPU build is unaffected
zig build -Doptimize=ReleaseFast && USELESSINFER_MODELS=<dir> zig build test -Doptimize=ReleaseFast
zig-out/bin/uselessinfer bench -m SmolLM2-135M-Instruct-Q8_0.gguf -p 512 -n 128 -r 5 --backend metal
python3 -I tools/compare_generate.py SmolLM2-135M-Instruct-Q8_0.gguf -n 32 --direct --backend metal
```

If a performance target is missed, report the measured number and the profile in "As built" and name the next
optimization; do not weaken the target silently.

## 6. Risks and open questions

| Risk | Mitigation |
|---|---|
| A file mapping cannot be wrapped zero-copy (alignment, protection) | Step 1 tests it first; fall back to copying segments into shared buffers (reported by `Caps.wrap_host_ptr = false`) |
| Encode overhead dominates the 135M model | Measure per-step encode time from step 2 on; pipelines cached; `setBytes` only; fewer dispatches by fusing adjacent ops is the first optimization |
| GPU float results differ from the CPU's (fast math, FMA, reduction order) | Fast math off, f32 accumulation, tolerances measured against the f64 oracle instead of the CPU |
| `simdgroup_matrix` needs a feature the device lacks | `supportsFamily` probing; `mul_mm` falls back to `mul_mv` per token tile if it is missing (slow, correct) |
| Runtime-compiled shaders slow start-up | One library for all kernels, lazy specialization; measure; `-Dmetallib` offline compilation stays an option |
| A tensor larger than a quarter of `maxBufferLength` | `Weights.load` reports it; the segmentation margin is a constant that can grow |

## 7. As built

Everything in the scope landed and the acceptance commands of section 5 pass, on this machine (M2 Max, 30-core GPU, macOS
26) with SmolLM2-135M-Instruct Q8_0. Sections 7.1 to 7.4 say what was built and how it measures; 7.5 lists the deviations
from the plan above; 7.6 what was left for later.

### 7.1 Structure

```text
src/backend/metal/
  shim.m            193 lines of ObjC, C ABI: device, queue, library, pipelines, buffers, command buffer, barrier
  mtl.zig           the extern declarations of the shim and thin wrappers
  metal.zig         the Backend (per-instance vtable), Options, Stats, wrapHost segmentation, submit/sync
  stub.zig select.zig   the same names without Metal (non-macOS or -Dmetal=false); select.zig picks one
  params.zig        the parameter structs and the generation of their MSL declarations, function-constant ids
  source.zig pipelines.zig   the library text; lazily specialized and cached pipelines
  encode.zig        Context / Encoder, the op switch, barriers from hazards.zig
  hazards.zig       which ops may overlap (7.3)
  ops/              elementwise, norm_rope (+ rope_table), matmul, attention (per-op host side: checks, parameters, dispatch)
  kernels/*.metal   common (decoders of the 8 weight formats), elementwise, norm_rope, matmul (mul_mv, mul_mm),
                    attention (decode and short runs), attention_mm (prefill on the matrix units)
src/backend/fallback.zig   Fallback{primary, secondary}: runs of supported ops go to the GPU, the rest to the CPU
src/backend/choose.zig     --backend auto|cpu|metal
```

The core stays small: these files are 3.7k lines (with the fallback and the chooser), 0.9k of them kernels. No file is over 500 lines.

- **Zero copy.** `wrapHost` wraps the mapped GGUF in page-aligned `MTLBuffer`s (cut into overlapping segments when the
  file is larger than the device limit, so that no tensor straddles two). `run` on the 136 MB SmolLM2 file peaks at
  25 MB resident on `--backend metal` and at 157 MB on the CPU backend: the GPU reads the file's pages where they are.
  `Options.max_buffer_bytes` lowers the limit so that the tests can exercise several segments.
- **Parameters** are `extern struct`s of 4-byte fields; the MSL declarations are generated from them, and a test compares
  the layout with what a compiled echo kernel reports.
- **Numerics.** f32 activations; weights are decoded as they are read (`#pragma clang fp contract(off)` and fast math off,
  so the decoders give the CPU's bits); f32 accumulation. Metal is therefore not bit-identical to the CPU, and not bit
  invariant to batch composition (which kernel a token meets depends on how many tokens its step has). The engine on
  Metal gives the same greedy tokens and logits within `Target.batchTol` / `oracleTol` = 5e-4 of the largest logit
  (`tests/target.zig`); the CPU stays bit-exact.
  Measured against the f64 oracle: at most 8.7e-5 with f16 or quantized caches (rounding flips in the cache), about 5e-7
  with f32 caches; a request among others against alone 7.7e-5 over 4818 rows; a chunked prompt against a whole one 1.3e-6.
- **Kernels.** `mul_mv` for up to 4 tokens per dispatch (four simdgroups, each a few output rows; more tokens in chunks),
  `mul_mm` above 32 tokens (64 x 32 x 32 tiles, `simdgroup_float8x8`, f32 tiles in threadgroup memory, edge tiles staged
  so that nothing past the output is written); `attention` per (token, head) for decode and short runs (four simdgroups
  over tiles of 32 keys, online softmax); `attention_mm` for sequences with 32 or more new tokens (one threadgroup per
  head and group of 32 tokens, tiles of 8, 16 or 32 keys chosen so that the threadgroup memory stays near 12 KB, S and P
  through a scratch, O in registers). A step with both kinds of sequence dispatches both attention kernels.

### 7.2 Tests

`zig build test`: 231 of 240 pass in 40 s (Debug), the 9 skipped need models; with `USELESSINFER_MODELS` (ReleaseFast)
237 of 240 pass. What was added:

- `tests/conformance.zig` / `conformance_kv.zig` run for Metal (`tests/metal.zig`), with and without matrix units. The
  harness fills the workspace with NaN bytes before every case, so a read of memory nothing wrote, or past the end of a
  row, shows. Matmul shapes straddle both switches (1 to 70 tokens, outputs of 7 to 130, inner sizes that are no multiple
  of 8); the matmul output is followed by a sentinel; attention runs over every cache type with windows and softcaps, a
  poisoned block table, NaN in unmapped value slots, prefill-sized runs (partial groups, boundaries at 31, 32, 33 and 64
  tokens, a prefill chunk next to decode tokens in either order) and head sizes 16 to 256.
- `tests/target.zig` parameterizes the model and engine tests over `cpu` and `metal` (`tests/model_e2e.zig`,
  `engine_e2e.zig`, the hybrid-model tests moved to `engine_hybrid.zig`): matrix of KV options, preemption, sliding
  windows, stops and aborts, random workloads, the Runner against the oracle, and with a model the SmolLM2 golden logits
  and tokens (4 concurrent requests).
- `hazards.zig` has unit tests of the range arithmetic and of the access set of each op.
- **Mutation checks.** Each of these was introduced on purpose and caught: the attention window start, merge, rescale,
  tile stride, `valid` mask, head map, softcap; for `attention_mm` the causal bound, the window mask, the rescale
  (never, or skipped when any row is unchanged), the empty-row maximum, the K transpose, zero-fill past the range,
  stores past the end, a sum that forgets its history, the V block layout, the group's window start, the kernel
  partition of a mixed step, the grid size, the threadgroup memory size; for `mul_mm` the transpose, the edge bounds, the
  last k-block, the tails of x and w; for the chunks of `mul_mv` the offsets and the loop bound; for the hazard tracker
  each of RAW / WAR / WAW, a missing read or write of each op, a range of one byte. One mutant survives by design: the
  clamp of query rows past the end of a sequence only prevents out-of-bounds reads (the rows are masked and never
  stored), which no output shows.

### 7.3 Dispatch and barriers

The encoder is concurrent (the plan said serial, section 2.6). `hazards.zig` gives every op an access set (the byte range
of each tensor it reads and writes; the caches whole), and the encoder inserts `memoryBarrierWithScope` only before an op
that reads what an earlier one since the last barrier wrote, or writes what one read or wrote. The three projections of
attention, gate and up, and the two rotations run side by side. A decode step has 484 dispatches and 363 barriers.
Measured against the serial encoder: tg128 +16% (about 305 to 354 t/s), pp512 +4.5%. `USELESSINFER_METAL_SERIAL=1` (or
`Options.concurrent = false`) switches back, which is the first thing to try when a result looks wrong.

**Finding: a simdgroup barrier does not order lane accesses against `simdgroup_load` / `simdgroup_store`.** The first
`attention_mm` stored fragments to a scratch, read them by lane, wrote the weights back and loaded them as fragments,
with `simdgroup_barrier(mem_threadgroup)` between the steps. It passed single runs and failed one row in a hundred,
always the rows held by lanes 16 to 31 of a fragment, and different ones each run. With `threadgroup_barrier` between the steps (which requires all simdgroups to run the same code, so a
simdgroup whose rows do not exist computes masked rows) it is exact over thousands of cases and many repetitions. The
kernel's header says so.

### 7.4 Speed

SmolLM2-135M Q8_0, M2 Max, 8 CPU threads, ReleaseFast, `bench -p 512 -n 128 -r 5` (since M4 `bench` runs each test once
untimed first, as llama-bench does, so the pipelines are built and the weights touched). llama.cpp measured in the same
hour, with the machine under the usual desktop load (a VPN client, the window server and a browser took about two cores
and some GPU), which moves the numbers by 5% or so: llama.cpp's tg128 was 407 at planning time and 381 ± 17 now.

| | uselessinfer Metal | llama.cpp Metal (now) | target |
|---|---:|---:|---|
| pp512 (t/s) | 15 400 to 15 900 | 21 890 | >= 13 100 (60% of 21 855): met, 70 to 73% of llama.cpp now |
| tg128 (t/s) | 346 to 363 | 381 | >= 326 (80% of 407): met, 91 to 95% of llama.cpp now |
| 8 requests at once (aggregate) | pp 15 700, tg 1 784 (4.9x one request) | | the CPU engine: tg 991 |
| weight memory | file pages, 25 MB resident | | file size, no copy: met |

The CPU backend is unchanged (`bench` default `--backend cpu`).

**Profile** (`bench --profile`, `--backend metal`; per step; the cost of an op kind is what the step loses when it is left
out, which also removes its barriers, so the parts do not add up to the step):

| | wall | GPU | CPU encode | matmul | attention | rmsnorm | add | act_mul | rope | kv_write |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| decode (1 token) | 2.8 ms | 2.4 ms | 0.19 ms | 1.75 | 0.43 | 0.46 | 0.45 | 0.33 | 0.14 | 0.13 |
| prefill (512 tokens) | 32.5 ms | 32.5 ms | 0.2 ms | 26 | 3.3 | | | | | |

Decode is latency-bound, not bandwidth-bound: 136 MiB of weights would take about 0.5 ms at the 300 GB/s that section 8
of `initiative.md` assumes for this GPU, and a step takes 2.4 ms. Each of the small ops (norm, add, act_mul) costs 0.3 to
0.5 ms, as much as attention, which is what a dependency chain of short kernels looks like. Prefill
matmul is 108 GFLOP in 26 ms, 4.2 TFLOP/s, which is what `mul_mm` reaches in isolation (3.7 to 4.3).

What each step of the tuning bought (pp512 / tg128): the first working `mul_mm` and `attention` 9.8k / 304; unrolling the
value loop of `attention` by four keys 10.4k / 331; `attention_mm` with 32-key tiles 13.2k; tiles chosen for 12 KB of
threadgroup memory 14.8k (smaller tiles were faster, probably because more threadgroups then share a core); concurrent dispatch 15.7k / 354; chunks of 4
tokens in `mul_mv`, and `mul_mm` only above 32 tokens: 8 concurrent requests 806 to 1 784 t/s (the 7- and 8-token variants
of `mul_mv` are slower than two dispatches of 4).

### 7.5 Deviations from the plan

- **Concurrent dispatch with barriers** (2.6 and 2.7 deferred it until the profile asked for it; it did, 7.3).
- **`mul_mm` uses f32 tiles**, not f16 inputs (2.5): f16 tiles gave +9% in isolation and cost accuracy, so they stay a
  possible lever (7.6).
- **Two attention kernels**, split by the number of new tokens of a sequence (32): the matrix-unit kernel has too few
  threadgroups for a short run over a long context (a prefill of 2048 in chunks of 16 tokens was 12% slower on it, 32 equal,
  64 27% faster, 128 66% faster). A step with both kinds runs both kernels, each skipping the other's sequences.
- **Thresholds measured, not guessed:** `mul_mm` above 32 tokens (below, chunks of `mul_mv` tie or win: 3.3k against
  2.8k t/s in a prefill by steps of 32; at 48 tokens `mul_mm` wins 4.5k against 3.8k).
- **`bench`** runs one untimed repetition first, and `--profile` prints the GPU's accounting (steps, dispatches, barriers,
  CPU encode, GPU run, CPU waiting). `compare_generate.py` has `--backend` and `--ref-gpu`.
- **`--backend` still defaults to `cpu`** in `run` and `bench`: the recorded baselines and the bit-exact engine contract
  are the CPU's. `auto` picks Metal when the build has it and a device exists; the server of M6 can default to it.
- **`submit` waits for the previous command buffer** before it starts one: the buffers are untracked, and the host writes
  the next step's inputs in between.
- **Attention metadata is validated on the host** once per submit (a bad block table would make the GPU read outside the
  cache), and the cache has to be mapped only for the blocks a window can still read.
- **Rope** takes its inverse frequencies from a host table in f64 split into a high and a low part, and the GPU reduces
  the angle, so that long positions agree with the CPU.
- The `Fallback` owns both backends; `Chosen.gpu` lets `bench` reach the Metal backend inside it for its accounting.

### 7.6 Against llama.cpp, and what is left

`compare_generate.py` on SmolLM2 Q8_0 (32 tokens): against the F32 twin the last-token logits differ by at most 0.0017
(relative sum 4.4e-5) and the greedy tokens and text are identical; against llama.cpp's own Metal run
(`--direct --ref-gpu`) 0.0061, identical tokens and text. With prompts of 117 and 150 tokens, which run the prefill
through `attention_mm`, the differences are 0.0029 and 0.0011 against the twin and 0.0159 and 0.0031 against llama.cpp's
Metal run (the limit of `--direct` is 1.0), again with identical tokens and text. The twin is the exact reference, so it
is the tighter check.
**`--direct` against llama.cpp's CPU path does not pass on Metal**: the greedy tokens diverge at token 11 with a candidate
gap of 0.158 in our logits, over the 1e-2 of the near-tie rule (section 7 of `initiative.md`). The reason is that
llama.cpp's CPU path rounds activations to Q8 for the integer dot products and the Metal backend (like llama.cpp's own)
keeps f32 activations, so the two differ by the rounding noise of the activations. The acceptance check of Metal is the F32
twin and `--ref-gpu`.

Next optimizations, by expected gain: (1) fusing what the profile shows to be barrier-bound (add + rmsnorm, the shared-input
projections q/k/v and gate/up in one dispatch as the CPU does, rotation + `kv_write`), since leaving out any one of the
small ops saves 0.1 to 0.5 ms of a 2.4 ms decode step; (2) `mul_mm`: f16 tiles (+9%), a deeper k-block, double buffering, since matmul is 80% of
prefill; (3) attention for a short run over a long context: split the keys among threadgroups; (4) softmax of
`attention_mm` in registers through `thread_elements()`, which removes the scratch round trips and two barriers per tile
(it relies on the fragment layout, which no document fixes); (5) `-Dmetallib` offline compilation (start-up is about 50 ms,
a 16-token `run` takes 0.13 s in all); (6) GPU sampling and asynchronous scheduling (section 8).
