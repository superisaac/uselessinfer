# M6: Prefix Cache + Tiering + Serving

Milestone plan for M6 of [`initiative.md`](initiative.md) (§6.9, §6.10, §6.11, §6.12, §8, §9). It fixes the data
structures, the wire behaviour and the test list before the code is written; the "As built" section at the end is
filled in when the milestone lands.

## 1. Goal and starting point

Share computed KV blocks between requests, let cached blocks outlive the block pool and the process, and put an
OpenAI-compatible HTTP server around the engine.

| Item | Target |
|---|---|
| Prefix cache | hash-chain lookup over full blocks, per KV group; a hit takes references on the cached blocks and starts computation after them |
| Correctness | a request that reuses prefixes produces the same tokens (CPU: the same bits) as one that computes them, for full, sliding and hybrid models, with preemption and chunked prefill |
| Isolation | distinct `cache_salt` values never share blocks; token ids are re-verified on every hit; the hash index never maps two blocks to one hash |
| Tiering | RAM hot tier (bounded by `ram_bytes`) and SSD cold tier (files under `ssd_dir`, bounded by `ssd_max_bytes`, LRU); a block's file carries a model fingerprint, group, dtypes, hash, tokens and checksum; hits survive a restart |
| Speed | TTFT of a second request sharing a 2k-token system prompt drops >= 80%; SSD read-back TTFT is lower than recompute for prefixes >= 4k tokens |
| Chat | ChatML (with SmolLM2's default system message), OLMoE, Llama 3 and Mistral templates; exact text, checked against `llama-server /apply-template` |
| Serving | `uselessinfer serve -m MODEL --port 8000`: `POST /v1/chat/completions`, `POST /v1/completions` (SSE streaming and non-streaming), `GET /v1/models`, `GET /health`, `GET /metrics`; stop strings; `curl` and the OpenAI SDK work |
| CLI | `--prefix-cache`, `--kv-ram-tier SIZE`, `--kv-ssd-dir DIR`, `--kv-ssd-max-size SIZE` on `run`, `bench` and `serve`; `bench` reports the prefix hit rate |

Already in place and reused: `BlockPool` (reference counts, LRU free queue, `touch`), `Manager` (per-group tables,
`trim`, `fillTable`), `Store` (one K and V buffer per layer, block `b` at a fixed byte range), the engine/scheduler
(`advance`, `finish`, preemption by recompute), `Tokenizer.encode` / `appendTokenBytes` / `Utf8Stream`, and the CPU
determinism contract that makes a shared prefix bit-identical on the CPU.

Not in M6: multi-model residency (M7), grammar constraints, prefix caching for a contiguous layout, a background
writer thread for the SSD tier (the write happens on the engine thread when a block is released or evicted; see 6),
copy-on-write at partial blocks, a mini-Jinja interpreter.

## 2. Design

### 2.1 Prefix cache (`src/kv/block_pool.zig`, `src/kv/manager.zig`, `src/kv/prefix.zig`)

- **Config.** `KVConfig` gains `prefix_cache: bool = false` and
  `tier: ?Tier = null` with `Tier = struct { ram_bytes: usize = 0, ssd_dir: ?[]const u8 = null, ssd_max_bytes: usize = 0 }`.
  `spec.plan` rejects `prefix_cache` with a contiguous layout and a `tier` without `prefix_cache` or with nothing
  configured (`InvalidArgument`).
- **Blocks.** `Block` gains `hash: ?u64` (in `BlockPool`); the pool's `setHash` / `clearHash` / `hashOf` are the only
  way it changes. A block keeps its hash while it sits free in the pool: it is cached for a prefix hit and evicted when
  `allocate()` hands it out. The `Manager` keeps, per group, the block's token ids (`block_tokens`, `n_blocks *
  block_size` u32) and a hash index `AutoHashMapUnmanaged(u64, u32)` pre-sized to `n_blocks`, so registering and
  removing never allocate during a step.
- **Hash chain.** `seed = Wyhash.hash(salt_seed, cache_salt)` (an empty salt gives the fixed `salt_seed`);
  `hash_i = Wyhash.hash(hash_{i-1}, bytes(tokens[i*bs .. (i+1)*bs]))`. Only full blocks (all `bs` tokens) are hashed.
  The salt is folded into the seed, so two requests with different salts produce different hashes from block 0 on.
  Wyhash is deterministic across runs and platforms, which the SSD index relies on.
- **Match at admission.** `Manager.attachPrefix(seq, tokens, salt_hash)` walks blocks from 0 while the request has more
  tokens than the block (at least one token must stay to compute: `blocks <= (tokens.len - 1) / bs`). For block `i` and
  each group `g`: look up `hash_i` in the group's index; a block is a hit only when its stored tokens equal the request's
  tokens for that block (collision check). On a miss in the index, if a tier is configured ask the tier for a copy;
  the manager allocates a fresh block, loads the payload into the store, hashes it and indexes it. A group miss stops
  the prefix at block `i` and releases the partial block's references (the intersection rule: hybrid models reuse only
  what every group has). Touched or freshly loaded blocks get one reference and are appended to the sequence's tables.
- **Admission.** `Scheduler.schedule` calls `attachPrefix` when a waiting request is admitted (fresh or after a
  preemption), sets `n_computed = matched_blocks * bs`, trims sliding-window blocks that are already dead, then checks
  `canGrow` and grows for `n_new = min(remaining, budget)`. If the request cannot be admitted, `close(seq)` releases the
  prefix references and drops the tables; cached blocks stay in the pool. A preempted request therefore re-matches its
  own or another request's blocks on recomputation.
- **Register after a step.** `Request` carries `chain_blocks` and `chain_hash` (the end of the chain established at
  admission). `Scheduler.advance` calls `Manager.register(seq, tokens, ...)` after `n_computed += n_new`: every block
  that became full is hashed forward and, for each group, if the block is live (`i >= first_live`), has no hash yet and
  nobody else holds that hash, it gets the hash, its tokens are stored and the index entry is inserted. A second block
  with the same tokens (two requests that computed the same prefix in the same step) stays unhashed and is recycled
  normally; a hash whose stored tokens differ from the new block's (a collision) is left alone.
- **Eviction.** `Manager.takeBlock(g)` calls `allocate()`; if the recycled block had a hash, its index entry is removed,
  the tier is given the block's payload (if a tier exists) and the hash is cleared. `close` and `trim` release blocks;
  when a released block's reference count reaches zero and it has a hash, the tier is asked to persist it (SSD only).
- **Stats.** `scheduler.Stats` gains `prefix_lookups` (admissions that consulted the cache), `prefix_hits` (admissions
  that matched at least one block), `prefix_hit_tokens` and `prefix_prompt_tokens`.

### 2.2 Tiering (`src/kv/tier.zig`)

- **Fingerprint.** A 32-byte SHA-256 over: the architecture name, every `HParams` field, the shape and dtype of every
  weight tensor, the KV plan (per group: spec, layer count, block size, K/V dtypes) and the block size. Same
  architecture, shapes and dtypes share a fingerprint (two fine-tunes of the same quantized shape do, too); a different
  model shape or quantization does not. The fingerprint is in every SSD file's header and checked on read.
- **Block payload.** For group `g`, the bytes of one block in layer order: for each layer of `plan.groups[g].layers`,
  K block bytes then V block bytes, using `Store.layers[l].k/v` (offset `base + block * bs * nb[2]`, length `bs *
  nb[2]`). The total is `groups[g].block_bytes`. `be.download` / `be.upload` per layer copy the bytes between the store
  and a host buffer, so the tier works for both backends.
- **File format.** `<ssd_dir>/<first byte of hash as 2 hex digits>/<hash:016x>-g<group>.bin`, little-endian:
  magic `UINFVBLK` (8), version u16 = 1, flags u16, group u32, block_size u32, dtype_k u8, dtype_v u8, reserved u16,
  hash u64, fingerprint [32]u8, payload_len u64, checksum u64 (Wyhash of the payload), tokens [block_size]u32, then the
  payload. Files are written to a temporary name and renamed into place.
- **Index and restart.** At `init` the tier scans `ssd_dir` (for every file: read header, check magic, version,
  fingerprint, a configured group, `block_size`, `payload_len == block_bytes`, file size and the header bounds; corrupt
  or foreign files are ignored). Valid files enter the SSD index keyed by `(hash, group)` with their tokens, size and
  last-use order (sorted by mtime at startup). `ssd_max_bytes` caps the indexed total: inserting over the cap evicts the
  least recently used files (deleted from disk).
- **RAM hot tier.** A copy of the block payload in host memory, bounded by `ram_bytes`, keyed like the SSD index, with
  its own LRU. It holds blocks evicted from the block pool; a hit is served from RAM without touching the SSD.
- **Operations.**
  - `persist(group, hash, tokens)`: called when a hashed block is released from the pool with no references left, or
    when the pool recycles it. On pool recycle the payload is downloaded from the store, copied into the RAM tier (LRU)
    and written to SSD unless already indexed; on release only the SSD copy is ensured. If the block is already in
    either index, nothing is rewritten.
  - `fetch(group, hash, tokens, block_id)`: RAM hit (tokens equal) -> upload into `block_id`; else SSD hit -> read the
    file, check header, fingerprint, hash, tokens and payload checksum, upload, move the file to the most recent position
    and optionally copy into the RAM tier; returns false on a miss or a rejected file (a corrupt file is removed from
    the index and deleted).
  - `has(group, hash, tokens)`: a cheap existence check used by the manager before allocating a block for a load.
- **Counters.** `Tier.Stats` (RAM hits, SSD hits, SSD reads/writes, bytes in RAM, bytes on SSD, files) for `bench`,
  `/metrics` and tests.

### 2.3 Engine changes (`src/engine/`)

- `Request.Params` gains `cache_salt: []const u8 = ""` (hashed in `Request.create`, no copy kept).
- `Engine.Options` gains `io: ?std.Io = null` (needed by the tier; a tier without `io` is `InvalidArgument`). The engine
  creates the tier after the store (it needs the store and the plan) and hands the manager a pointer; `destroy` frees
  it after the manager. `Engine.stats()` keeps returning `scheduler.Stats`; `Engine.tierStats()` returns an optional
  copy of the tier counters.
- The scheduler's admission path does the prefix attach; `advance` does the registration. Only `Scheduler` and
  `Manager` change; the executor and the model see ordinary block tables.

### 2.4 Chat templates (`src/tokenizer/chat.zig`)

`Template` becomes `{ kind, default_system }` and `format` takes `Specials { bos, eos }` (the token texts of the
tokenizer's BOS/EOS ids, from `Tokenizer.tokenSpecials`). Detection is still by template substrings, in this order:

| Kind | Detect | Output |
|---|---|---|
| `chatml` | contains `<|im_start|>` | as in M1; if `default_system` is found in a literal `'<|im_start|>system\n ... <|im_end|>'` (SmolLM2) and the first message is not a system message, that system message is emitted first |
| `olmo` | contains `<|system|>`, `<|user|>`, `<|assistant|>` | `bos` + per message `<|role|>\n{content}` + `eos` after assistant + `\n`; `<|assistant|>\n` if generation prompt (matches llama.cpp's rendering of the OLMoE template) |
| `llama3` | contains `<|start_header_id|>` | `bos` + per message `<|start_header_id|>{role}<|end_header_id|>\n\n{trimmed content}<|eot_id|>`; `<|start_header_id|>assistant<|end_header_id|>\n\n` for the generation prompt, else a trailing `<|eot_id|>` |
| `mistral` | contains `[INST]` | `bos` + system folded into the first user turn (`[INST] {system}\n\n{user} [/INST]`), `[INST] {user} [/INST]`, assistant `{content}{eos}` |
| `none` | anything else | contents back to back |

`run --chat` and the server tokenize formatted prompts with `add_special = false, parse_special = true`: the template
text itself carries the BOS token where it belongs (exactly how llama.cpp tokenizes chat prompts).

### 2.5 Stop strings (`src/tokenizer/stop.zig`)

`Matcher` holds the stop strings and a pending buffer. `push(text, out)` finds the earliest occurrence of any stop
string in `pending ++ text`; when one is found it emits everything before it and reports `stopped`; otherwise it emits
all but the longest suffix that is a prefix of some stop string (so a stop string split across tokens or chunks is
never printed) and keeps that suffix. `flush(out)` emits the suffix at the end of generation. Empty stop strings are
rejected by the API layer. The server feeds it the already UTF-8-complete text from `Utf8Stream`; the stop token that
ends generation is not detokenized.

### 2.6 HTTP server (`src/server/`)

Files: `service.zig` (engine thread, job queue, per-job event queues), `http.zig` (connection loop, routing, SSE,
JSON helpers, request parsing), `server.zig` (listener, accept loop, connection threads, graceful stop), `types.zig`
(request/response JSON helpers if needed to keep files under 500 lines).

- **Threading.** One engine thread runs `while (true) { drain pending jobs -> engine.add; drain cancel requests ->
  engine.abort; if hasWork step() and deliver events; else wait on the condition }`. Server threads (one per
  connection) parse a request, tokenize, create a `Job`, enqueue it, and wait on the service condition for event
  batches and the final state. All shared state (pending list, engine-id -> job map, job event lists, job state,
  service counters) is guarded by one `std.Io.Mutex`; `std.Io.Condition` wakes the engine thread on a submission and the
  handlers on events. A job's memory is owned by its handler; the engine thread marks `engine_done` (after the final
  event or a confirmed abort) and then never touches it again. Events hold token id, logprob and top logprobs.
- **Cancellation.** When a stop string matches or the client disconnects while streaming, the handler sets
  `cancel_requested` and signals; the engine thread calls `engine.abort(id)` at the next loop and marks the job done.
- **HTTP.** `std.http.Server` over `std.Io.net` streams; keep-alive is supported and each connection runs in a
  detached thread counted by the server; `stop()` closes the listener, wakes `accept` with a loopback connection, joins
  the accept thread and the engine thread once the open connections have drained.
  Routes: `GET /health`, `GET /v1/models`, `GET /metrics`, `POST /v1/completions`, `POST /v1/chat/completions`; other
  paths 404, other methods 405, bodies over 4 MiB 413, bad JSON or parameters 400; errors use the OpenAI envelope
  `{"error":{"message","type","param","code"}}`.
- **`/v1/chat/completions`.** `model`, `messages` (`role`, `content` as a string or as an array of `{type:"text",
  text}` parts), `max_tokens` / `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`,
  `frequency_penalty`, `repetition_penalty`, `seed`, `stop` (string or up to 4 strings), `stream`,
  `stream_options.include_usage`, `logprobs` (bool), `top_logprobs` (0..20), `n` (must be 1), `cache_salt`. System
  prompt bytes are the template's; the reply is `chat.completion` with `choices[0].message.{role,content}`,
  `logprobs.content[]` when asked (`token`, `logprob`, `bytes`, `top_logprobs`), `finish_reason`
  `stop` or `length`, and `usage`; streaming sends `chat.completion.chunk` events with the role in the first chunk,
  content deltas, a final chunk with `finish_reason`, an optional usage chunk, and `data: [DONE]`.
- **`/v1/completions`.** `model`, `prompt` (string), `max_tokens`, the same sampling parameters, `stop`, `stream`,
  `stream_options.include_usage`, `echo` (prepend the prompt text), `logprobs` (0..20), `seed`, `cache_salt`, `n` (1).
  Reply `text_completion` / chunked `text_completion` events + `[DONE]`.
- **Generation.** The engine's stop ids are the tokenizer's EOG set. An engine finish of `.stop` ends with
  `finish_reason: "stop"` without emitting the stop token's text; `.length` and `.context` map to `"length"`; a stop
  string match aborts the job and reports `"stop"`. `usage.prompt_tokens` is the tokenized prompt length,
  `completion_tokens` the number of sampled token events delivered, `total_tokens` their sum.
- **`/metrics`.** Prometheus text with server counters (`uselessinfer_requests_total`, `_request_errors_total`,
  `_prompt_tokens_total`, `_tokens_generated_total`, `_active_requests`), the engine snapshot (`_steps_total`,
  `_computed_tokens_total`, `_preemptions_total`, `_kv_blocks_free{group}`, `_kv_blocks_total{group}`, prefix cache
  counters) and tier counters when enabled.
- **CLI `serve`.** `-m`, `--host` (default `127.0.0.1`), `--port` (default 8000; 0 binds an ephemeral port and prints
  it), `-c/--ctx-size` (default `min(n_ctx_train, 4096)`), `-b/--batch-size`, `--backend`, `-t`, `--simd`,
  `--parallel` (default 8), `--alias` (default: the model file name without `.gguf`), `--chat-template auto|chatml|olmo|
  llama3|mistral|none`, the KV options. The KV cache is paged; `--kv-blocks` or the budget sizes it.

### 2.7 CLI options (`src/cli/args.zig`, `run.zig`, `bench.zig`)

`KvOptions` gains `prefix_cache: bool`, `ram_tier: usize = 0`, `ssd_dir: ?[]const u8 = null`, `ssd_max_bytes: usize =
0` and options `--prefix-cache`, `--kv-ram-tier SIZE`, `--kv-ssd-dir DIR`, `--kv-ssd-max-size SIZE` (size suffixes
K/M/G, powers of 1024). `config()` fills `KVConfig.prefix_cache` and `KVConfig.tier` (when either tier option is
given; `--prefix-cache` with a tier option is implied). `bench --parallel` prints the prefix cache counters after the
runs when the cache is on.

## 3. Tests

| Layer | What |
|---|---|
| BlockPool (`block_pool.zig`) | hashes set / cleared; random allocate / touch / release with hashes keeps the queue and counts (existing test extended) |
| Manager prefix (`manager.zig`, `prefix.zig`) | hash chain values and salt separation; a second sequence hits every full block of the first; partial trailing block is not cached; one token always stays to compute; token re-verification rejects a hash collision (index entry replaced by hand); duplicate registration leaves the second block unhashed; eviction removes the index entry; sliding-window groups match only live blocks and trim correctly; hybrid (full + sliding) intersects; preemption re-matches; random mix with verify() |
| Tier (`tier.zig`) | roundtrip payload into a store on the CPU backend (all KV dtypes, hybrid groups); restart scan rebuilds the index; wrong fingerprint / truncated / corrupt checksum / wrong tokens rejected and ignored or deleted; LRU eviction enforces `ssd_max_bytes`; RAM tier LRU bounded by `ram_bytes`; a hit from SSD; `Manager` prefix hit served from the tier after the pool lost the block |
| Engine (`engine_e2e.zig`, `engine_hybrid.zig` or a new `engine_prefix.zig`) | prefix cache on the CPU: concurrent requests sharing prefixes give bits identical to solo runs; hit stats; computed-token count drops by the matched tokens; different salts never hit; preemption with prefix cache; hybrid sliding + full; tier round trip through a restart (new engine, same ssd dir) gives the same tokens |
| Chat (`chat.zig`) | detect each kind; exact strings for chatml (with and without default system), olmo, llama3, mistral; tokenized OLMoE and SmolLM2 chat prompts against recorded llama.cpp outputs |
| Stop matcher (`stop.zig`) | stop string in the middle of a chunk; split across chunks; overlapping partial matches; flush at the end; multiple stop strings |
| Server (`tests/server_e2e.zig`) | through an in-process HTTP round trip (memory reader/writer) and one real socket: health, models, completions and chat completions (non-streaming and SSE), stop strings, usage, logprobs, errors (400/404/405), include_usage, `/metrics` content, cancel on stop string |
| Oracle | `llama-server /apply-template` for the chat formats; tokenization of the formatted prompts matches `llama-tokenize` |
| Model-gated (`USELESSINFER_MODELS`, ReleaseFast) | SmolLM2: 2k-token shared system prompt, second request TTFT; OLMoE: SSD read-back of a >= 4k-token prefix after a restart vs recompute; both recorded in the As built section |

## 4. Steps

1. BlockPool hash field, Manager prefix matching / registration / eviction, scheduler hooks, prefix stats and unit
   tests + engine prefix tests.
2. Tier (files, index scan, RAM and SSD LRU, checksum, fingerprint), engine wiring, tier tests, restart test.
3. Stop matcher and chat templates, tests.
4. Server: service thread, HTTP routes, SSE, JSON, CLI `serve`; server tests with the fixture model.
5. CLI/bench options and reporting; measurements on the real models; oracle checks of chat prompts.
6. Docs (`As built`, initiative, README, AGENTS.md), fmt / tests / cross builds, one commit.

## 5. Acceptance

- The §8 M6 targets: second request sharing a 2k-token system prompt has TTFT at least 80% lower; SSD read-back TTFT
  lower than recompute for prefixes of at least 4k tokens; the SSD cache hits after a restart.
- `curl` and the OpenAI Python SDK work against `serve`. (The grading machine has no `openai` package installed; if it
  cannot be installed here, the SDK-shaped requests are sent with `curl` and this is stated in the As built section.)
- `zig build test`, `USELESSINFER_MODELS` ReleaseFast run, `-Dmetal=false`, `-Dsimd=false`, cross build and
  `fmt-check` pass; files stay around 500 lines.

## 6. Risks and open questions

| Risk | Answer |
|---|---|
| Synchronous SSD writes on the engine thread | only with a tier configured; written once per full block on release/eviction (skipped if already on disk); measured in the As built section, asynchronous writing left open |
| Prefix sharing with quantized KV / f16 on the CPU | a shared block is the exact bytes the first request wrote and the CPU cache computations are deterministic per slot (contract of M3); engine tests compare bit for bit with the prefix cache off and on |
| Same fingerprint for two fine-tunes of one architecture in one SSD dir | fingerprint is architecture + shapes + dtypes per initiative §6.9; documented; separate directories for different weights |
| Memory of the prefix index | one 16-byte slot per cached block per group + `block_size * 4` bytes of tokens; bounded by the pool size |
| Server stop with open keep-alive connections | `stop()` waits for connections to drain; tests close their clients; the process is ended by a signal in normal use |
| OpenAI SDK compatibility without the SDK on the machine | wire shapes copied from the OpenAI API and exercised with `curl`; the exact SDK's extra fields are ignored when unknown |

## 7. As built

The scope landed on both backends, except what 7.5 lists (Mistral's chat formats, the real OpenAI SDK, asynchronous file
writes). It was measured on this machine (M2 Max, 30-core GPU, macOS 26, Zig 0.16.0) with SmolLM2-135M Q8_0 and
OLMoE-1B-7B q4_0. Section 7.1 says what was built and where it differs from the design above, 7.2 the tests, 7.3 the
measurements of the targets, 7.4 the oracle runs, 7.5 the deviations and what is left open, 7.6 the size.

### 7.1 Structure

- **`kv/prefix.zig`, `kv/block_pool.zig`.** The hash chain: `hash_i = Wyhash(hash_{i-1}, tokens of block i)`, seeded with a hash
  of the cache salt. A pool block gained `hash: ?u64`, which it keeps while it sits free (that is what makes it cached).
- **`kv/cache.zig` (`PrefixCache`).** One per engine, over the `Manager`. A group's index is a bucket array whose chains
  run through the blocks themselves (`next[block]`), so it needs no allocation and has no tombstones (the first version
  used a hash map, whose tombstones a cache that inserts and removes all day would fill up). Besides the hash a block
  records its parent hash and its tokens, and a lookup checks both: with the parent checked at every step of the walk, a
  hit means the whole prefix is equal, whatever the hash says. `attach` finds the longest prefix every group can supply
  (a full group needs all blocks, a window group only the ones the next token can see, the rest enter its table as
  released entries), takes references (pool hits first, then loads from the tiers, so that a load cannot evict a block
  about to be used), and rolls everything back if a load fails. `register` hashes the blocks a step filled, skipping a
  block whose contents another block already holds. `Manager.take` is where a cached block is recycled: the cache gets
  to save it to the tiers and drops it from the index. `flush` hands blocks that are not on the persistent tier yet to
  it; `verify` checks the index against the pools (the engine tests call it after every step).
- **`kv/tier.zig`, `kv/lru.zig`, `kv/store.zig`.** The tiers behind `Hooks` (`has`, `fetch`, `save`). A RAM tier of
  slots and an SSD tier of files, each with an LRU map (`lru.zig`: an array with a free list, rehashed now and then
  because of the tombstones). File layout `<dir>/<fingerprint>/<hh>/<hash>-g<group>.bin`: header (88 bytes: magic, version,
  group, block size, K and V types, hash, parent, fingerprint, payload length, checksum), the token ids, the payload
  (`Store.readBlock`: K then V of every layer of the group). Files are written under a temporary name and renamed. At start
  the directory of the model is scanned (headers only) and sorted by modification time; the size limit evicts the least
  recently used file; a read checks the size, the header, the tokens and the Wyhash of the payload again, and a file
  that fails is dropped and deleted.
- **`engine/fingerprint.zig`.** SHA-256 over the architecture, every hyperparameter, type and shape of every weight
  tensor, a sample of 3 x 4 KiB of each tensor's bytes (which tells fine-tunes apart) and the cache layout (groups,
  block size, K and V types). It names the directory of the model, so models that share `--kv-ssd-dir` keep apart.
- **Engine, scheduler, request.** `Options.io` (the tiers need it), `Params.cache_salt` (only its hash is kept),
  `Scheduler.cache` (admission calls `attach` and starts the request after the cached tokens; `advance` calls `register`),
  `Stats.prefix_*`, `Engine.tierStats`, `Engine.flushCache`. `destroy` flushes the cache to the persistent tier.
- **`tokenizer/chat.zig`.** ChatML (with the default system message that SmolLM2's template writes when a conversation
  has none, found in the template text), OLMo (BOS and EOS texts from the tokenizer), Llama 3, none. A conversation that
  ends with an assistant message and asks for no generation prompt is left open ("prefill").
- **`tokenizer/stop.zig` (`Matcher`).** Stop strings over streamed text; holds back the longest tail that could still
  become one.
- **`server/` (`api.zig`, `service.zig`, `http.zig`, `server.zig`) and `cli/serve.zig`.** `api.zig` is the wire format
  (parsing and the JSON of answers, chunks, errors and logprobs); `service.zig` runs the engine on a thread of its
  own behind one `std.Io.Mutex` and two conditions (jobs go in, batches of events come out, the engine's `step` runs
  with the mutex released, and idle moments are used to flush the cache); `http.zig` is one thread per connection with
  keep-alive, routing, bodies, the generation loop shared by streaming and non-streaming answers, and `/metrics`;
  `server.zig` the listener. `serve` blocks SIGINT and SIGTERM, waits for one, stops accepting, stops the engine thread,
  destroys the engine (which saves the cache) and exits without freeing what idle connection threads might still touch.
- **CLI.** `--prefix-cache`, `--kv-ram-tier`, `--kv-ssd-dir`, `--kv-ssd-max-size` (K, M, G, T suffixes) on `run`, `bench`
  and `serve`; the cache is on by default in `serve` (`--no-prefix-cache` turns it off); `run` prints the cache and
  tier counters; `bench --parallel` gives every request its own cache salt (the cache is exercised but never answers a
  throughput test); `tools/bench_server.py` measures TTFT against a running server.
- **Fixtures.** `fixture.Options.tokenizer` gives a generated model a byte-level BPE tokenizer (256 bytes, three special
  tokens, two merges) and a chat template, which is what the server tests run on.

### 7.2 Tests

All of these run in `zig build test` unless noted. Debug build, CPU and Metal where it says so. The suite: 329 of 344 tests pass and 15
skip (the ones that need `USELESSINFER_MODELS`); with the models, in ReleaseFast, 341 pass and 3 skip; `-Dmetal=false` 280 of 321 (41
skipped); `-Dsimd=false` 329 of 344; the cross builds for x86_64-linux and aarch64-linux are clean, and so is `fmt-check`.

| Where | What |
|---|---|
| `kv/cache_tests.zig` | targeted cases (a later sequence takes the blocks of an earlier one, one token always stays, salts, tampered tokens or parents are not hits, duplicate registration, recycling order, a window group needs only its window) and two model-based random workloads: 6000 and 8000 operations of admissions, chunked steps, trims, preemptions and finishes over sequences that share prefixes, on a full group and on a hybrid cache with a tier that keeps every evicted block. The model says that the contents of a block are a function of the tokens up to its end, and after every operation every live block of every sequence must hold the contents of its own prefix |
| `kv/tier_tests.zig`, `kv/lru.zig` | a block saved to RAM, to a file or to both comes back into another slot (K as q8_0, V as f16, two groups); restart; another model; damaged, truncated and foreign files; the size limit and the order of use; the RAM tier's slots; the LRU against a plain model through thousands of operations |
| `kv/store.zig`, `kv/spec.zig`, `kv/block_pool.zig`, `engine/fingerprint.zig` | block copies across slots; the configurations the plan refuses; hashes on shared and free blocks; the fingerprint follows model, weights and layout and not the cache size |
| `tests/engine_prefix.zig` (CPU and GPU) | requests that share a prefix give what each gives alone (bit for bit on the CPU) over cache types, block sizes 1 to 16 and chunking, and skip exactly the tokens a count from the tokens themselves predicts; concurrent requests and caches so small that requests are preempted; salts; a second turn that finds the reply of the first; blocks pushed out of a small pool come back from the RAM tier; after a restart blocks come back from files, not for another model, and corrupted files are dropped; refused configurations do not leak |
| `tests/engine_hybrid.zig` | the same on a model with sliding and full layers in two groups, with the pools the plan sizes, with pools that forget nothing, and preempting |
| `tests/server_e2e.zig`, `tests/http_client.zig`, `server/api_tests.zig` | the real listener on a loopback port, spoken to by an HTTP/1.1 client written for the tests: health, models, 404 and 405, completions and chat completions whole and streamed (the same text, usage, `[DONE]`), stop strings (also across tokens, streamed), the errors of bad requests (400 with the OpenAI error object, 413 from the announced length), keep-alive, seven concurrent requests through two slots, a client that leaves in the middle of a stream (the engine drops the request), `/metrics`; the wire format of requests and answers apart |
| `tokenizer/chat.zig`, `tokenizer/stop.zig` | the formats against strings recorded from `llama-server /apply-template`; the matcher against a plain search over random text cut at random places |
| `tests/chat_models.zig` (`USELESSINFER_MODELS`) | SmolLM2 and OLMoE chats tokenize to the ids `llama-tokenize` gives for llama.cpp's rendering; SmolLM2 with a 1200-token document shared by three requests and then again after a restart of the files, bit for bit on the CPU |

**Mutation checks.** 34 hand-made mutants of the cache, the tiers, the scheduler's hooks, the chat formats, the stop matcher and
the fingerprint (the parent or token check of a hit removed, the off-by-one of the window rule, the eviction hook skipped, the
index entry or the hash left behind, duplicates registered, a rollback that keeps references, a flush that forgets what it
flushed, a salt that is ignored, the checksum, fingerprint, token and parent checks of the tiers, the size limit, the renewal of
a used file, the chain not carried into an admitted request, ...). 33 are caught; the last, the guard `i < first_live` in
`register`, is equivalent (no flow reaches it; it stays as a guard). The first run found four gaps, each now a test: `firstLive`
against `Manager.trim` for every block size and window; blocks loaded from a tier being cached in the pool afterwards; the
hash chain of an admitted request (`scheduler.zig`); the fingerprint of a header checked at the scan and at the read, which
each hid the other because the directory of a model already keeps other models' files out.

### 7.3 The targets

TTFT is the time to the first streamed event of `/v1/chat/completions` (`tools/bench_server.py`: for every repetition a
new random system prompt, request A computes it, request B has the same system prompt and another question; ReleaseFast,
`serve --parallel 4` (2 for OLMoE), the CPU runs use 8 threads).

| Model, backend | Shared prompt | A: nothing cached | B: prefix in the pool | |
|---|---:|---:|---:|---|
| SmolLM2-135M Q8_0, CPU | 2053 tokens | 2098 ms | 42.6 ms | -98.0% |
| SmolLM2-135M Q8_0, Metal | 2072 tokens | 181.9 ms | 16.9 ms | -90.7% |
| OLMoE-1B-7B q4_0, Metal | 2151 tokens | 1491 ms | 41.0 ms | -97.2% |

The target was a drop of at least 80%. The restart test: `--only a` on a server with `--kv-ssd-dir`, wait for the files,
stop the server, start it again on the same directory, `--only b` with the same seed (a different question, the same
system prompt). The files are the only place the prompt can come from.

| Model, backend | Prefix | Recompute (A) | From the files after a restart (B) | | Files read, rejected, errors |
|---|---:|---:|---:|---|---|
| SmolLM2-135M Q8_0, CPU | 4517 tokens | 8116 ms | 127.6 ms | -98.4% | 905, 0, 0 |
| SmolLM2-135M Q8_0, Metal | 4517 tokens | 483.0 ms | 78.2 ms | -83.8% | 905, 0, 0 |
| OLMoE-1B-7B q4_0, Metal | 4676 tokens | 3406 ms | 354.4 ms | -89.6% | 616, 0, 0 |

The target was a read-back faster than recompute for prefixes of 4k tokens and more. The files had been written seconds
before and were in the operating system's page cache; reading them from a cold disk was not measured (dropping the cache
needs root). OLMoE's 4676 tokens are 1 GiB of KV per request in f16; at several GB/s from the SSD that adds well under a
second, against 3.4 s of recompute, but that is an estimate, not a measurement.

`curl` works (7.4). The Python `openai` package is not installed here and installing packages was not part of the task, so
the claim "the OpenAI SDK works" rests on the wire format: the requests the SDK sends (messages with string or
content-part arrays, `stream`, `stream_options.include_usage`, `max_completion_tokens`, `stop`, `logprobs`/`top_logprobs`,
`n`, `seed`, the extra fields it adds) are accepted, and the answers have the objects and fields of the API reference.
`tools/openai_sdk_check.py` runs the real SDK against a server in one command wherever the package is installed.

### 7.4 Oracle runs

`llama-server` and our server on the same model and the same chat requests at temperature 0 (non-streaming, 40 to 48
tokens):

| Model | Requests | Prompt tokens equal | Same answer |
|---|---:|---|---|
| SmolLM2-135M Q8_0 (CPU) | 5 | 5 of 5 (43, 28, 37, 57, 35) | 3 of 5 |
| OLMoE-1B-7B q4_0 (Metal vs llama.cpp's Metal) | 3 | 3 of 3 (20, 26, 47) | 2 of 3 |

The prompt token counts are the check of the chat templates and the tokenizer (SmolLM2's count includes the default system
message, which only llama.cpp's Jinja engine and our recognition of it add). The answers that differ diverge after 6, 20
and 36 tokens, in places where two candidates are within the near-tie of section 7 of the initiative; the plain `run
--chat` command (no server, no cache) gives the same text as the server for both SmolLM2 prompts that differ from
llama.cpp, so the cause is the numerics of a 135M model, not the server or the cache.

### 7.5 Deviations from the plan and what is left open

- **No Mistral template.** Its formats come with SentencePiece vocabularies, which the tokenizer does not support, and
  no model here uses them; the Llama 3 format is there because its template is simple and llama.cpp renders it (checked
  against its Jinja engine on the official template).
- **Sliding-window groups use a window-aware match** (design 2.1 said "the intersection of the per-group hits"): a group
  with a window needs only the blocks the next token can see. With the small pools the plan gives a window group that
  is what makes a second turn hit at all.
- **Writes are not asynchronous.** A hashed block is marked dirty when it is registered and saved when the pool recycles
  it, when the engine is idle (the server flushes 4 blocks per idle round), and when the engine is destroyed (Ctrl-C and
  SIGTERM stop the server through that path); the engine thread does the write. A crash loses the blocks that were
  neither evicted nor flushed. A request that has to evict a hashed block pays for its write.
- **The size limit is per model** (a directory per fingerprint), not for the whole directory.
- **The fingerprint** samples 12 KiB of each weight tensor: two files that differ only elsewhere would share it.
- **Cold-disk read speed was not measured**; see 7.3.
- **The OpenAI SDK itself was not run**, see 7.3.
- **A cache hit shows in the time to first token**, as in any prefix cache: tenants that must not learn about each other's prompts need
  a `cache_salt` each (or `--no-prefix-cache`).
- **No timeouts on connections** (a client that stalls holds a thread; `--max-connections` bounds them), no TLS and no
  authentication: the default bind is 127.0.0.1.
- **Not supported by the API:** `n` above 1, tools and function calls, JSON response formats, image parts, several prompts per
  completions request; the roles `developer` is `system`, `tool` is refused. `usage.completion_tokens` counts every sampled
  token including the one that stopped the generation. `text_offset` is in bytes.
- **Stop strings are matched on the text of the detokenized tokens** held back until they cannot be a match; text that
  is not valid UTF-8 is shown as U+FFFD.
- **Prefix caching needs the paged layout.** The CLI says so; the plan refuses the rest.

### 7.6 Size

Measured on `src/` without the `test "..."` blocks and without the `*_tests.zig` files: 15.8k lines of Zig, 12.7k without
comments and blank lines (end of M5: 12.6k and 10.0k). M6 added 2.8k lines in new files: the server and `serve` 1.8k
(`api.zig` alone is 0.5k), the cache, the tiers and the LRU 1.1k less what moved into tests. The soft limit of about 10k
is passed by 58% counting comments, 27% without. Three files are over 500 lines: `server/api.zig` (518) and the test files
`kv/cache_tests.zig` (566) and `tests/server_e2e.zig` (502).
Where it would be cut first: the Llama 3 format, the `bench` salts, and the logprobs layouts of the API.
