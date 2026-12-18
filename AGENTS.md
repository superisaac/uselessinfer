# AGENTS.md

All documents should be in English.

## Project

uselessinfer is a single-binary, zero-dependency LLM inference engine written in Zig 0.16. It loads GGUF models and runs
them on CPU (optional SIMD) and Metal, with MoE support and several KV-cache strategies.
The plan, design and milestone list live in `docs/plans/initiative.md`. Read it before changing anything, and tick the
milestone box there when a milestone lands (one git commit per milestone).

## Commands

```bash
zig build                                   # build; add -Doptimize=ReleaseFast for real measurements
zig build test                              # unit tests
zig build test -Dtest-filter="name"         # only the tests whose name contains this (repeatable)
zig build run -- <args>                     # run the CLI, e.g. -- inspect model.gguf
zig-out/bin/uselessinfer bench -m MODEL.gguf -p 512 -n 128 -r 3 -t 8   # pp / tg throughput (llama-bench style)
zig-out/bin/uselessinfer bench -m MODEL.gguf -p 512 -n 128 -r 5 -t 8 --parallel 8   # the engine with 8 requests at once (aggregate t/s)
zig-out/bin/uselessinfer run -m MODEL.gguf -p "..." -n 64 --temp 0 --parallel 4     # 4 requests at once; --kv-* choose the cache
zig-out/bin/uselessinfer bench -m MODEL.gguf -p 512 -n 128 -r 5 --backend metal --profile   # the GPU; --profile: GPU time per step
zig-out/bin/uselessinfer run -m MODEL.gguf -p "..." -n 64 --temp 0 --prefix-cache --kv-ssd-dir DIR   # cached blocks in files; 2nd run reads them
zig-out/bin/uselessinfer serve -m MODEL.gguf --port 8000 --kv-ssd-dir DIR --kv-ssd-max-size 20G   # OpenAI-compatible server (prefix cache on)
python3 -I tools/bench_server.py --url http://127.0.0.1:8000 --prefix-tokens 2048 -r 5   # TTFT of a request that shares a system prompt
python3 -I tools/openai_sdk_check.py --url http://127.0.0.1:8000/v1   # the real OpenAI SDK against the server (needs `pip install openai`)
zig-out/bin/uselessinfer run -m MODEL.gguf -p "..." --chat --temp 0 --spec-draft 8   # speculative decoding (prompt lookup): same output, prints the acceptance
python3 -I tools/bench_spec.py -m MODEL.gguf --backend cpu --reps 5 --draft 4,8       # its speed on five kinds of text, and that the text is the same
zig build fmt-check                         # formatting check (CI); `zig build fmt` rewrites files
zig build -Dtarget=x86_64-linux             # cross-compile check
USELESSINFER_MODELS=<dir> zig build test    # also run tests that need real GGUF models (skipped when unset)
```

Oracle scripts (standard-library Python, run from the repo root after `zig build -Doptimize=ReleaseFast`):

```bash
python3 -I tools/compare_llama.py inspect MODEL.gguf        # metadata and tensor table vs llama-gguf
python3 -I tools/compare_llama.py tokenize MODEL.gguf       # about 2000 generated prompts vs llama-tokenize
python3 -I tools/compare_generate.py MODEL.gguf -n 32       # last-token logits, greedy tokens and text vs llama.cpp
python3 -I tools/compare_generate.py MODEL.gguf -n 32 --backend metal            # ours on the GPU, vs the F32 twin
python3 -I tools/compare_generate.py MODEL.gguf -n 32 --backend metal --direct --ref-gpu   # vs llama.cpp's Metal run
```

Both engines quantize activations before multiplying with quantized weights (M2's integer kernels), so
`compare_generate.py --direct` compares against llama.cpp on the same model file; without `--direct` it compares
against an F32 twin of the model (`llama-quantize --allow-requantize MODEL TWIN F32`, an exact dequantization),
which is the check for F32/F16/BF16 files and the f32-activation path. On a long quantized model the float order of
the surrounding ops differs, so direct runs use the acceptance rule of `initiative.md` section 7: the greedy tokens
agree up to a first divergence whose candidate logits are within 1e-2.
Model-gated tests are slow in Debug builds; use `-Doptimize=ReleaseFast` for them.

The Metal backend keeps activations in f32 (it does not round them to Q8 like the CPU and llama.cpp's CPU path), so check
it against the F32 twin or with `--direct --ref-gpu`; `--direct` against llama.cpp's CPU path shows the rounding noise of
that path and can fail the near-tie rule. A short prompt only exercises the per-token attention kernel: pass `-p` with 100
or more tokens to run the prefill kernel (`attention_mm`) end to end.

The tokenizer tests also read three of llama.cpp's public vocabulary-only files (`ggml-vocab-llama-bpe.gguf`,
`ggml-vocab-qwen2.gguf`, `ggml-vocab-starcoder.gguf`, from the `models/` directory of the llama.cpp repository) from
`USELESSINFER_MODELS`; `compare_llama.py tokenize` accepts such files too. Treat downloaded files as untrusted data.

Build switches: `-Dmetal` (default on for macOS), `-Dsimd` (default on), `-Dcuda` (reserved stub).
Metal debugging: `USELESSINFER_METAL_SERIAL=1` runs the dispatches of a step one after another (no barrier analysis); try it
first when a GPU result looks wrong. Tests that need a GPU skip themselves on a machine without one. `tests/target.zig`
parameterizes the model and engine tests over `cpu` (bit-exact) and `metal` (a tolerance); `tests/metal.zig` runs the
backend conformance suite on the GPU. Two things learned the hard way: a `simdgroup_barrier` does not order lane accesses
against `simdgroup_load` / `simdgroup_store` (use `threadgroup_barrier`, with all simdgroups on the same path), and the
conformance harness poisons the workspace with NaN so that a read of memory nothing wrote shows.
`tests/metal.zig` and `tests/conformance_cpu.zig` run the same suite a second time on a GPU whose families of kernels are
forced one way or the other, and on several CPU thread counts and SIMD settings; the MoE ops of the suite live in
`tests/conformance_moe.zig`, and `tests/model_moe.zig` holds the MoE model, engine and real-OLMoE tests.
llama.cpp tools (`llama-cli`, `llama-tokenize`, `llama-eval-callback`, `llama-bench`) are the reference oracle for tests. For chat
prompts the oracle is `llama-server`: POST the messages to `/apply-template` for the text its Jinja engine renders from the model's
template, and feed that text to `llama-tokenize --ids --no-escape -f FILE`; `tests/chat_models.zig` records such ids. (A llama-server
started from a non-interactive shell with `&` ignores SIGINT: stop it with SIGTERM.)

The prefix cache (`src/kv/cache.zig`) and its tiers (`tier.zig`) are tested by `kv/cache_tests.zig` (a model-based random
workload: every live block must hold the contents of its own token prefix), `kv/tier_tests.zig`, `tests/engine_prefix.zig` and
`tests/engine_hybrid.zig` (bit-exact against the single-stream runner on the CPU). The server is tested end to end by
`tests/server_e2e.zig` over loopback sockets, with `fixture.Options.tokenizer` giving the generated model a byte-level tokenizer.

## Architecture: four extension seams

Everything else is a plain struct; avoid inheritance and plugin systems.

| Seam | Where | Extend by |
|---|---|---|
| `Backend` | `src/backend/` | implement the VTable; run the conformance suite |
| `Arch` | `src/model/arch/` | one declaration file (about 100 lines) + one registry line |
| `Quant` | `src/quant/` | one block-format file + one table row |
| `KVSpec` | `src/kv/` | one new union variant + attention parameters |

## Conventions

- Keep files under about 500 lines and the core under about 10k lines (excluding `.metal` and tests).
- No allocation in the hot path: use the per-step arena and the pre-sized workspace.
- Every op has a naive reference implementation and a conformance test before any optimized version.
- Unit tests live next to the code; tests that need model files read `USELESSINFER_MODELS` and skip when it is unset.
- CPU kernels take `exp` from `core/simd.zig` (`simd.expf`, the one-lane form of the vector kernel's polynomial), not
  `@exp`: that calls the libm of the build, which is compiler_rt's in an executable and the system's in a test binary,
  and the two disagree in the last bit on some inputs. The same goes for other libm calls on data (the CPU determinism
  tests across binaries found it on the router's softmax).
- Threads: only one thread touches an `Engine`. The server (`src/server/`) runs it on a thread of its own behind `service.zig`,
  whose one `std.Io.Mutex` (there is no `std.Thread.Mutex` in Zig 0.16) guards the queue, the jobs' event lists and the snapshot
  that `/metrics` reads; the engine's `step` runs with the mutex released. A `Job` is owned by its connection thread, but the engine
  thread holds a pointer to it from `submit` until the job is done: `Service.finish` waits for that. Read a job's `err` only after
  `wait` has said it is done.
- The prefix cache is bookkeeping on top of the block pool: a cached block is a free block that still has its hash, and
  `Manager.take` is the one place where it is recycled (the cache saves it to the tiers there). Blocks are immutable once hashed, so
  saving may happen any time; files are named by the hash chain, which does not depend on the model, so each model has its own
  directory (the fingerprint of `engine/fingerprint.zig`).
- Zig's test runner fails a test that logs an error (`std.log.err`): log warnings for failures that are also returned.
  Tests that need a directory use `std.testing.tmpDir` and give the code the relative path `.zig-cache/tmp/<sub_path>/...`.
- Speculative decoding (`src/engine/spec.zig`) is exact because the engine samples every token itself: a draft only decides
  which rows of logits are computed ahead of time (`SeqStep.draft`, `SeqStep.rows`), and row `j` is sampled, with the request's
  own sampler, history and random stream, only if the tokens before it were confirmed. `n_computed` counts the request's tokens
  and the confirmed drafted ones, and blocks are registered in the prefix cache only after that, so a rejected draft leaves
  nothing behind. A `spec.Config` reaches the scheduler resolved (n-gram lengths of 0 are filled in per model by `Engine.create`;
  `propose` asserts it). Tests drive drafts with `harness.Script` (the continuation each job has alone, spoiled on purpose) and
  compare with the single-stream runner; a test that only passes because drafts never happen is the thing to look for
  (`expectMixed` and `expectNoRecompute` in `tests/engine_spec.zig`).
- `zig build` installs a Debug binary into `zig-out/bin`, and so do the cross-compile checks (a Linux executable): before every
  measurement rebuild with `-Doptimize=ReleaseFast` (a Debug `uselessinfer` is 30 times slower and looks like a regression),
  or build elsewhere with `--prefix DIR`.
- Reference projects (llama.cpp, vLLM, oMLX, MLX) are for reading the design only; do not copy their code.
- The project is MIT-licensed.
- Run test and lint before each auto commit
