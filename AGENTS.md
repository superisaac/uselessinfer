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
zig build fmt-check                         # formatting check (CI); `zig build fmt` rewrites files
zig build -Dtarget=x86_64-linux             # cross-compile check
USELESSINFER_MODELS=<dir> zig build test    # also run tests that need real GGUF models (skipped when unset)
```

Oracle scripts (standard-library Python, run from the repo root after `zig build -Doptimize=ReleaseFast`):

```bash
python3 -I tools/compare_llama.py inspect MODEL.gguf        # metadata and tensor table vs llama-gguf
python3 -I tools/compare_llama.py tokenize MODEL.gguf       # about 2000 generated prompts vs llama-tokenize
python3 -I tools/compare_generate.py MODEL.gguf -n 32       # last-token logits, greedy tokens and text vs llama.cpp
```

Both engines quantize activations before multiplying with quantized weights (M2's integer kernels), so
`compare_generate.py --direct` compares against llama.cpp on the same model file; without `--direct` it compares
against an F32 twin of the model (`llama-quantize --allow-requantize MODEL TWIN F32`, an exact dequantization),
which is the check for F32/F16/BF16 files and the f32-activation path. On a long quantized model the float order of
the surrounding ops differs, so direct runs use the acceptance rule of `initiative.md` section 7: the greedy tokens
agree up to a first divergence whose candidate logits are within 1e-2.
Model-gated tests are slow in Debug builds; use `-Doptimize=ReleaseFast` for them.

The tokenizer tests also read three of llama.cpp's public vocabulary-only files (`ggml-vocab-llama-bpe.gguf`,
`ggml-vocab-qwen2.gguf`, `ggml-vocab-starcoder.gguf`, from the `models/` directory of the llama.cpp repository) from
`USELESSINFER_MODELS`; `compare_llama.py tokenize` accepts such files too. Treat downloaded files as untrusted data.

Build switches: `-Dmetal` (default on for macOS), `-Dsimd` (default on), `-Dcuda` (reserved stub).
llama.cpp tools (`llama-cli`, `llama-tokenize`, `llama-eval-callback`, `llama-bench`) are the reference oracle for tests.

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
- Reference projects (llama.cpp, vLLM, oMLX, MLX) are for reading the design only; do not copy their code.
- The project is MIT-licensed.
- Run test and lint before each auto commit
