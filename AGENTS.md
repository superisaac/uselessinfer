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
zig build run -- <args>                     # run the CLI, e.g. -- inspect model.gguf
zig build fmt-check                         # formatting check (CI); `zig build fmt` rewrites files
zig build -Dtarget=x86_64-linux             # cross-compile check
USELESSINFER_MODELS=<dir> zig build test    # also run tests that need real GGUF models (skipped when unset)
```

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
