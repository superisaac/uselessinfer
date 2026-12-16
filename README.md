# uselessinfer

A single-binary, zero-dependency LLM inference engine written in Zig 0.16. It loads [GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
models and generates text on the CPU with SIMD and a thread pool; a Metal backend, MoE models and several
KV-cache strategies are on the roadmap. The code favors being small and easy to extend over being clever: four extension seams (`Backend`,
`Arch`, `Quant`, `KVSpec`) and plain structs everywhere else.

## Status

| Milestone | What | State |
|---|---|---|
| M0 | Scaffolding, CI, license | done |
| M1 | GGUF reader, scalar CPU backend, llama architecture, tokenizer, `run` | done |
| M2 | CPU performance: SIMD, threads, integer dot products, K-quants, `bench` | done |
| M3 | Engine core and KV-cache options | planned |
| M4 | Metal backend | planned |
| M5 | MoE models | planned |
| M6 | Prefix cache, tiered KV, HTTP server | planned |

The design, the milestone list and the measured facts behind them are in [`docs/plans/initiative.md`](docs/plans/initiative.md).

## Quick start

```bash
zig build -Doptimize=ReleaseFast

zig-out/bin/uselessinfer inspect model.gguf
zig-out/bin/uselessinfer run -m model.gguf -p "The capital of France is" -n 32 --temp 0
zig-out/bin/uselessinfer run -m model.gguf -p "Why is the sky blue?" --chat   # instruct models that use ChatML
zig-out/bin/uselessinfer tokenize -m model.gguf -p "Hello, world"             # token ids, like llama-tokenize
zig-out/bin/uselessinfer bench -m model.gguf -p 512 -n 128 -r 3 -t 8          # pp / tg throughput
```

What works today: llama-architecture models with a byte-level BPE tokenizer and F32, F16, BF16, Q8_0, Q4_0, Q4_K,
Q5_K, Q6_K weights, on the CPU with SIMD kernels (NEON `sdot` for the 8-bit dot products), a fork-join thread pool,
integer activation quantization (Q8_0 / Q8_K) and a llama-bench-style `bench` command. On an M2 Max with 8 threads,
SmolLM2-135M Q8_0 runs at about 1758 tokens/s prompt processing and 340 tokens/s generation (`llama-bench` baseline:
1750 / 280). The same model in Q4_0 and Q6_K reproduces llama.cpp's greedy continuation on the quantized file itself;
the tokenizer agrees with `llama-tokenize` on thousands of generated prompts per vocabulary. See
`tools/compare_generate.py` and the "As built" section of M2 in `docs/plans/initiative.md` for the oracle details.

Not yet: SentencePiece tokenizers (Llama 2, Mistral), chat formats other than ChatML, other architectures (MoE models
are M5), and the Metal backend.

## Development

```bash
zig build test                              # unit and conformance tests (a few seconds)
USELESSINFER_MODELS=<dir> zig build test -Doptimize=ReleaseFast   # also the tests that need real models
zig build fmt-check                         # formatting
```

[`AGENTS.md`](AGENTS.md) lists the commands, the conventions and the oracle scripts that compare against llama.cpp.

## License

MIT, see [`LICENSE`](LICENSE).
