# uselessinfer

A single-binary, zero-dependency LLM inference engine written in Zig 0.16. It loads [GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
models and generates text on the CPU with SIMD and a thread pool or on the Apple GPU with Metal, serving several requests
at once from a paged KV cache, dense and MoE models, with a prefix cache that can keep its blocks in RAM and on disk, speculative decoding by prompt lookup, and an
OpenAI-compatible HTTP server. The code favors being small and easy to extend over being clever: four extension seams
(`Backend`, `Arch`, `Quant`, `KVSpec`) and plain structs everywhere else.

## Status

| Milestone | What | State |
|---|---|---|
| M0 | Scaffolding, CI, license | done |
| M1 | GGUF reader, scalar CPU backend, llama architecture, tokenizer, `run` | done |
| M2 | CPU performance: SIMD, threads, integer dot products, K-quants, `bench` | done |
| M3 | Engine core and KV-cache options: continuous batching, paged KV cache, sampler, `--parallel` | done |
| M4 | Metal backend: zero-copy weights, matrix-unit matmul and attention, concurrent dispatch, `--backend` | done |
| M5 | MoE models: `moe_route` / `matmul_id` / `moe_combine`, OLMoE, Qwen3-MoE and Mixtral declarations, MoE fixtures | done |
| M6 | Prefix cache, RAM and SSD tiers, stop strings, chat templates, OpenAI-compatible HTTP server (`serve`) | done |
| M7 (one item of the pool) | Speculative decoding by prompt lookup (`--spec-draft`): the same output, in fewer steps when the text repeats | done; the rest of the pool is open |

The design, the milestone list and the measured facts behind them are in [`docs/plans/initiative.md`](docs/plans/initiative.md).

## Quick start

```bash
zig build -Doptimize=ReleaseFast

zig-out/bin/uselessinfer inspect model.gguf
zig-out/bin/uselessinfer run -m model.gguf -p "The capital of France is" -n 32 --temp 0
zig-out/bin/uselessinfer run -m model.gguf -p "Why is the sky blue?" --chat   # instruct models: ChatML, OLMo and Llama 3 formats
zig-out/bin/uselessinfer tokenize -m model.gguf -p "Hello, world"             # token ids, like llama-tokenize
zig-out/bin/uselessinfer bench -m model.gguf -p 512 -n 128 -r 3 -t 8          # pp / tg throughput
zig-out/bin/uselessinfer run -m model.gguf -p "Once upon a time" --parallel 8   # 8 requests at once, one batch per step
zig-out/bin/uselessinfer bench -m model.gguf -n 128 --parallel 8 --kv-dtype-k q8_0 --kv-dtype-v q8_0   # aggregate t/s
zig-out/bin/uselessinfer bench -m model.gguf -p 512 -n 128 -r 5 --backend metal   # the same on the GPU (macOS)
zig-out/bin/uselessinfer serve -m model.gguf --port 8000 --backend metal      # OpenAI-compatible server, prefix cache on
zig-out/bin/uselessinfer serve -m model.gguf --kv-ssd-dir ~/.cache/uselessinfer --kv-ssd-max-size 20G   # cached prompts survive a restart
zig-out/bin/uselessinfer run -m model.gguf -p "..." --chat --spec-draft 8      # speculative decoding: same output, fewer steps on text that repeats
curl localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
     -d '{"messages":[{"role":"user","content":"Hi"}],"stream":true}'
```

What works today: llama-architecture models with a byte-level BPE tokenizer and F32, F16, BF16, Q8_0, Q4_0, Q4_K,
Q5_K, Q6_K weights, on the CPU with SIMD kernels (NEON `sdot` for the 8-bit dot products), a fork-join thread pool,
integer activation quantization (Q8_0 / Q8_K) and a llama-bench-style `bench` command. On an M2 Max with 8 threads,
SmolLM2-135M Q8_0 runs at about 1758 tokens/s prompt processing and 340 tokens/s generation (`llama-bench` baseline:
1750 / 280). The same model in Q4_0 and Q6_K reproduces llama.cpp's greedy continuation on the quantized file itself;
the tokenizer agrees with `llama-tokenize` on thousands of generated prompts per vocabulary. See
`tools/compare_generate.py` and the "As built" section of M2 in `docs/plans/initiative.md` for the oracle details.

The engine (M3) schedules requests under a per-step token budget (running ones first, long prompts in chunks, preemption
by recompute when the cache is full) over a paged or contiguous KV cache whose K and V types (f32, f16, bf16, q8_0,
q4_0) and attention window are options; a request gives the same tokens and logits, bit for bit, alone or among others.
With 8 concurrent requests SmolLM2-135M Q8_0 reaches about 990 tokens/s aggregate, 3.1x a single request.

The Metal backend (M4, `--backend metal`, or `auto` to take it when there is a GPU; the default is `cpu`) runs every
op and weight type on the GPU, reading the weights where the mapped file is. SmolLM2-135M Q8_0 on an M2 Max reaches about
15 600 tokens/s prompt processing and 350 tokens/s generation (`llama-bench` on the same machine: 21 900 / 381), and
1780 tokens/s aggregate with 8 concurrent requests. It keeps activations in f32, so it agrees with llama.cpp's Metal run
and with an F32 twin of the model (same greedy tokens, last-token logits within 0.003 of the twin and 0.016 of llama.cpp's
Metal run), and with the CPU backend within a tolerance, not bit for bit; the CPU backend stays the bit-exact one.

MoE models (M5) run on both backends through three new ops (`moe_route`, `matmul_id`, `moe_combine`): `olmoe` and
`qwen3moe` are declared, and `llama` files with experts (Mixtral) load too, with shared experts and leading dense layers.
OLMoE-1B-7B Q4_0 on the M2 Max reaches about 189 tokens/s prompt processing and 72.6 tokens/s generation on 8 CPU
threads (`llama-bench` in the same minutes: 233 to 258 / 62.7 to 73.4) and 1501 / 221.6 tokens/s on Metal (`llama-bench`:
2130 to 2942 / 206.7 to 215); on the same file our 32 greedy tokens and printed text agree with llama.cpp on both
backends. Qwen3-MoE and Mixtral are covered by fixtures against the f64 reference model; no Qwen3-30B-A3B file was run
here (18.6 GB, not on this machine), and Mixtral files need `--prompt-ids` because SentencePiece is not supported yet.

The prefix cache and the server (M6): full blocks of the KV cache carry the hash of the tokens before them and are shared
between requests that start the same, per KV group (a sliding-window layer only needs the blocks inside its window), with
the tokens re-checked on every hit and an optional cache salt per request. Blocks the pool has no room for can go to a RAM
tier and to files, one directory per model, which survive a restart (`--kv-ram-tier`, `--kv-ssd-dir`, `--kv-ssd-max-size`).
`serve` answers `/v1/chat/completions` and `/v1/completions` (also as server-sent events, with usage, logprobs and stop
strings), `/v1/models`, `/health` and `/metrics`; the chat prompt is the one llama.cpp's server builds from the model's
template, with the same token ids. On the M2 Max a second request that shares a 2k-token system prompt reaches its first token 91 to 98%
sooner (SmolLM2 on the CPU 2098 to 43 ms, on Metal 182 to 17 ms; OLMoE on Metal 1491 to 41 ms), and after a restart a
4.5k-token prompt comes back from the files 84 to 98% sooner than it is recomputed (SmolLM2 CPU 8116 to 128 ms, Metal 483 to
78 ms; OLMoE Metal 3406 to 354 ms). `tools/bench_server.py` measures this against a running server.

Speculative decoding (`--spec-draft N` on `run` and `serve`, off by default) guesses the next N tokens by finding the end
of the text so far earlier in it (a copied passage, a quoted prompt, a list, code), computes the guesses together with the
real token in one step, and keeps as many as the model agrees with. The output does not change: every token is still
sampled from its own row with the request's own sampler, so a request, greedy or sampled, gives the same tokens with the
same seed with and without it (on the CPU the same logits, bit for bit). On the M2 Max SmolLM2-135M Q8_0 asked to repeat a
passage runs 2.2x to 2.5x faster on the CPU and 3.1x to 3.9x on Metal (97% of the guesses confirmed), a Python class
1.14x to 1.19x, an explanation about 1.09x, and text that does not repeat at the speed it had; OLMoE-1B-7B, a model with
experts, gains 1.4x on Metal on the passage and nothing elsewhere, because the extra tokens of a step wake more experts.
`tools/bench_spec.py` measures it.

Not yet: SentencePiece tokenizers (Llama 2, Mixtral) and so Mistral's chat formats, split GGUF files, dense Qwen2 /
Qwen3 architectures, a draft model or a tree of candidates for speculative decoding, asynchronous writes of the SSD tier, authentication and TLS in the server (it listens on 127.0.0.1
unless told otherwise), and fast K-quant kernels on Metal (they are correct but slow: about 96 GB/s for Q4_K).

## Development

```bash
zig build test                              # unit and conformance tests (under a minute; the Metal ones skip without a GPU)
USELESSINFER_MODELS=<dir> zig build test -Doptimize=ReleaseFast   # also the tests that need real models
zig build fmt-check                         # formatting
```

[`AGENTS.md`](AGENTS.md) lists the commands, the conventions and the oracle scripts that compare against llama.cpp.

## License

MIT, see [`LICENSE`](LICENSE).
