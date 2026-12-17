# M5: Mixture-of-Experts Models

Milestone plan for M5 of [`initiative.md`](initiative.md) (§6.8, §8, §9). It fixes the ops, the model-layer changes, the
test list and the acceptance before the code is written; the "As built" section at the end is filled in when the
milestone lands.

## 1. Goal and starting point

Run OLMoE (and, by declaration, Qwen3-MoE and Mixtral) on both backends through the existing seams: three new ops, a
handful of switches on `Arch`, the expert tensors in `Weights`, and the MoE branch of the generic decoder.

| Item | Target |
|---|---|
| Ops | `moe_route`, `matmul_id`, `moe_combine` on the CPU and on Metal, each with an f64 oracle and a conformance test |
| Models | `olmoe` (full-width qk-norm, softmax top-8 of 64, no renormalization), `qwen3moe` (per-head qk-norm, renormalized), `llama` with experts (Mixtral: renormalized); shared experts and leading dense layers |
| Correctness | OLMoE q4_0 and q8_0: greedy tokens and last-token logits against llama.cpp (F32 twin, and the file itself with the near-tie rule of §7), on the CPU and on Metal |
| Batching | on the CPU a request still gives the same bits alone or among others, for MoE models too (the engine tests run MoE fixtures) |
| Speed (inherited from M2 and M4, measurable only now) | OLMoE Q4_0: CPU tg >= 71 t/s and pp >= 155 t/s (50% of llama.cpp without BLAS); Metal tg >= 214 t/s and pp >= 1390 t/s |
| Qwen3-30B-A3B Q4_K_M | runs, tg >= 70% of llama.cpp (§8). The file is not on this machine (18.6 GB); see 5 |

Already in place and used as is: the `Backend` seam and the fallback, `Cmd` recording, the conformance harness (NaN-poisoned
workspace, per-backend config), the fixture generator and the f64 reference model, the engine (it only sees `Decoder`),
`Q4_K` / `Q6_K` kernels on both backends (M2, M4), 3-D tensors (`ne = {in, out, n_expert}`), and the zero-copy `wrapHost`
with segments for files larger than a Metal buffer.

Not in M5: DeepSeek-style routing (sigmoid, bias, groups), MXFP4, the sigmoid gate of Qwen2-MoE's shared expert,
SentencePiece (Mixtral's tokenizer), multi-file GGUF shards, expert offloading.

## 2. Design

### 2.1 The three ops

```zig
moe_route:   struct { ids: Tensor, weights: Tensor, logits: Tensor, p: RouteParams }
matmul_id:   struct { out: Tensor, x: Tensor, w: Tensor, ids: Tensor, map: ?Tensor = null }
moe_combine: struct { out: Tensor, y: Tensor, weights: Tensor, shared: ?Tensor = null }
pub const RouteParams = struct { norm_topk: bool, scale: f32 = 1 };
```

| Op | Shapes (`ne[0]` first) | Meaning |
|---|---|---|
| `moe_route` | logits `[n_expert, n_tok]` f32; ids `[k, n_tok]` i32; weights `[k, n_tok]` f32 | per token: `p = softmax(logits)`; the `k` largest `p`, best first, ties to the lower index; `weights = p[ids]`, divided by their sum (clamped below at 6.1e-5, like llama.cpp) when `norm_topk`, then times `scale` |
| `matmul_id` | w `[n_in, n_out, n_expert]` any weight type; x `[n_in, n_x, n_tok]` with `n_x` 1 or `k`; ids `[k, n_tok]`; out `[n_out, k, n_tok]` | `out[:, s, t] = w[expert = ids[s, t]] * x[:, s or 0, t]`: `n_x = 1` is the gate / up projection (every slot sees the token's row), `n_x = k` the down projection (every slot has its own row). `map` is scratch the backend may use to group the pairs by expert (`matmulIdMapLen(n_expert, k, n_tok)` = `n_expert + 1 + k * n_tok` i32: the start offset of every expert's pairs and the total, then the pairs as `t * k + s`; contents undefined afterwards); null is always legal, and both backends reject a `map` of the wrong size or type or one that shares memory with the inputs or the output |
| `moe_combine` | y `[n_embd, k, n_tok]`; weights `[k, n_tok]`; out `[n_embd, n_tok]`; shared `[n_embd, n_tok]` | `out = (...((y0 * w0) + y1 * w1) + ...) + shared`, in slot order, each product rounded to f32 before it is added (the order of llama.cpp's graph); `out` may alias `shared`, not `y` |

Why `ids` and `weights` stay tensors: the forward pass needs no host round trip (§6.8); on Metal `matmul_id` reads what
`moe_route` wrote in the same command buffer, which the hazard tracker already orders by tensor range.

An index outside `0 .. n_expert` is `InvalidArgument` on the CPU. On the GPU the ids are device data that no one can
check after `submit`: the kernels clamp them (a wrong id gives a wrong result, not an out-of-bounds read).

### 2.2 Model layer

- **`HParams`** reads `expert_count`, `expert_used_count`, `expert_feed_forward_length` (default `feed_forward_length`),
  `expert_shared_count`, `expert_shared_feed_forward_length` (default `n_ff_exp * shared count`),
  `leading_dense_block_count`, `expert_weights_norm` (bool, overrides the architecture's default) and
  `expert_weights_scale`. `expert_gating_func` other than softmax is rejected by name. Bounds are checked like the others.
- **`Arch`** gains `qk_norm: QkNorm = .none` (`full_width`: one weight over the whole q / k projection, OLMoE; `per_head`:
  one weight of `head_dim` shared by the heads, Qwen3) and `moe: ?Moe` with the default of `norm_topk` (OLMoE false,
  Qwen3-MoE and Mixtral true; the `llama` declaration enables it, a dense file simply has no `expert_count`). A file with
  experts under an architecture without `moe` fails to load with the architecture's name.
- **`Weights`**: `Layer` gets `q_norm` / `k_norm` (optional) and `ffn: union { dense, moe }`; a layer is MoE when the
  file has experts and its index is at least `leading_dense_block_count`. The expert tensors are loaded as 3-D tensors of
  any weight type (Qwen3's Q4_K_M mixes Q4_K and Q6_K between tensors), the router as a matrix.
- **`Decoder`**: qk-norm is the existing `rmsnorm` op on a view (`[qDim, n_tok]` for full width, `[head_dim,
  n_head * n_tok]` for per head), in place, before the rope. The MoE feed-forward is
  `rmsnorm, matmul(router), moe_route, matmul_id(gate), matmul_id(up), act_mul, matmul_id(down), moe_combine, add`; shared
  experts are the dense feed-forward ops on `shexp` tensors and enter `moe_combine.shared`. `Activations` gets the router
  logits, `ids`, `weights`, `map`, and the expert activations `[n_ff_exp * k, n_tok]` that share storage with the dense
  `gate` / `up` / `act` (their width is the larger of the two), so a model without experts allocates what it did.

### 2.3 CPU kernels (`src/backend/cpu/moe.zig`)

- `moe_route`: one token at a time, `k` rounds of argmax over at most 512 experts on the stack; the softmax uses the
  shared scalar `exp` of `core/simd.zig` (the one-lane form of the vector kernel's polynomial, not `@exp`, which calls the
  libm of the build), so the weights do not depend on `simd`, on threads, or on whether the binary is an executable or a
  test. Parallel over tokens when there are many.
- `matmul_id`: the activation rows are quantized once (the weight's `dot_type`), the `(token, slot)` pairs are grouped by
  expert with a counting sort in scratch memory, and the chunks are `(expert, row range)`. Every pair of a chunk walks the
  same weight rows (the four-row kernel of M2), so a prefill reuses each expert's rows across the tokens that chose it, and a
  decode step is `k` independent GEMVs. Each output element is one dot product, so the bits do not depend on the grouping,
  the thread count, or the other tokens in the step (the contract of M3).
- `moe_combine`: sequential per element, parallel over columns.

### 2.4 Metal kernels (`kernels/moe.metal`, `ops/moe.zig`)

- `moe_route`: one simdgroup per token; each lane holds `ceil(n_expert / 32)` logits, the softmax and the `k` argmax rounds
  are `simd_max` / `simd_sum` / `simd_min` on (value, index).
- `mul_mv_id` (few pairs, decode): the `mul_mv` kernel body for one token per threadgroup row, with the expert chosen by
  `ids` (the same inline code as `mul_mv`, so a single pair gives the bits of `matmul` on that expert).
- `moe_map` + `mul_mm_id` (many tokens, prefill, needs `map`): `moe_map` is one threadgroup of 256 threads: threadgroup
  atomics count the pairs of each expert, thread 0 makes the prefix sums, the threads write the offsets, and a second
  atomic pass scatters the pair numbers (the order inside an expert does not matter). Then a barrier of the encoder, since
  both are dispatches. `mul_mm_id` is `mul_mm` with a grid `(row tiles, token tiles, expert)`, the activation rows gathered
  through the list and the tile scattered to `out[:, s, t]` through threadgroup memory; a threadgroup whose first pair tile
  is past the expert's count returns at once, and one expert with more pair tiles than the grid has along y (repeated ids,
  or most tokens on one expert) takes every `grid.y`-th tile. `mul_mv_id` and `mul_mm_id` each handle repeated ids and
  ids outside the range (clamped) without reading outside the tensors.
- `moe_combine`: elementwise, `fp contract` off like the other kernels; `out` may be `shared` (in place).

Which kernel runs is decided by the pairs per expert on average: `mul_mm_id` when `k * n_tok >= moe_mm_min_pairs * n_expert`
(default 11) — a tile is 32 pairs wide, and below about 11 pairs per expert the vector kernel is faster (measured: at 90
tokens the two cost the same on OLMoE). Tests set the option to 0 and to the maximum to run every case on each kernel.

### 2.5 Fixtures and oracle

`fixture.Options` gains the architecture name and the expert fields; the generator writes the router, the stacked expert
tensors (any weight type), optional shared experts and qk-norm weights. `tests/ref_model.zig` reads the architecture from
`general.architecture`, takes rope style and qk-norm from the `Arch` declaration, and does the MoE feed-forward in f64 (softmax, top-k,
renormalization, experts through the same `quantize_acts` rule as the dense matmuls). The tiny fixtures run in the unit
tests of both targets; the real OLMoE runs through the oracle scripts.

## 3. Tests

| Layer | What |
|---|---|
| Op conformance (`tests/conformance_moe.zig`, CPU and GPU) | `moe_route`: random logits, `k` from 1 to `n_expert`, with and without renormalization and scale, ids and weights against the oracle, bad shapes rejected. `matmul_id`: every weight type, `n_x` of 1 and `k`, ids with repeats and unused experts, token counts around the GPU's two kernels, the guard words after `out`, `map` given and not; a single pair equals `matmul` on that expert (bit for bit on the same backend). `moe_combine`: with and without `shared`, aliasing, float order |
| Hazards | the tracker sees `ids` / `weights` / `map` (unit tests next to `hazards.zig`); a mutation that drops them is killed by the model test |
| Model (`tests/model_moe.zig`, both targets) | MoE fixtures (olmoe-like, qwen3moe-like, mixtral-like, shared experts, leading dense layers; q8_0, q4_0, f32, a K-quant) against the f64 oracle; qk-norm of both kinds |
| Engine (`tests/model_moe.zig`, the batching tests) | on the CPU, bits identical alone or among others, any chunking, thread count, preemption; on the GPU within the target's tolerance |
| Load errors | experts under an architecture without `moe`, `n_expert_used > n_expert`, a missing router, wrong expert shape: each names the tensor or key |
| Real model (`USELESSINFER_MODELS`, `tests/model_moe.zig`) | OLMoE q4_0: first and last logits and the 32 greedy tokens of a short prompt against the values recorded from llama.cpp (both targets) |
| Oracle scripts | `compare_generate.py` on OLMoE q4_0 and q8_0, `--backend cpu` and `metal`, with the F32 twin where it fits in memory (the twin of 6.9 B parameters is 28 GB: use `--direct` and the near-tie rule for the CPU, `--direct --ref-gpu` for Metal) |

## 4. Steps

1. Ops in `backend.zig` (+ `Cmd` methods), oracles in `ref_ops.zig`, CPU kernels, conformance on the CPU.
2. `HParams`, `Arch` (+ olmoe, qwen3moe, llama experts), `Weights`, `Decoder`, fixtures, `ref_model`, model and engine tests on the CPU.
3. OLMoE on the CPU: the oracle scripts and `bench`; CPU speed work against the M2 targets.
4. Metal kernels, hazards, conformance on the GPU, model tests on the GPU, OLMoE on Metal; Metal speed work.
5. Documentation, README, AGENTS.md, one commit.

## 5. Acceptance

- `zig build test` and the model-gated run (`USELESSINFER_MODELS`, ReleaseFast) pass; `fmt-check`, the cross build and `-Dmetal=false` are clean.
- `compare_generate.py` passes on OLMoE q4_0 and q8_0 on both backends.
- The OLMoE speed targets of the table in 1 are measured on this machine next to llama.cpp in the same hour.
- **Qwen3-30B-A3B Q4_K_M cannot be checked here** (18.6 GB, not on disk, and downloading it is not part of building the
  milestone). The architecture is covered by the fixtures, whose oracle implements its published semantics; the first real
  run is one command (`compare_generate.py` and `bench` on that file) and its result belongs in the "As built" section when
  someone has the file. Until then the milestone's Qwen3 line is open and says so.

## 6. Risks and open questions

| Risk | Answer |
|---|---|
| The renormalization and gating defaults of Qwen3-MoE and Mixtral come from memory | OLMoE (the only MoE model here) checks the softmax / no-renormalization path against llama.cpp; the renormalizing path is checked against the f64 oracle only, and `expert_weights_norm` in the file overrides the default when present |
| Near ties in the router flip an expert between backends | tiny fixtures use random weights (no ties in practice); on real models the near-tie rule of §7 applies to the tokens, and the logit comparison to the first divergence |
| A GPU token tile where few tokens pick an expert wastes the tile | measured with OLMoE (64 experts, top-8); the small-batch path is a per-pair GEMV |
| Workspace growth: `[n_ff_exp * k, n_tok]` three times plus the down output | about 85 MB at 512 tokens for OLMoE; the engine's budget bounds it, `workspaceBytes` measures it |
| 17 GiB mapping on Metal | `wrapHost` already cuts mappings into overlapping segments; experts are at most a few hundred MB per tensor |

## 7. As built

The scope landed on both backends except split GGUF files (§6.2 deferred to M5, still open) and the Qwen3-30B-A3B run
(section 5: the 18.6 GB file is not on this machine). Everything else in the acceptance list passes on this machine
(M2 Max, 30-core GPU, macOS 26, Zig 0.16.0) with the local OLMoE-1B-7B instruct q4_0 and q8_0 files. Sections 7.1 to 7.4
say what was built and how it measures; 7.5 the oracle runs; 7.6 the deviations and what is left open.

### 7.1 Structure

```text
src/backend/backend.zig              the three ops, RouteParams, matmulIdMapLen and the map contract
src/backend/cpu/moe.zig              route, matmulId, combine and their unit tests (481 lines)
src/backend/metal/kernels/moe.metal  moe_route, mul_mv_id, moe_map, mul_mm_id, moe_combine (254 lines)
src/backend/metal/ops/moe.zig        host side: checks, parameters, kernel choice (234 lines)
src/backend/metal/options.zig        the Metal Options shared by metal.zig and stub.zig (19 lines)
src/model/arch/olmoe.zig qwen3moe.zig   the two new declarations; llama's `moe` gains `required = false` (Mixtral)
src/model/{hparams,weights,decoder,fixture,model}.zig   MoE metadata, tensors, the decoder branch, fixtures
src/core/simd.zig                    expf: the one-lane form of the vector exp
src/quant/q6_k.zig                   a vector kernel, bit-identical to the scalar one
tests/conformance_moe.zig            the MoE conformance cases (375 lines)
tests/model_moe.zig                  MoE fixtures, engine and OLMoE tests (311 lines)
tests/conformance_cpu.zig            the CPU suite run over thread counts and SIMD settings (149 lines)
```

- **The scalar `exp` of the CPU is `simd.expf`, not `@exp`.** The first version of `moe_route` used `@exp` like the other
  scalar CPU paths. The OLMoE test recorded from llama.cpp's CPU backend failed at token 9 in the test binary while `run`
  on the same prompt printed other logits: on f32 `@exp` lowers to a call of `expf`, which resolves to compiler_rt's in an
  executable and to libSystem's in a test binary, and the two differ in the last bit on some inputs. One ulp of a router
  weight crossed a Q8 quantization boundary downstream and moved a logit by 0.03. `simd.expf` (the one-lane call of the
  vector kernel's polynomial) is used in every CPU kernel that takes `exp` of data (router softmax, attention softmax,
  SiLU / GELU), and the CLI and the test binary give the same bits again. The attention and elementwise changes were
  needed for the same reason.
- **CPU kernels.** `moe_route` walks one token at a time with `k` argmax rounds over at most 512 experts on the stack,
  parallel over tokens. `matmul_id` quantizes the activation rows once (the weight's `dot_type`) and groups the pairs by
  expert with a counting sort in its own scratch; each chunk is an (expert, row range) pair and runs the four-row kernel
  over the rows of every token that chose the expert, so a prefill reuses the rows and decode is `k` GEMVs. `moe_combine`
  is sequential per element. `map` is validated (i32, `matmulIdMapLen`, no overlap with x / out / ids / w) but not used:
  it is a GPU grouping scratch, and a call the GPU would reject must not pass on the CPU.
- **Metal routing, grouping and the two products.** `moe_route` is one simdgroup per token (four per threadgroup; lane `i`
  holds experts `i`, `i + 32`, ..., up to `ROUTE_SLOTS` 16 = 512 experts). `moe_map` is one threadgroup of 256 threads with
  threadgroup atomics: a pass counts the pairs per expert, thread 0 writes the offsets, a second pass scatters the pair
  numbers (the order inside an expert does not matter); it caps at `MAP_EXPERTS` 512, above which `matmul_id` stays on
  `mul_mv_id`. `mul_mm_id` uses the matrix-unit tiles with a grid `(row tiles, token tiles, expert)`, gathers rows through
  the map and scatters the tile through threadgroup memory; `mul_mv_id` is the `mul_mv` body for one pair. The choice is
  `mul_mm_id` when a `map` is given, matrix units are enabled, the f32 strides are 4-byte aligned, `n_expert <= 512`, and
  `k * n_tok >= moe_mm_min_pairs * n_expert` (default 11). Measured on OLMoE q4_0's expert tensors (`[2048, 1024, 64]`,
  k = 8, 64 experts, ReleaseFast, microseconds per dispatch of the gate and up pair and of down): the vector kernel wins
  to 80 tokens (1784 to 2101 against 2143 to 2202), the two are about even at 90 to 96 tokens (2149 against 2144 at 96),
  and the tile kernel wins from 112 tokens on (2184 against 2489; at 512 tokens 5173 against 11449). The option is 0 and
  the maximum in the Metal conformance runs, so every case runs on both kernels.
- **Gate and up get separate map scratches (`map` and `map_up`).** They are independent products, but with one scratch the
  barrier tracker sees the second `moe_map` writing what the first product reads and the first map reading what the second
  writes, and serializes them. A step of OLMoE q4_0 on Metal went from 275 to 259 barriers (340 dispatches) and the first
  clean benchmark from 210.5 to 221.6 t/s.
- **Q4_0 mat-vec and Q6_K vector dot.** `mv_q4_0` in `matmul.metal` keeps the terms of four output rows in one
  accumulation by masking the nibbles (0x000F, 0x0F00, 0x00F0, 0xF000 leave 1, 256, 16 and 4096 times the nibble in
  place) with the activation lanes pre-divided by the same powers of two (exact), and subtracts `8 * sum x` per block; a
  lane takes half a block (8 of its 16 quant bytes) and 16 blocks per step, guarded to `DTYPE == DT_Q4_0 && NT <= 4`
  and `n_in % 32 == 0`. On the CPU the `q6_k` vector dot is bit-identical to the scalar path (the lm head of the OLMoE
  q4_0 file is Q6_K).

### 7.2 Tests

`zig build test` (Debug): 262 of 273 pass, the 11 skipped need models; `-Dmetal=false`: 220 of 250 pass (the 30 skipped
are the GPU variants and the model-gated ones); `-Dsimd=false`: 262 of 273 pass; `USELESSINFER_MODELS` ReleaseFast:
270 of 273 pass, the 3 skipped are the tokenizer tests that need llama.cpp's vocabulary files. `zig build fmt-check`,
`zig build -Dtarget=x86_64-linux` and `zig build -Dtarget=aarch64-linux` are clean. What was added:

- `tests/conformance_moe.zig` (run by `tests/metal.zig` with the two kernel thresholds and by `tests/conformance_cpu.zig`
  over thread counts and SIMD settings): `moe_route` with random logits, `k` from 1 to `n_expert`, both renormalization
  modes, scale, and ties between experts across lanes and within a lane (experts 32 apart); `matmul_id` for every weight
  type, `n_x` 1 and `k`, repeated ids, unused experts, ids outside the range, token counts on both sides of the kernel
  switch, the guard words after `out`, `map` given and null, bad `map` shapes / types / overlaps rejected, a single pair
  equal to `matmul` on that expert; `moe_combine` with and without `shared`, aliasing, float order. The NaN-poisoned
  workspace is the same as the rest of the suite.
- `tests/model_moe.zig`: MoE fixtures for olmoe-like, qwen3moe-like and mixtral-like models, shared experts and leading
  dense layers, q8_0 / q4_0 / f16 / f32 / q4_k / q6_k experts, both qk-norm kinds, against the f64 oracle; load errors;
  engine batching on the CPU bit for bit (alone, among others, any chunking, preemption) and within tolerance on Metal;
  thread-count and SIMD equivalence; the model-gated OLMoE test below.
- `hazards.zig`: unit tests of the access set of the three new ops (reads, writes, the map as both), that the expert
  products wait for the router and share a scratch only when they also wait for each other, and that a combination in
  place waits for the shared block it adds to.
- **Mutation checks.** About fifty mutants were introduced into the Metal kernels, host op code, hazards and the q4_0
  mat-vec and the q6_k vector dot, and all were caught: router ties across and within lanes, softmax normalized or not,
  scale, renormalization, weighted order and the shared term of `moe_combine`; `moe_map` offsets, pair numbers and total;
  `mul_mm_id` pair-tile stepping, scatter slot and row bounds, expert base, gather row, transposed scatter, a missing
  barrier before the products; `mul_mv_id` pair index and expert offset; hazards reads and writes; `mv_q4_0` masks,
  pre-divisors, block count and activation offset. Two survived a first run and exposed missing cases, which were added:
  a router tie between experts 32 apart (no lane-local tie in the old test), and an expert with more pair tiles than
  `grid.y` (no case had fewer tokens than tiles per expert). Mutants that change nothing observable: token numbering inside
  a threadgroup (a bijection), the row-of-x stride when `n_x` is 1 (the host sets it to 0), `NT <= 4` to `<= 8` (never
  above 4) and dropping the alignment check (the strides of f32 tensors built through the API are always multiples of 4).
- **OLMoE against llama.cpp (model-gated).** The prompt `[510, 5347, 273, 6181, 310]` ("The capital of France is"): first
  and last three logits of the last token and 32 greedy tokens, recorded from llama.cpp on the same q4_0 file (CPU backend
  for the CPU target, Metal backend for the GPU target). CPU tolerance 0.05, GPU 0.01; 32/32 greedy tokens agree on both
  targets. In a Debug CPU build the scalar kernels are slow, so only 3 greedy tokens are checked there.

### 7.3 Oracle scripts

`python3 -I tools/compare_generate.py` (ReleaseFast, `-n 32`, 8 threads, final code):

| Model | Prompt | Backend / reference | Largest logit diff | Relative sum diff | Greedy / text |
|---|---|---|---|---|---|
| q4_0 | "The capital of France is" (5 ids) | CPU, `--direct` (llama.cpp CPU) | 0.0176 | 0.0012 | identical, OK |
| q8_0 | same | CPU, `--direct` | 0.0744 | 0.0013 | identical, OK |
| q4_0 | same | Metal, `--direct --ref-gpu` | 0.0001 | 2.3e-5 | identical, OK |
| q8_0 | same | Metal, `--direct --ref-gpu` | 0.0005 | 1.8e-5 | identical, OK |
| q4_0 | 55-token prompt | Metal, `--direct --ref-gpu` | 0.0015 | 2.4e-4 | identical, OK |
| q8_0 | 55-token prompt | Metal, `--direct --ref-gpu` | 0.0032 | 8.7e-4 | identical, OK |
| q8_0 | 55-token prompt | CPU, `--direct` | 0.1032 | 0.027 | identical, OK |
| q4_0 | 55-token prompt | CPU, `--direct` | 0.3454 | 0.023 | diverges token 4, gap 0.358 |
| q4_0 | 120-token prompt | Metal, `--direct --ref-gpu` | 0.0019 | 1.9e-4 | identical, OK |
| q8_0 | 120-token prompt | Metal, `--direct --ref-gpu` | 0.0052 | 8.2e-5 | diverges token 27, gap 0.0108 |
| q4_0 | 120-token prompt | CPU, `--direct` | 0.1094 | 0.0036 | diverges token 8, gap 0.113 |
| q8_0 | 120-token prompt | CPU, `--direct` | 0.0474 | 0.015 | diverges token 27, gap 0.018 |

The default prompt passes on both backends for both files, and Metal agrees with llama.cpp's Metal run to 0.0052 or
less on every prompt tried (the greedy tokens diverge only at a gap of 0.0108 on q8_0 at 120 tokens, just over the
1e-2 near-tie rule). The CPU is not always inside the 1e-2 rule on the longer prompts. The cause is the integer
activation rounding, not a bug: on the 55-token q4_0 prompt llama.cpp's own CPU and Metal runs differ by 6.6% in logit
sum and 0.05 in the first logits (CPU -89 331 against GPU -95 681), and on the 120-token prompt our CPU with SIMD on
and off differs by about 0.2 in the first logits and 2% in the sum. Every float-path ordering difference flips a few Q8
boundaries, and the router weights are a discontinuous amplification of them. The default prompt, the exact recorded
test of 7.2 and the F32-twin comparisons of the dense models are the acceptance checks.

### 7.4 Speed

M2 Max, 8 CPU threads, ReleaseFast, OLMoE-1B-7B q4_0 (3.9 GB), `bench -p 512 -n 128 -r 3` (CPU) and `-r 5 --backend
metal`, against `llama-bench -ngl 0` / `-ngl 99` in the same minutes (the machine carried a load average of 6 to 9
from other users, so the spreads are large):

| | ours | llama.cpp | target |
|---|---|---|---|
| CPU pp512 | 189 ± 0.4 (clean run); 175 ± 11 (loaded) | 233 ± 12; 258 ± 16 | ≥ 155 |
| CPU tg128 | 72.6 ± 1.8; 71.1 ± 3.4 | 73.4 ± 3; 62.7 ± 15.5 | ≥ 71 |
| Metal pp512 | 1501 ± 6; 1489 ± 24 | 2942 ± 60 (earlier); 2130 ± 206 | ≥ 1390 |
| Metal tg128 | 221.6 ± 3.1 (clean); 213.7 ± 10.5 (loaded) | 215 ± 33; 206.7 ± 23.8 | ≥ 214 |

The CPU target is met (tg at the line on the loaded run, with llama.cpp at 62.7 that minute); the Metal pp target is met
and the tg target is met on the clean run and at the line under load. On a step of OLMoE q4_0 decode the Metal backend
runs 340 dispatches and 259 barriers: wall 4.58 ms, GPU 4.07 ms, host encode 0.16 ms.

SmolLM2-135M Q8_0 regression check on the same binary: CPU pp512 1723 ± 15 / tg128 313.7 ± 7.3 (llama.cpp CPU 1592 /
264.9); Metal pp512 16 020 ± 157 / tg128 367 ± 37 (llama.cpp Metal 22 481 / 387.5). The M4 numbers were 15.4k to 15.9k
and 346 to 363 on Metal.

### 7.5 Deviations from the plan and what is left open

- **Split GGUF files are not implemented.** §6.2 deferred them to M5; they stayed out. A sharded file still fails to
  load with a missing-tensor error. The local OLMoE files are single-file, so nothing here exercises shards.
- **Qwen3-30B-A3B Q4_K_M was not run.** The file (18.6 GB) is not on this machine and was not downloaded (section 5).
  The architecture is declared and covered by the qwen3moe fixtures against the f64 oracle (renormalization, per-head
  qk-norm, shared experts, leading dense layers); Qwen3-MoE's `norm_topk = true` default and Mixtral's come from memory
  and the file's `expert_weights_norm` overrides them. The first real run is one `compare_generate.py` and one `bench` on
  that file. The Metal K-quant kernels (Q4_K, Q6_K, from M4) are correct but slow (measured around 96 GB/s for Q4_K and
  164 GB/s for Q6_K on this machine), so the Qwen3 tg target in §8 will need work on them even when the file is present.
- **Mixtral** loads as `llama` with experts; its SentencePiece tokenizer is still unsupported (§6.11), so `run` needs
  `--prompt-ids` for such a file.
- **Dense qwen2 / qwen3 architectures** were not added; only the three MoE declarations and `llama`.
- **`Options` moved to `src/backend/metal/options.zig`**, shared by `metal.zig` and `stub.zig`: the stub needed the new
  `moe_mm_min_pairs` field to compile under `-Dmetal=false`.
- **Two map scratches** (`map` and `map_up` on `MoeActs`) instead of one; `matmulIdMapLen` is the same for both.
- **`moe_map` is one threadgroup with atomics** (the plan left the grouping mechanics open); experts above 512 fall back
  to the vector kernel.
- **`simd.expf`** was added to `core/simd.zig` and is now used by the CPU router, attention softmax and SiLU / GELU; see
  7.1.
- **Tests.** `tests/conformance.zig` was split (MoE cases into `tests/conformance_moe.zig`, the real-model and engine
  suites into `tests/model_moe.zig`, the CPU configuration matrix into `tests/conformance_cpu.zig`); the Metal suite now
  forces the MoE kernel switch both ways.
- **Size budget (§3, item 8).** On `src/` with the `test "..."` blocks removed: 12.6k lines of core Zig, 10.0k without
  comments and blank lines (M4: 11.4k and 9.0k; +1.25k and +0.98k). Counting comments the soft limit of about 10k is
  passed by 26% (M4 was 14% over); without comments it is at the limit. The `.metal` kernels (254 new lines) are
  excluded. No file is over 500 lines (`sampler.zig` 495, `metal.zig` 482, `cpu/moe.zig` 481 are the largest; the split
  brought `tests/conformance.zig` from 501 to 462). If a trim is wanted before M6, the long block comments of
  `cpu/moe.zig`, `ops/moe.zig` and `decoder.zig` are the first candidates and change no behavior.
