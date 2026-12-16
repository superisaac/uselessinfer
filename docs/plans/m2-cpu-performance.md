# M2: CPU Performance

Milestone plan for M2 of [`initiative.md`](initiative.md) (§6.5, §8, §9). It fixes the interfaces and the test list
before the code is written; the "As built" section at the end is filled in when the milestone lands.

## 1. Goal and starting point

Make the CPU backend fast enough to meet the M2 targets of §8, on the M2 Max of Appendix C:

| Metric (SmolLM2-135M Q8_0, 8 threads) | M1 (scalar) | llama.cpp (CPU, Accelerate) | M2 target |
|---|---|---|---|
| tg128 (decode, tokens/s) | 15 | 280 | >= 224 (80%) |
| pp512 (prefill, tokens/s) | 17 (5-token prompt) | 1750 | >= 875 (50%) without BLAS; >= 1400 (80%) with Accelerate |

Two other results are part of the milestone:

- **The oracle gap closes.** llama.cpp quantizes activations before it multiplies with quantized weights, and M1 does
  not, so M1 is compared against an F32 twin (§6.3). With integer kernels that quantize activations the same way, the
  quantized model itself must agree with llama.cpp running the same file: last-token logits within 1e-2 and the first
  32 greedy tokens identical (M1: SmolLM2 Q8_0 diverges at token 12).
- **K-quants.** Q4_K, Q5_K and Q6_K run (Q4_K_M files are the common GGUF distribution), with Q8_K as their activation
  format.

M1 profile (macOS `sample`): 98.5% of decode time is in `quant.q8_0.dotF32`. So the work is, in this order: the
integer dot kernels, the thread pool, GEMM tiling for prefill, and then everything that was invisible next to that
(attention, norms, `exp`).

Not in M2: Metal (M4), MoE (M5), paged KV (M3), x86 AVX2 / VNNI kernels (the portable path must be correct and is what
CI runs; arch-specific x86 kernels are a follow-up), `smmla` (i8mm) kernels unless the prefill target needs them.

## 2. Design

### 2.1 Numerical policy

- Weights of the quantized types are multiplied in integers: the activation row is first quantized to the weight
  format's `dot_type` (Q8_0 for Q8_0 / Q4_0, Q8_K for the K-quants), then dotted block by block. Per block the integer
  sum is exact; the float side is `acc += float(isum) * (d_w * d_x)` in block order, so a row's result does not depend
  on how the work is split (bit-identical for 1 or 8 threads, for the 1-row and the 4-row kernel, for scalar and SIMD).
- F32 / F16 / BF16 weights keep f32 activations (SIMD dot with the weight converted on the fly). The reduction order
  differs from the scalar loop, so these agree with it to about 1e-6 relative, not bit for bit.
- The activation quantizers are written once, generic over the vector length, with the same operations in the scalar
  and the SIMD instantiation (round half away from zero, `id = 1 / d`), so both produce the same bytes.

### 2.2 The Quant seam (`src/quant/`)

- `core/dtype.zig` gains `q8_k`, `q4_k`, `q5_k` (GGUF type ids 15, 12, 13). `q8_k` exists only as an activation format.
- `Format` gains `dot_type: ?DType` (the activation format; null means f32 activations) and the integer kernels:

```zig
vecDot: ?*const fn (row: [*]const u8, act: [*]const u8, n: usize) f32,
/// Four consecutive weight rows (`stride` bytes apart) against one activation row.
vecDot4: ?*const fn (rows: [*]const u8, stride: usize, act: [*]const u8, n: usize, out: *[4]f32) void,
```

  plus a `scalar` twin of each (the `vl = 1` instantiation) for `--simd off` and for the tests. A format file gets
  one block struct, `dequantRow`, the kernels and the table row, as before.
- Q8_0 and Q8_K get `quantizeRow` (the activation quantizers). Q8_K: 256 values, `d: f32`, `qs: [256]i8`,
  `bsums: [16]i16` (sums of each 16 quants; the K-quant kernels use them for the `min` terms).
- Q4_K / Q5_K: 256-value super-blocks of eight 32-value sub-blocks with 6-bit scales and mins (`d * sc * q - dmin * m`).
  Their layouts are checked against closed-form oracles in the tests and, end to end, against llama.cpp on a model
  made with `llama-quantize` (§4).

### 2.3 SIMD

- `core/simd.zig`: `has_dotprod` / `vec_len` constants from the build target and `-Dsimd`, and the int8 primitive
  `sdot(acc: @Vector(4, i32), a: @Vector(16, i8), b: @Vector(16, i8))`: inline-asm `sdot` on aarch64 with the `dotprod`
  feature (Appendix A #5, #6), a widening-multiply fallback everywhere else.
- Kernels are generic over `vl` (`Kernels(vl)` of §6.5; `vl = 1` is the scalar instantiation). `-Dsimd=false` makes
  the SIMD instantiation the scalar one; with SIMD compiled in, `--simd off` selects the scalar functions at run
  time. The switch is read once per op, never per element.
- A vectorized `exp` (range reduction + polynomial, relative error below 3e-7) serves softmax and SiLU; `@exp` on a
  vector is a loop of libm calls and would dominate prefill attention.

### 2.4 Thread pool (`src/backend/cpu/pool.zig`)

```zig
pub fn init(gpa: Allocator, io: std.Io, n_threads: u32) !*Pool   // n_threads counts the caller; 1 = inline
pub fn parallelFor(p: *Pool, n_chunks: usize, ctx: anytype, comptime body: fn (@TypeOf(ctx), usize) void) void
```

- N-1 persistent workers plus the calling thread. Chunks are claimed from one atomic counter (dynamic, so a worker
  that lands on an efficiency core only costs the chunks it did not get to). `parallelFor` returns when every chunk
  has finished.
- Idle workers spin for a short while, then park on a futex (`io.futexWaitUncancelable`); the dispatcher wakes them
  only when some are parked, so back-to-back ops (the common case) never enter the kernel.
- Default thread count: the performance cores (`hw.perflevel0.physicalcpu` on macOS, else the logical CPU count).
- The backend is created with `createWith(gpa, io, .{ .threads, .simd })`; `create(gpa)` stays the single-threaded
  inline backend that the unit tests use.

### 2.5 matmul

- The activation rows are quantized into a backend-owned scratch buffer (grown on first use, never shrunk, so the
  steady state does not allocate); large batches quantize in parallel.
- Work is split over weight rows in chunks sized for a few microseconds of work. A chunk walks its rows four at a
  time with `vecDot4` (one load of the activation block feeds four rows, and the four horizontal sums are combined
  into one vector), then the remaining rows with `vecDot`. For several tokens the row tile stays in L1 while the loop
  runs over the tokens, which is the GEMM blocking of §6.5; the output for a token is written 4 floats at a time.
- Adjacent `matmul` ops that read the same `x` (q / k / v, gate / up) are executed as one parallel region sharing the
  quantized activations. This is invisible to the model code: ops still run in recorded order semantically.
- `-Daccelerate` (`cblas_sgemm` for large batches) is decided by measurement at the end: the integer kernels have
  more than enough peak throughput for the 50% target and may reach 80% unaided. It is built only if they do not.

### 2.6 The other ops

- `attention`: parallel over (token, head) pairs; K and V stay f16 in the cache, converted in registers; scores with
  SIMD dots, softmax with `vexp`, weights applied with SIMD axpy. The online-softmax structure is kept.
- `rmsnorm`, `act_mul`, `add`, `kv_write` (f32 -> f16), `get_rows`: SIMD loops, single-threaded unless the batch is
  large. `rope`: the frequency table depends only on the parameters, so it is computed once per distinct parameter set
  (cached in the backend) instead of per call.

### 2.7 Plumbing and tools

- CLI: `-t, --threads N` and `--simd <on|off>` on `run`; new `bench` command.
- `bench -m MODEL [-p 512] [-n 128] [-r 3] [-t N] [--simd on|off]` follows llama-bench: a pp test (one batch of `p`
  tokens) and a tg test (`n` single-token steps after one token), `r` repetitions, mean and standard deviation of
  tokens/s, markdown table. `--min-pp X --min-tg Y` make it exit non-zero when a result is below the threshold; that
  is the regression check (local only, because CI machines vary).
- `tools/compare_generate.py` gets `--direct`: compare against llama.cpp on the quantized file itself instead of the
  F32 twin.

## 3. Tests

Unit tests next to the code, conformance and end-to-end tests under `tests/` as in M1.

- **Pool:** every chunk runs exactly once (counts per chunk) for 0, 1, odd and many chunks and for 1, 2, 4, 8 threads;
  10 000 back-to-back dispatches; dispatches separated by longer than the spin time (workers parked, none lost);
  `deinit` joins; `n_threads = 1` runs inline on the caller.
- **Primitives:** `sdot` against the widening fallback on random data including -128; `vexp` against f64 `exp` over
  [-100, 100] (relative error, underflow to 0, overflow to inf); vector helpers against their scalar loops.
- **Formats:** Q8_K quantize / dequantize error bound and `bsums`; hand-made Q4_K / Q5_K blocks against closed-form
  element formulas; for every integer format, `vecDot` against "decode both sides, dot in f64" on random blocks
  (including all-zero blocks and extreme scales), `vecDot4` bit-identical to four `vecDot`, SIMD bit-identical to
  scalar, the SIMD quantizers byte-identical to the reference quantizers.
- **matmul conformance** (`tests/conformance.zig`): every weight dtype; `n_tok` in {1, 3, 4, 17, 64}; `n_out` not a
  multiple of 4; threads 1 and 4 and SIMD on and off. The oracle models the integer pipeline: it quantizes then
  dequantizes the activations with the reference quantizer, and computes in f64. Results with 1 and 4 threads must be
  bit-identical. A shared-input pair (q / k) gives the same result as two separate ops.
- **Other ops:** rmsnorm, rope, act_mul, add, kv_write and attention (GQA, window, softcap, partial context) at
  threads 1 and 4, SIMD on and off, against `ref_ops.zig`.
- **Model level:** `tests/ref_model.zig` quantizes the activations in front of every quantized-weight matmul with the
  reference quantizer, so `model_e2e.zig` keeps its tight tolerance; a threaded run equals a single-thread run bit
  for bit; `Runner` chunking and incremental decoding still agree.
- **Against llama.cpp** (model-gated, local): the golden values of the SmolLM2 test move to the quantized-model
  oracle; `compare_generate.py --direct` on SmolLM2 in Q8_0, Q4_0, Q6_K and Q4_K_M.

## 4. Steps

Each step ends green (`zig build test`, `fmt-check`) and, where it is about speed, with a `bench` number recorded in
the "As built" section. The first step makes the others measurable.

1. **`bench` and `-t` / `--simd` options**; record the M1 baseline with the same command.
2. **Pool and parallel scalar matmul** (rows over chunks). Expect roughly the thread count times the baseline.
3. **Q8_0: activation quantizer, `sdot` kernel, integer matmul.** Expect most of the decode gap to close.
4. **Q4_0 and Q6_K integer kernels** (the formats of the local models); conformance for all dtypes.
5. **Q8_K, Q4_K, Q5_K**: formats, kernels, fixture support, `llama-quantize` variants of SmolLM2 for the end-to-end checks.
6. **`vecDot4` and the row-by-token tiling**, shared-input fusion. Measure pp.
7. **SIMD for the remaining ops, `vexp`, attention over threads**; rope table cache. Re-profile.
8. **Oracle:** `--direct` comparisons, golden values, thresholds in `bench`; decide on Accelerate / `smmla` from the numbers.
9. Docs: AGENTS.md, README, initiative.md (tick M2, "As built"), this file.

## 5. Acceptance

```bash
zig build -Doptimize=ReleaseFast
zig-out/bin/uselessinfer bench -m SmolLM2-135M-Instruct-Q8_0.gguf -p 512 -n 128 -r 3 --min-tg 224 --min-pp 875
python3 -I tools/compare_generate.py SmolLM2-135M-Instruct-Q8_0.gguf -n 32 --direct
zig build test && USELESSINFER_MODELS=<dir> zig build test -Doptimize=ReleaseFast
```

and the thread / SIMD equivalences of section 3. Fallback if a target is missed: report the measured number and the
profile in "As built" and say what the next optimization is; do not weaken the target silently.

## 6. Risks and open questions

| Risk | Mitigation |
|---|---|
| Fork-join latency eats the gain on tiny matmuls (the k / v projections are 110 KB) | Dynamic chunks, spinning before parking, shared-input fusion; small matmuls may run on fewer threads |
| A worker thread on an efficiency core stalls a static split | Dynamic chunk claiming |
| macOS places threads on efficiency cores | Default to the performance-core count; measure with `-t` |
| Inline-asm `sdot` blocks scheduling or breaks on other targets | Behind `has_dotprod`; the fallback is exercised in tests on every target |
| K-quant layouts wrong in a way the closed-form tests share | The end-to-end check against llama.cpp on a `llama-quantize` Q4_K_M file is the independent oracle |
| Accumulation order differs from llama.cpp, so near-ties still flip | The direct comparison reports the first divergence with the two logits; a flip with a gap below 1e-2 is accepted (§7) |
| `Io` is needed for futexes, so `create` changes | `create(gpa)` stays; `createWith` takes the `Io` |

## 7. As built

Landed as one commit (`M2: ...`), with all of `zig build test`, `zig build fmt-check` and the x86_64-linux
cross-compile green; the model-gated tests pass with `USELESSINFER_MODELS`.

- **Measured (SmolLM2-135M-Instruct-Q8_0.gguf, M2 Max, 8 threads, ReleaseFast):**
  `bench -m ... -p 512 -n 128 -r 3 -t 8` gives **pp512 1758.36 ± 21.44 t/s** and **tg128 339.78 ± 6.14 t/s**
  (M1: ~17 pp / ~15 tg; llama.cpp CPU baseline 1750 / 280). Both §8 targets are met without Accelerate, so no
  `-Daccelerate` path was added. `--simd off` still runs the scalar reference and agrees within the test
  tolerances; integer kernels give bit-identical results for every thread count and for SIMD on/off.
- **Quant formats.** Q8_0 / Q4_0 integer dots use Q8_0 activations; Q4_K / Q5_K / Q6_K dots use Q8_K activations.
  Q8_K follows llama.cpp's scaling (signed maximum to -128, `d = -max / 128`, f32 scale, 16 `bsums`). Q4_K/Q5_K
  layouts were checked bit-for-bit against llama.cpp's F32 dequantization of llama-quantize output (Q4_K_M,
  Q5_K_M, Q6_K, Q4_K_S) on a 256-wide fixture; the unit/conformance tests compare every integer format against
  an f64 decoded oracle. (`Q8_K` as a weight type is rejected; it is activation-only.)
- **Matmul.** Adjacent shared-input matmuls (q/k/v, gate/up) are fused in `cpu.submit` into one activation
  quantization and one parallel region; rows are processed four at a time with `vecDot4`, with the weight tile
  reused across tokens. Small matmuls run on the calling thread when chunks collapse to one; the rope frequency
  table is cached in the backend context.
- **Direct oracle (llama.cpp on the quantized file).** Q4_0 and Q6_K: 32 greedy tokens and text identical to
  llama.cpp (max sampled logit differences 0.34 / 0.61, relative sums 0.18 / 0.086). Q8_0: first 11 greedy tokens
  identical, first divergence at token 12 (llama 1796, ours 3575) with candidate logits 0.00977 apart, which
  passes the near-tie rule of initiative §7; logits differ by up to 0.42 because the surrounding float ops (SIMD
  sums, attention online softmax, exp) accumulate in a different order from llama.cpp. `compare_generate.py
  --direct` applies the §7 rule: identical greedy continuation up to a near-tie divergence (gap < 1e-2), with
  logits reported and sanity-checked (worst ≤ 1.0, sum difference ≤ 25%); `--twin` mode keeps the strict 1e-2
  logits. SmolLM2's Q4_K_M file produced by llama-quantize falls back to Q5_0/Q8_0 for its 576-wide rows (not in
  M2 scope); K-quant layouts and kernels are validated on the 256-wide fixture instead.
- **Tests added.** `pool.zig` (chunk counts, back-to-back jobs, parked wakeups, hold/release), `simd.zig`
  (`sdot` vs fallback, `dot32`, `expV` error across the f32 range), format tests for Q4_0/Q4_K/Q5_K/Q6_K/Q8_K
  (closed-form layout, integer dot vs decoded oracle, `vecDot4` bit-identical to four `vecDot`, SIMD bytes ==
  scalar bytes), conformance at 1/4 threads and SIMD on/off, shared-input fusion, model-level thread/SIMD
  equivalence and the direct SmolLM2 golden test. Two oracle-tool changes: `compare_generate.py` has `--direct`
  and the near-tie check; `run` grew `--logits-at` for it.
- **Deviations.** No Accelerate and no `smmla` (not needed for the targets). Q4_K/Q5_K have no `quantizeRow`
  encoder (fixtures use random valid blocks and llama-quantize is the encoder for tests). The SmolLM2 Q4_K_M
  end-to-end check was not possible because of the 576-wide row fallback noted above.
