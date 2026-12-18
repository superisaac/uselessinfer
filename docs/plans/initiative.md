# uselessinfer: High-Performance Inference Engine in Zig — Initiative Plan

| Item | Content |
|---|---|
| Status | Living plan. Implementation is under way: the boxes in §9 show which milestones have landed, and each milestone section records where the implementation deviated from the original draft. |
| Date | 2026-12-16 |
| Toolchain | Zig 0.16.0 (installed and verified locally); macOS arm64 is the first-class platform |
| License | MIT (decided) |
| Follow-ups | Before each milestone starts, add `docs/plans/mN-<name>.md` (interface sketch + test list); tick the progress boxes in §9 when it is done |

## 0. Summary

**What.** A single-binary, zero-third-party-dependency LLM inference engine written in Zig. It loads models from GGUF, supports dense and MoE models, has CPU (optional SIMD) and Metal backends, and offers several KV-cache strategies. CUDA and further backends are interface-only: reserved, not implemented.

**How we keep it small.** vLLM's scheduling and KV management, oMLX's Apple-Silicon tiered caching, and llama.cpp's GGUF / quantization / backend abstractions are squeezed into **four extension seams**: `Backend`, `Arch`, `Quant`, `KVSpec`. Everything else is a concrete struct: no inheritance, no plugin system.

**Key assumptions already verified** (Appendix A; throwaway spikes under `/tmp`, nothing was written into this repo):

- Zig 0.16 compiles an ObjC shim and links Metal; runtime MSL compilation works; page-aligned mmap memory can be wrapped zero-copy as an `MTLBuffer`.
- `@Vector` f32 FMA lowers to NEON `fmla`, but LLVM does **not** form `sdot` from an int8 dot product written with `@Vector`. Inline asm is needed (verified correct).
- Zig 0.16 removed `std.Thread.Pool`, so the CPU backend needs its own fork-join pool.
- This machine has the full llama.cpp toolset (build 12977) and three test models, so we have a reference oracle and a performance baseline (§8).

**Roadmap.** M0 scaffolding → M1 GGUF + scalar CPU dense inference → M2 CPU performance → M3 scheduler + KV options → M4 Metal → M5 MoE → M6 prefix cache / tiering / serving → M7 extension pool. M3 and M4 can run in parallel.

**Decisions that need your confirmation** are in §12. Each has a default, and we proceed with the default unless told otherwise.

---

## 1. Goals and Non-goals

### Goals

| # | Goal | Acceptance |
|---|---|---|
| G1 | Load GGUF: zero-copy mmap, split files, mixed-quantization files | `inspect` output matches `llama-gguf`; malformed files return errors instead of panicking |
| G2 | Backends: CPU (optional SIMD, multi-threaded) + Metal; CUDA / Vulkan etc. reserved | The same model code gives matching results (within tolerance) on both backends; the conformance suite passes |
| G3 | Models: dense decoder + MoE | llama / qwen2 / qwen3 / olmoe / qwen3moe / mixtral match llama.cpp |
| G4 | Multiple KV-cache options | Layout × element type × window × prefix cache × tiering, composed by configuration without adding attention kernels |
| G5 | Serving | Continuous batching, chunked prefill, preemption, full sampling, OpenAI-compatible HTTP |
| G6 | Small and extensible | A new architecture takes ≤ 100 lines; touch points for a new backend / quant / KV spec are listed in §11 |

### Non-goals (not in this plan)

Training and fine-tuning · multi-node / TP / PP (interfaces reserved only) · vision and multimodal (embedding-injection point reserved) · every llama.cpp architecture · full Jinja · Windows · Anthropic API · a general graph compiler · models larger than physical memory (expert offload)

---

## 2. References and What We Take From Them

| Reference | What we take | Where it lands | What we deliberately skip |
|---|---|---|---|
| vLLM v1 | Block-based KV + block table + ref counting; token-budget scheduling with no prefill/decode phases, chunked prefill, preemption by recompute; hash-chain prefix cache + LRU free queue; `KVCacheSpec` / KV groups for sliding-window + full-attention hybrids; `slot_mapping` for KV writes; MoE token grouping by expert | `kv/` `engine/` `model/moe` | Multi-process / ZMQ, TP / PP, CUDA graphs (reserved only), LoRA |
| oMLX | Apple Silicon first; vLLM-style block KV with prefix sharing + CoW; RAM hot tier + SSD cold tier (cache hits survive restarts); KV compression (Affine4/8); multi-model LRU residency / TTL / memory guard; OpenAI-compatible API | `kv/tier` `kv/store` `server/` | Python / MLX dependency, Anthropic API, VLM / embedding / reranker engines |
| llama.cpp / ggml | GGUF; quant block layouts and "quantize activations to Q8 + integer dot product"; backend abstraction (buffers, `supports_op`, `buffer_from_host_ptr`, async / events capability bits); Metal kernel tiers (`mul_mv` / `mul_mm` / `mul_mv_id`); zero-copy mmap; `llama-eval-callback` for per-layer diffing | `gguf/` `quant/` `backend/` | General compute graph and scheduler (we use a recorded op list instead); no code is copied |
| MLX | CPU/GPU-shared buffers on unified memory; fused ops (rms_norm / rope / sdpa) | `backend/metal` | Lazy compute graph |
| SGLang | RadixAttention (radix-tree prefix cache) | Alternative design | We start with the simpler hash chain |

Licensing note: this project is **MIT-licensed** (decided, §12). llama.cpp and MLX are MIT too; vLLM is Apache-2.0; oMLX's license was not checked, so we treat it as a design reference only. The rule stays **read the design, write our own implementation**; do not copy code. If a kernel from an MIT project (llama.cpp, MLX) really must be ported, keep its copyright notice and permission text and record it in `THIRD_PARTY_NOTICES.md`. Do not copy vLLM (Apache-2.0) code verbatim, so the repository stays purely MIT.

---

## 3. Design Principles

1. **Four seams, everything else concrete.** `Backend` (vtable), `Arch` (comptime registry), `Quant` (comptime registry), `KVSpec` (tagged union). All other modules are plain structs composed directly.
2. **Recorded execution.** Model code appends ops to a `Cmd` list, and each step does one `backend.submit(ops)`. CPU runs them in order; Metal encodes them into one command buffer; CUDA can use a stream or graph capture. Fusion, profiling and debugging all operate on the op list, never on model code.
   - Why not a ggml-style compute graph: the op sequence of LLM inference is static and decided by model code. A graph would need shape inference, memory planning and topological scheduling, which is a whole infrastructure layer. If we ever want a graph, we can add a pass over the op list before `submit` without touching model code.
   - Why a vtable instead of comptime generics: the backend is chosen at run time (`--backend`), generics would infect the whole code base, and there is one `submit` call per step, so the indirect call is free.
3. **Data-driven models.** One generic `Decoder` plus a ≤ 100-line declaration per architecture (hyperparameter keys, tensor names, a few switches).
4. **One kernel, many policies.** The paged attention kernel takes `(block_table, block_size, window, kv_dtype)`. Contiguous is the single-block special case, a sliding window is "free the blocks outside the window", and quantization is a dtype parameter. KV options therefore do not multiply kernels.
5. **No allocation in the hot path.** A per-step arena plus a workspace pre-sized from `max_num_batched_tokens`.
6. **Reference first, optimize second.** Every op gets a naive oracle (f64 accumulation) and a conformance test before any SIMD / Metal version. Every optimization needs benchmark data.
7. **Reserved is not implemented.** For CUDA we ship only a stub, an implementation guide and the conformance suite.
8. **Size budget (soft).** Core Zig code ≤ ~10k lines (excluding `.metal` and tests); single file ≤ ~500 lines.

### Hard-to-reverse decisions

| Decision | Reason |
|---|---|
| Tensor follows the ggml convention (`ne[0]` innermost, `nb` in bytes) | Matches GGUF, so no transposition at load time |
| Recorded op list + asynchronous `submit` / single `sync` | Fits both Metal encoding and CUDA streams / graphs |
| Attention has exactly one paged path | Every KV option becomes a parameter |
| Activations are f32 at first | Correctness first; f16 / bf16 activations are an optimization after M4 |
| Pin Zig 0.16.0 | The std library is moving fast (`std.Io` rework, `Thread.Pool` removal) |
| KV grouped by `KVSpec` | Hybrid attention, MLA and state caches are new variants, not scheduler changes |

---

## 4. Architecture

```text
 CLI / HTTP server --> Tokenizer
        |                  |
        v                  v
   +-----------+  SchedulerOutput  +-----------+  Cmd list   +---------------------+
   | Scheduler | ----------------> |  Runner   | ----------> | Backend (vtable)    |
   | budget    | <---------------- | + Sampler | <---------- |  cpu | metal | cuda*|
   | preempt   |  sampled tokens   +-----+-----+   logits    +----------^----------+
   +-----+-----+                         | forward(batch)               | alloc / wrapHost
         | allocate / free / match       v                              |
   +-----v-----+   KVLayer views    +-----------+  weights (mmap)  +-----+------+
   | KV Manager| -----------------> |  Model    | <--------------- | GGUF+Quant |
   | pool/hash |                    |  (Arch)   |                  +------------+
   | tiers     |                    +-----------+
   +-----------+                                         (* cuda: stub only)
```

**Data flow of one step (`Engine.step()`)**

1. The Scheduler picks the sequences for this step within the token budget: running ones first, then waiting ones in FCFS order. For a new sequence it calls `matchPrefix` to skip already-cached tokens, then `allocate`. If blocks run out it preempts (frees blocks, puts the request back at the head of the waiting queue, recomputes later).
2. The Runner builds a `Batch`: flat `tokens` / `positions` / `slot_mapping` / `cu_seqlens` / `block_tables` / `ctx_lens` / `logits_idx`.
3. `Model.forward` records the Cmd list: `get_rows → N × [rmsnorm, qkv matmul, rope, kv_write, attention, o matmul, rmsnorm, ffn or moe] → rmsnorm → get_rows(logits_idx) → lm_head`.
4. `backend.submit()` + `sync()`, then read back the logits.
5. The Sampler samples per sequence; the Scheduler updates state (finished / stop strings); the detokenizer streams output.

**Dependency direction** (depend only to the left): `core ← gguf, quant ← backend ← kv, model ← engine ← server, main`.

---

## 5. Directory Layout (target shape, created milestone by milestone)

```text
uselessinfer/
├── build.zig, build.zig.zon       # -Dmetal -Dsimd -Dcuda; steps: run / test / fmt / fmt-check
├── src/
│   ├── root.zig                   # library entry
│   ├── main.zig                   # CLI dispatcher: inspect | run | tokenize | bench | serve
│   ├── cli/                       # args.zig (option parsing), run.zig, tokenize.zig, bench.zig, serve.zig
│   ├── core/                      # dtype, tensor (Buffer / Tensor / Workspace), diag (loader error text)
│   ├── gguf/                      # file (mmap + parse), inspect, writer (test fixtures only); split shards later (M5)
│   ├── quant/                     # formats (registry + Format), q8_0, q4_0, q6_k, q4_k, ...
│   ├── backend/
│   │   ├── backend.zig            # Backend / VTable / Caps / Buffer / Op / Cmd
│   │   ├── registry.zig           # comptime backend registry, --backend auto, Fallback composition (M4)
│   │   ├── cpu/                   # cpu, matmul, norm_rope, attention, elementwise; pool, simd, moe later
│   │   ├── metal/                 # metal.zig, shim.m, kernels/*.metal (M4)
│   │   └── cuda/                  # cuda.zig (stub), README.md (implementation guide)
│   ├── model/
│   │   ├── hparams.zig            # GGUF metadata -> hyperparameters
│   │   ├── arch.zig + arch/       # the Arch declaration + registry; llama, qwen2, qwen3, olmoe, ... (each <= 100 lines)
│   │   ├── weights.zig            # tensor-name mapping + shape checks; zero-copy over the mmap via wrapHost
│   │   ├── decoder.zig            # generic Decoder: GQA, qk-norm, rope, sliding window, dense / MoE FFN
│   │   ├── model.zig              # Model = hparams + arch + weights; Model.load
│   │   ├── fixture.zig            # deterministic tiny llama GGUF generator for tests
│   │   └── moe.zig                # Cmd sequence for routing and expert FFN (M5)
│   ├── kv/
│   │   ├── kv.zig                 # aggregator
│   │   ├── store.zig              # device-side K/V buffers (via backend.alloc) and KVLayer views
│   │   ├── spec.zig               # KVSpec / KVConfig / the plan: groups, block counts, budget (M3)
│   │   ├── block_pool.zig         # free queue + ref counts + the hash a cached block keeps (M3, M6)
│   │   ├── manager.zig            # block tables, slot mapping, window freeing (M3); `take`, the place a cached block is recycled (M6)
│   │   ├── prefix.zig, cache.zig  # the hash chain; PrefixCache: index, attach, register, evict, flush (M6)
│   │   └── tier.zig, lru.zig      # RAM hot tier / SSD cold tier, and the LRU map under them (M6)
│   ├── engine/                    # runner, sampler (M1); executor, request, scheduler, engine (M3); fingerprint (M6); spec (M7)
│   ├── tokenizer/                 # bpe, pretok, unicode tables, chat templates, stop strings; spm later
│   └── server/                    # api (wire format), service (the engine thread), http, server (listener) (M6)
├── tools/                         # compare_llama.py (inspect / tokenize), compare_generate.py (logits / greedy text), gen_unicode.py, bench_server.py (TTFT), openai_sdk_check.py, bench_spec.py (speculative decoding)
├── tests/                         # ref_ops + ref_model (f64 oracles), conformance (per backend), model_e2e, engine_e2e (+ engine_harness)
├── bench/
└── docs/plans/initiative.md
```

---

## 6. Core Design

### 6.1 Tensor / DType / Workspace

```zig
pub const DType = enum(u8) { f32, f16, bf16, i32, q8_0, q4_0, q4_k, q6_k }; // more are added with quant formats

pub const Tensor = struct {
    buf: *const Buffer,
    off: usize = 0,
    dtype: DType,
    ne: [4]u32, // element counts; ne[0] is the innermost dim (same convention as GGUF / ggml)
    nb: [4]usize, // byte strides; for quantized types nb[1] is the byte size of one row
};
```

- A Tensor is a view and owns no memory. Activations come from a `Workspace` (bump allocation inside one device buffer, reset every step).
- Four dims are enough: `[n_tokens, heads, head_dim]`, and expert weights `[in, out, n_expert]`.

### 6.2 GGUF Loading

- `gguf.File.open`: read-only mmap (`std.Io.File.MemoryMap`) → parse the header (magic `GGUF`, version 3, `tensor_count` u64, `kv_count` u64) → metadata table → tensor-info table (name → dtype, ne, offset). The data region starts at `align_up(end of info, general.alignment)` (default alignment 32); tensor `offset` is relative to the data region.
- **Large arrays are not expanded.** `tokenizer.ggml.tokens / scores / merges` only record `(offset, count, elem_type)`; the tokenizer builds its tables once.
- **Split files.** Recognize `*-0000N-of-0000M.gguf` (`split.no` / `split.count`) and merge into one view. The local `llama-gguf-split` can generate test shards. **Deferred to M5, then left open** (the first split models are the large MoE targets; M5 did not implement them); until then a sharded model fails to load with a missing-tensor error.
- **Defensive parsing (GGUF is untrusted input).** All lengths and offsets use checked arithmetic and are compared against the file size; caps on kv count, tensor count, string and array length; big-endian files are rejected; failures return errors. Backed by fuzz tests.
- **Mixed quantization.** Tensors in one file may have different types. In the local "Q4_0" model `output.weight` is Q6_K (Appendix C).
- **Tied embeddings.** If `output.weight` is missing, fall back to `token_embd.weight` (SmolLM2 does this).
- **Hyperparameters.** `HParams.fromGguf` reads `{arch}.*` keys with llama.cpp's defaults (`head_count_kv` = `head_count`, `key_length` = `embedding_length / head_count`, `rope.freq_base` = 10000, ...). A missing required key or an inconsistent combination returns an error and leaves a message that names the key in a `core.Diag` buffer. Library code never logs (so negative tests stay quiet); the CLI prints the message. Implausible values (more than 4096 layers, absurd widths) are rejected so that later products of dimensions cannot overflow.
- We use `gguf.File` directly. If safetensors is added later, we extract a `WeightSource` then (not now).

### 6.3 Quantization Formats (seam: Quant)

- `quant/formats.zig`: `Format{ block_elems, block_bytes, dequantRow, quantizeRow?, vecDot, dot_type }`, built at comptime as a `std.EnumArray(DType, Format)`.
- **First batch:** F32 / F16 / BF16 / Q8_0 / Q4_0 / Q6_K (M1; what the three local models need) → Q4_K / Q5_K / Q8_K (M2) → Q4_1 / Q5_0 / Q5_1 / Q3_K / Q2_K / MXFP4 as needed (MXFP4 is needed by gpt-oss). The IQ family is not planned.
- **Activation quantization happens inside matmul.** On CPU the activation row is first quantized to Q8_0 / Q8_K and then dotted with the weight row in integers (the llama.cpp approach). The Metal GEMV uses f32 / f16 activations against dequantized weights directly. **M1 keeps f32 activations everywhere** (weights are decoded on the fly); the integer kernels arrive in M2. Because llama.cpp does quantize activations, M1 is compared with llama.cpp running an F32 *twin* of the model: `llama-quantize --allow-requantize MODEL TWIN F32` dequantizes every tensor exactly, so the oracle sees the same weights without activation noise (`tools/compare_generate.py`). Against the quantized file itself llama.cpp drifts by about 0.2 in the logits and flips near-tie greedy tokens (SmolLM2 Q8_0 diverges at token 12); that gap closes with M2's integer kernels.
- Adding a quant type = one file (block struct + dequant + dot) + one table row + (Metal) one kernel instantiation line.

### 6.4 Backend Interface (seam: Backend)

```zig
pub const Backend = struct {
    ctx: *anyopaque,
    vt: *const VTable,

    pub const Kind = enum { cpu, metal, cuda, vulkan }; // cuda / vulkan are reserved only

    pub const Caps = struct {
        unified_memory: bool, // device can access host pointers directly (true on Apple Silicon)
        wrap_host_ptr: bool, // can wrap mmap'd weights zero-copy (cf. ggml's buffer_from_host_ptr)
        async_submit: bool,
        max_buffer_bytes: usize, // Metal: maxBufferLength (18.7 GiB on this machine)
        weight_dtypes: std.EnumSet(DType),
    };

    pub const VTable = struct {
        kind: Kind,
        caps: Caps,
        // memory
        alloc: *const fn (ctx: *anyopaque, bytes: usize, usage: Usage) Error!Buffer,
        free: *const fn (ctx: *anyopaque, buf: Buffer) void,
        wrapHost: *const fn (ctx: *anyopaque, gpa: Allocator, host: []align(std.heap.page_size_min) const u8) Error![]Buffer, // may return several segments
        upload: *const fn (ctx: *anyopaque, dst: Buffer, off: usize, src: []const u8) Error!void,
        download: *const fn (ctx: *anyopaque, src: Buffer, off: usize, dst: []u8) Error!void,
        // execution
        supports: *const fn (ctx: *anyopaque, op: *const Op) bool,
        submit: *const fn (ctx: *anyopaque, ops: []const Op) Error!void, // in-order semantics, may be asynchronous
        sync: *const fn (ctx: *anyopaque) Error!void,
        deinit: *const fn (ctx: *anyopaque) void,
    };
};
```

**The Op set** (the whole "instruction set" a new backend implements, 11 ops):

```zig
pub const Op = union(enum) {
    get_rows: struct { out: Tensor, table: Tensor, ids: Tensor }, // embedding / pick last-token rows
    rmsnorm: struct { out: Tensor, x: Tensor, w: ?Tensor, eps: f32 }, // qk-norm reuses this via a reshaped view
    matmul: struct { out: Tensor, x: Tensor, w: Tensor }, // out[t,o] = sum_i x[t,i] * w[o,i]; w may be any dtype
    rope: struct { q: Tensor, k: Tensor, pos: Tensor, p: RopeParams },
    kv_write: struct { kv: KVLayer, k: Tensor, v: Tensor, slots: Tensor },
    attention: struct { out: Tensor, q: Tensor, kv: KVLayer, meta: AttnMeta, scale: f32, softcap: f32 },
    act_mul: struct { out: Tensor, gate: Tensor, up: Tensor, act: Act }, // silu / gelu(gate) * up
    add: struct { out: Tensor, a: Tensor, b: Tensor },
    moe_route: struct { ids: Tensor, weights: Tensor, logits: Tensor, p: RouteParams },
    matmul_id: struct { out: Tensor, x: Tensor, w: Tensor, ids: Tensor }, // picks the expert per ids
    moe_combine: struct { out: Tensor, y: Tensor, weights: Tensor, shared: ?Tensor },
};
```

- A new op = one new variant + a CPU reference implementation. If another backend has not implemented it yet, `supports()` returns false and the fallback mechanism takes over.
- **Fallback composition `Fallback{primary, secondary}`.** Ops the primary does not support run on the CPU; `submit` splits the list into contiguous runs and inserts a `sync` between them. It is enabled by default only when `unified_memory` is true (Apple Silicon, zero-copy), so a Metal backend can be developed incrementally instead of all at once.
- **Semantics reserved for CUDA.** Generic code never assumes host-visible pointers; upload / download go through the vtable; `submit` is asynchronous and `sync` is the only synchronization point; graph capture / events / `all_reduce` can be added later as optional entries (`?*const fn`, default null) without breaking existing backends.
- The `Caps` fields mirror ggml's `ggml_backend_dev_caps` (`async`, `buffer_from_host_ptr`, `events`, `host_buffer`).

Model code only "records":

```text
cmd.rmsnorm(h, x, w.attn_norm, eps)
cmd.matmul(q, h, w.wq) ; cmd.matmul(k, h, w.wk) ; cmd.matmul(v, h, w.wv)
cmd.rope(q, k, pos, rope_params)
cmd.kv_write(kv[l], k, v, slots) ; cmd.attention(a, q, kv[l], meta, scale)
...
try backend.submit(cmd.ops()) ; try backend.sync()
```

### 6.5 CPU Backend (optional SIMD)

- **Two instantiations of one source.** Kernels are generic over a comptime vector width: `vl = 1` is the scalar path, `vl = std.simd.suggestVectorLength(f32)` is SIMD. `-Dsimd=on/off` controls whether SIMD is compiled in; when both are compiled in, `--simd=on/off` switches at run time (A/B comparison and debugging).

```zig
pub fn Kernels(comptime vl: comptime_int) type { // vl = 1 is the scalar path, same source
    return struct {
        const V = @Vector(vl, f32);

        pub fn dotF32(n: usize, x: [*]const f32, y: [*]const f32) f32 {
            var acc: V = @splat(0);
            var i: usize = 0;
            while (i + vl <= n) : (i += vl) {
                const xv: V = x[i..][0..vl].*;
                const yv: V = y[i..][0..vl].*;
                acc = @mulAdd(V, xv, yv, acc);
            }
            var s = @reduce(.Add, acc);
            while (i < n) : (i += 1) s += x[i] * y[i];
            return s;
        }
    };
}

pub const simd = Kernels(std.simd.suggestVectorLength(f32) orelse 4);
pub const scalar = Kernels(1);
```

- **int8 dot product.** The spike showed that written as `@reduce(.Add, @as(@Vector(16, i32), a) * @as(@Vector(16, i32), b))`, LLVM emits `smull/saddl/addv` (with a horizontal reduction per block) and never `sdot`. So on aarch64 + dotprod we use inline asm (verified correct). x86 VNNI is analogous and still to be verified; everything else takes the portable fallback. Per-row accumulation stays in vector registers, and the horizontal reduction happens once at the end of the row.

```zig
inline fn dot16(acc: @Vector(4, i32), a: @Vector(16, i8), b: @Vector(16, i8)) @Vector(4, i32) {
    if (comptime has_dotprod) {
        var r = acc;
        asm ("sdot %[r].4s, %[a].16b, %[b].16b"
            : [r] "+w" (r),
            : [a] "w" (a),
              [b] "w" (b),
        );
        return r;
    }
    return portableDot16(acc, a, b);
}
```

- **Thread pool.** Our own fork-join with a single primitive, `parallelFor(ctx, n_chunks, fn)`. N-1 persistent workers plus the calling thread; static partition by row chunks; waiting backs off "spin → futex (`io.futexWait`)". The default thread count is the number of performance cores (8 P-cores + 4 E-cores on this machine).
- **matmul strategy.** Decode (GEMV) parallelizes over output rows and streams each weight once. Prefill (GEMM) is blocked: several weight rows × several activation columns per step to reuse loaded data. An optional `-Daccelerate` calls Accelerate's `cblas_sgemm` (AMX) during prefill; llama.cpp's BLAS path relies on exactly that on this machine (see §8).
- **attention.** Online softmax (flash style), walking the block table block by block, with KV dequantization fused into the dot product.
- **Memory.** Weights reference the mmap directly; activations are 64-byte aligned; optional `madvise(WILLNEED)` / `mlock`.

### 6.6 Metal Backend

- **Bridge.** A small ObjC shim (`shim.m`, C ABI, ~300 lines) plus MSL source embedded with `@embedFile`. `build.zig` compiles it only on macOS with `-Dmetal`. The spike verified: `addCSourceFile(.{ .file = ..., .flags = &.{"-fobjc-arc"} })` + `linkFramework("Metal")` + `link_libc = true`.
- **Shader distribution.** Default: compile at run time with `newLibraryWithSource` (no Xcode needed). Optional `-Dmetallib` compiles offline (the Metal toolchain is installed locally). Kernels are C++ templates with explicit `[[host_name]]` instantiations per quant type. Parameter structs are defined once in Zig and their MSL declarations are generated by comptime reflection, so the two sides cannot drift.
- **Memory.** Unified memory. Weights are wrapped with `newBufferWithBytesNoCopy` over the mmap region (page-aligned; pages are 16 KiB on Apple Silicon; zero-copy was verified in the spike). A single `MTLBuffer` has a `maxBufferLength` limit (18.7 GiB here), so `wrapHost` cuts the file into page-aligned segments no larger than that limit, and **a tensor never straddles two segments**. Qwen3-30B-A3B Q4_K_M is about 18.6 GB (17.3 GiB), already close to the limit; larger quantizations or smaller budgets will use this mechanism. Activations and KV use `storageModeShared`.
- **Submission.** One `submit` = one command buffer + one compute encoder. Start with serial dispatch, later move to concurrent dispatch with barriers inserted from tracked read/write ranges; parameters go through `setBytes`; pipelines are cached at startup; large batches are split into several command buffers to avoid the GPU watchdog. **As built (M4):** the encoder started serial and ended up concurrent, with the barriers derived from tensor ranges (`hazards.zig`); a step is one command buffer (no splitting was needed); the pipelines are created lazily, not at startup.
- **Kernel list** (by priority): `mul_mv_{f16,q8_0,q4_0,q4_k,q6_k}` (GEMV, simdgroup reduction), `mul_mm_*` (`simdgroup_matrix` 8×8 GEMM), `rms_norm`, `rope`, `kv_write`, `attention` (split-K for decode, tiled for prefill), `act_mul` / `add`, `get_rows`, `moe_route`, `mul_mv_id` / `mul_mm_id`, `moe_combine`.
- **Capability probing.** `supportsFamily` decides whether to enable `simdgroup_matrix`, bf16, etc. This machine is Apple8 (M2 Max, 30-core GPU); Metal 4's tensor API is left as a later optimization.
- **First acceptance item.** Run the zero-copy path on a real GGUF file mapping. The spike used anonymous pages; file mappings follow llama.cpp's approach, but this plan has not verified them yet.

### 6.7 CUDA and More Backends (reserved, not implemented)

Deliverables:

- `backend/cuda/cuda.zig`: a stub implementing the VTable; `supports()` is always false and everything else returns `error.Unsupported`.
- `backend/cuda/README.md`: an implementation guide that gives, per op, the semantics, layouts and tolerances.
- A generic conformance suite parameterized over any `Backend`; a new backend is done when it is all green.

Design constraints (so adding CUDA later does not change upper layers):

- Buffer abstraction + explicit upload / download; upper layers never assume host-visible pointers. Weight loading goes through `wrapHost` / `upload` (CUDA implements it as chunked H2D copies).
- KV is allocated through `backend.alloc`, and the attention `block_table` is a device-side i32 tensor.
- At run time `dlopen("libcuda.so")` resolves the driver API, so the build machine needs no CUDA toolkit; kernels ship embedded as PTX / cubin (offline nvcc, or explore Zig → nvptx64).
- Multi-device: `Device{backend, index}` + an optional `all_reduce` entry, reserved for TP.
- Vulkan / ROCm / WebGPU and others follow the same path: a new directory + a VTable implementation + one registry line.

### 6.8 Model Layer and MoE (seam: Arch)

**Generic Decoder:**

```text
x = get_rows(token_embd, tokens)
for l in layers:
    h = rmsnorm(x, attn_norm)
    q, k, v = matmul(h, wq / wk / wv)   (+bias)   ->  qk-norm  ->  rope(q, k)
    kv_write(kv[l], k, v, slots) ;  a = attention(q, kv[l], meta)
    x = x + matmul(a, wo)
    h = rmsnorm(x, ffn_norm)
    x = x + ffn(h)        # dense: act_mul(gate, up) -> down
                          # moe:   moe_route -> matmul_id x3 -> act_mul -> moe_combine (+ shared expert)
x = rmsnorm(get_rows(x, logits_idx), output_norm)
logits = matmul(x, output | token_embd)
```

**An Arch declaration only states differences:**

```zig
// model/arch/olmoe.zig
pub const arch: Arch = .{
    .name = "olmoe",
    .qk_norm = .full_width, // OLMoE applies RMSNorm over the whole q/k projection output; Qwen3 uses .per_head
    .rope = .neox,
    .ffn = .{ .moe = .{ .gating = .softmax, .norm_topk = false } },
};
```

- Switches that GGUF does not always carry (for example whether top-k weights are renormalized: no for OLMoE, yes for Qwen3-MoE) get defaults in the Arch declaration, overridden when metadata is present.
- First architectures: llama (including SmolLM2 / Llama 3 / Mistral), qwen2, qwen3, olmoe, qwen3moe, mixtral. Later, as needed: gemma2/3 (sliding window + softcap), gpt-oss (MXFP4 + attention sinks), deepseek2 (MLA).

**MoE design**

- **GGUF conventions.** Router `blk.N.ffn_gate_inp.weight`; experts are stacked 3D tensors `ffn_{gate,up,down}_exps.weight` (`ne = {in, out, n_expert}`; OLMoE: 2048 × 1024 × 64); shared experts `ffn_{gate,up,down}_shexp.weight` (optionally `ffn_gate_inp_shexp`); metadata `{arch}.expert_count / expert_used_count / expert_shared_count / expert_feed_forward_length / expert_weights_norm / expert_weights_scale / expert_gating_func / leading_dense_block_count`.
- **Three support levels.** A: classic softmax top-k (+ shared experts + leading dense layers). B: DeepSeek-style sigmoid + bias + group-limited routing + scaling. C: MXFP4 and clamped swiglu.
- **ids stay on the device.** `moe_route` writes the top-k `ids` / `weights` tensors and `matmul_id` reads them directly, so the forward pass needs no host sync midway.
- **The backend picks the execution strategy internally.** Small `n_tokens × k`: per-(token, expert) GEMV. Large: sort by expert and run grouped GEMM (the sort / align idea of vLLM's fused_moe).
- **Memory.** Experts are most of the weights. With unified memory and mmap, pages are faulted in lazily and only the experts that get hit become resident; the first few tokens after a cold start pay page faults, so we offer `--prefetch` (`madvise`).
- **Validation models.** OLMoE-1B-7B (local q4_0 / q8_0: 64 experts, top-8, no shared experts, softmax without renormalization, full-width qk-norm). Qwen3-30B-A3B Q4_K_M (128 experts, top-8, renormalized) is the M5 target. A random tiny MoE fixture goes into CI. The renormalization flags and similar switches come from memory of the HF / llama.cpp configs; at M5 the llama.cpp source is authoritative.

### 6.9 KV Cache (seam: KVSpec)

**Management and storage are separate:** `kv/manager` (scheduler-side bookkeeping) + `kv/store` (device-side buffers). Each layer declares its needs as a `KVSpec`; layers with the same spec form a `KVGroup` and share a block table.

```zig
pub const KVSpec = union(enum) {
    full: struct { n_kv_heads: u32, dk: u32, dv: u32 },
    sliding: struct { n_kv_heads: u32, dk: u32, dv: u32, window: u32 },
    // reserved: mla { latent_dim, rope_dim }, state { bytes } (Mamba / linear attention)
};

pub const KVConfig = struct {
    layout: enum { contiguous, paged } = .paged,
    block_size: u32 = 16,
    dtype_k: DType = .f16, // f16 / bf16 / q8_0 / q4_0
    dtype_v: DType = .f16,
    prefix_cache: bool = false,
    tier: ?Tier = null,
    budget: union(enum) { fraction: f32, bytes: usize, n_blocks: u32 } = .{ .fraction = 0.5 },

    pub const Tier = struct { ram_bytes: usize, ssd_dir: ?[]const u8 = null, ssd_max_bytes: usize = 0 };
};
```

**Option matrix**

| Dimension | Option | Implementation notes | Milestone |
|---|---|---|---|
| Layout | contiguous | One block of `block_size = max_len` per sequence: simplest for a single stream, no block-management overhead | M3 |
| Layout | paged | BlockPool + per-sequence block table; ref counting. No copy-on-write in M3: only full blocks are ever shared (by the prefix cache, M6) and tables are append-only; parallel sampling / beam would need it | M3 |
| Element type | f16 (default) / bf16 / f32 | K and V configurable separately | M3 |
| Element type | q8_0 / q4_0 | `kv_write` quantizes, attention dequantizes inline; 32-element blocks along head_dim | M3 |
| Element type | affine4 / affine8 (oMLX) | later | M7 |
| Window | full | | M3 |
| Window | sliding(window) | Blocks wholly outside the window are freed and their table entries written as 0 (vLLM's approach, without a reserved null block: see "As built (M3)"); no ring buffer, to stay compatible with prefix caching and preemption | M3 |
| Prefix reuse | hash chain | `hash = H(parent_hash, block_tokens, extra)`, only full blocks are cached; block tokens are re-verified on a hit to rule out collisions; `extra` carries an optional `cache_salt` | M6 |
| Tiering | RAM hot tier + SSD cold tier | Evicted hashed blocks are written to disk and read back on a prefix hit; hits survive restarts | M6 |
| Special caches | MLA latent / state caches | New `KVSpec` variants; the scheduler is unchanged | M7 |

**BlockPool (vLLM style)**

```zig
pub const Block = struct {
    id: u32,
    ref_cnt: u32 = 0,
    hash: ?u64 = null, // set once the block is full, cleared on eviction
    prev_free: ?u32 = null, // intrusive doubly-linked free queue, O(1) unlink
    next_free: ?u32 = null,
};
```

- All blocks are created once at startup. The head of the free queue is the LRU block. A hit "touches" the block (`ref_cnt += 1` and unlink it from the free queue). When a request finishes, its blocks are appended to the tail in **reverse** order (the last block is least likely to be hit again, so it is evicted first). Block tables are append-only.
- In-block layout is `[block_size][n_kv_heads][head_dim]`; `slot = block_id * block_size + offset`. There is no reserved null block (M3 as built): table entries outside the attended range are ignored and may hold anything.
- **Hybrid attention.** In M3 each `KVGroup` gets its own BlockPool with capacity split proportionally to its token budget. vLLM's "unified page size, one shared pool" is a later optimization. For prefix hits across groups we take the intersection of the per-group hits (vLLM's full + X approach).
- **SSD block files.** One file per block (all layers' K/V), sharded into directories by hash. The header carries a magic number, version, a **model fingerprint** (hash of architecture + shapes + dtypes, so a different model or quantization can never produce a false hit), `block_size`, KV dtypes, token ids and a payload checksum. At startup the directory is scanned to rebuild the index, and LRU eviction enforces the size cap. Compatibility with oMLX's safetensors block files is not a goal.

- **As built (M6).** The hash index of a group is a bucket array chained through the blocks (no allocation, no tombstones); a
  cached block also records its parent hash and its tokens, and a hit needs both to match, so the whole prefix is equal and not
  only its hash. A group with a window needs only the blocks the next token can see (the match is the longest prefix every group
  can supply). The pool recycles a block through `Manager.take`, where the cache saves it to the tiers and forgets it; blocks
  are hashed when they become full (after the step that filled them) and marked dirty for the persistent tier, which gets them
  when they are evicted, when the engine is idle and when it is destroyed. Files are `<dir>/<fingerprint>/<hh>/<hash>-g<group>.bin`
  (one file per block and group, not per block: the groups have different layers), with a header of 88 bytes, the token ids
  and the payload; the fingerprint (architecture, hyperparameters, tensor types and shapes, 12 KiB sampled from each tensor,
  cache layout) names a directory per model, so models that share a directory keep apart, and the size limit counts one
  model's files. Details and measurements: `docs/plans/m6-cache-server.md`.

**KV memory estimate:** `bytes/token = sum_layers n_kv_heads * (dk * sizeof(K) + dv * sizeof(V))`.

| Model | f16 | q8_0 (≈ ×0.53) | q4_0 (≈ ×0.28) |
|---|---|---|---|
| OLMoE-1B-7B (16 layers × 16 KV heads × 128) | 128 KiB/token | 68 KiB | 36 KiB |
| Qwen3-30B-A3B (48 layers × 4 KV heads × 128) | 96 KiB/token | 51 KiB | 27 KiB |

**Capacity planning** (like vLLM's `gpu_memory_utilization`): `n_blocks = (available memory × fraction − non-mmap weights − workspace) / block_bytes`. On Apple unified memory, available memory is `min(recommendedMaxWorkingSetSize, physical memory)` (25 GiB here).

### 6.10 Engine: Scheduler / Runner / Sampling

- **Scheduler (vLLM v1 style).** Each step has `token_budget = max_num_batched_tokens`. (1) Running sequences each take 1 token (or their remaining prefill chunk). (2) Waiting sequences are admitted FCFS, and the last one is truncated by chunked prefill. (3) When blocks run out we preempt by recompute, not by swapping. **There are no separate prefill / decode phases.**
- **Runner.** Build the `Batch` → `model.forward` → `sync` → read logits. `AttnMeta` consists entirely of device-side i32 tensors:

```zig
pub const AttnMeta = struct {
    n_seqs: u32,
    q_start: Tensor, // [n_seqs + 1] start of each sequence in the flat token dimension
    ctx_len: Tensor, // [n_seqs] total context length including this step's new tokens
    block_table: Tensor, // [n_seqs, max_blocks]; entries outside the attended range are never read
    block_size: u32,
    window: u32, // 0 = full
};
```

- **Sampler** (on the CPU at first): greedy, temperature, top-k, top-p, min-p, repetition / presence / frequency penalties, seed, logprobs. Later: GPU sampling, grammar / JSON constraints. (Speculative decoding by prompt lookup is built, see M7.)
- **Threading.** The engine runs the `step()` loop on one thread; server threads submit requests through an MPSC queue and read tokens through a per-request SPSC ring. Asynchronous Metal submission lets the CPU prepare the next step early (the idea behind vLLM's async scheduling, after M6). **As built (M6):** one mutex and two conditions instead of ring buffers (`server/service.zig`): connection threads queue a `Job` and wait for batches of events, the engine thread runs `step` with the mutex released, and a client that leaves cancels its job, which the engine drops.
- **`EngineConfig`:** `max_num_seqs`, `max_num_batched_tokens`, `max_model_len`, `kv: KVConfig`, `threads`, `backend`.

### 6.11 Tokenizer and Chat Templates

- Both local models use `tokenizer.ggml.model = gpt2` (byte-level BPE), with `pre` = `olmo` / `smollm`. **First batch:** byte-level BPE + hand-written pre-tokenizer state machines selected by `tokenizer.ggml.pre` (gpt2 / olmo / smollm / qwen2 / llama3) + Unicode L / N category tables (`tools/gen_unicode.py` generates compact range tables, because the Zig standard library has no regex). **Second batch:** SPM (`llama`). WordPiece is not planned.
- **As built (M1).** `src/tokenizer/`: `bpe.zig` (byte-to-unicode map, merge ranks, a linked list plus a heap per pre-token), `pretok.zig` (hand-coded matchers for the four regex families `gpt2` / `smollm` / `qwen2` / `llama3`, chosen through a name table over `tokenizer.ggml.pre`: `olmo` and `mpt` are gpt2, `starcoder` and `refact` are smollm, `llama-bpe` is llama3), `utf8.zig` (llama.cpp's validity rules before pre-tokenizing, and `Utf8Stream` for streaming detokenization), `unicode_tables.zig` (generated from Python's `unicodedata`; the 4302 letters and 80 digits that Unicode 16.0 added are held back because llama.cpp's tables predate them, and `gen_unicode.py --compare` proves that nothing else differs), `chat.zig` (ChatML only). `uselessinfer tokenize` exposes the tokenizer on its own. A model whose `tokenizer.ggml.model` is not `gpt2` (SPM: Llama 2, Mistral) fails with `UnsupportedTokenizer`; `run --prompt-ids` still works for it.
- BOS / EOS / `add_bos` behavior follows the GGUF metadata; `llama-tokenize` is the gold standard for diffing (`tools/compare_llama.py tokenize`).
- **Chat templates.** First, recognize and hard-code common formats (ChatML / Llama3 / Mistral, ...) by template substring, as llama.cpp does; a mini-Jinja subset comes later. **As built (M1):** only ChatML is recognized (the template text contains `<|im_start|>`); any other template means "no chat format" and `run --chat` says so. The template is recognized, not interpreted, so what a Jinja program would add is missing: SmolLM2's template injects a default system message when none is given, and ours does not (pass `--system`). **As built (M6):** the default system message is read out of the template text and written when a conversation has none; the OLMo format (OLMoE instruct) and Llama 3's were added, and a conversation that ends with an assistant message is left open for the model to continue; Mistral's `[INST]` formats need SentencePiece and are not there. The output is the text `llama-server /apply-template` renders from the same template, checked on SmolLM2 and OLMoE down to the token ids of `llama-tokenize`; the formatted prompt has its BOS where the template puts it and is tokenized without another.
- Streaming detokenization must handle UTF-8 sequences that straddle token boundaries, and stop strings. **As built (M6):** `tokenizer/stop.zig` holds back the longest tail of the text that could still become a stop string; the server applies it to the detokenized text and cancels the request when one completes.

### 6.12 CLI and Server

```bash
uselessinfer inspect model.gguf                       # metadata + tensor table
uselessinfer run -m model.gguf -p "..." -n 128 \
    --backend auto|cpu|metal --simd on|off -t 8 \
    --kv-layout paged --kv-dtype-k q8_0 --kv-dtype-v q8_0 --kv-block-size 16 \
    --prefix-cache --kv-ssd-dir DIR --kv-ssd-max-size 20G --temp 0
uselessinfer bench -m model.gguf -p 512 -n 128         # same methodology as llama-bench
uselessinfer serve -m model.gguf --port 8000           # M6
```

Server (M6): `std.http.Server` implementing `/v1/chat/completions`, `/v1/completions` (SSE streaming), `/v1/models`, `/health`, `/metrics`. Multi-model LRU residency / TTL / memory guard (the idea behind oMLX's EnginePool) goes to M7. **As built (M6):** `serve` binds 127.0.0.1:8000 by default, one thread per connection with keep-alive, requests tokenized on the connection thread, the engine on a thread of its own; the prefix cache is on by default there; SIGINT and SIGTERM stop it with the cache saved to the persistent tier. See the next section for what the API accepts and `docs/plans/m6-cache-server.md` for the rest.

---

## 7. Testing and Verification

| Layer | Content | Where it runs |
|---|---|---|
| Unit tests | Inside the source files: GGUF parsing (synthetic files), dequantization (against a reference implementation / known values), BlockPool invariants (random alloc / free / fork / evict sequences asserting that ref counts, the free queue and the hash index stay consistent), scheduling simulations (fake model), sampling, small tokenizer cases | CI, total < 30 s |
| Op conformance | Per `backend × dtype`, compare with `tests/ref_ops.zig` (naive, f64 accumulation). Tolerance: f32 relative 1e-5, f16 / quantized 1e-2. **A new backend must be all green.** | CI (CPU), local (Metal) |
| End-to-end diffing | The local llama.cpp tools: `llama-tokenize` (tokenizer gold standard), `llama-eval-callback` (per-layer tensor statistics, to find the first diverging layer), `llama-cli --temp 0` (greedy sequence), `llama-perplexity` (quality), `llama-bench` (performance) | Local; skipped when models are missing |
| Fuzz / property | Mutation fuzzing of GGUF headers and kv; random KV-manager operation sequences; scheduler invariants | Short runs in CI, long runs locally |
| Fixtures | `src/model/fixture.zig` generates deterministic random tiny llama models (any weight type) as GGUF bytes through `gguf/writer.zig`; an MoE variant landed with M5. This machine has no Python `gguf` / numpy, so the generator is written in Zig. `tests/ref_model.zig` is a naive f64 forward pass over such files, the oracle of `tests/model_e2e.zig` | CI |

**Numerical acceptance** (greedy decoding can flip on near-ties because of accumulation order, so we cannot require bit-identical tokens):

- logits cosine similarity ≥ 0.9999 (f32 activations, same prompt, same token position);
- the first 32 greedy tokens match, or at the first divergence the two candidates' logits differ by < 1e-2;
- on divergence, diff `llama-eval-callback` against our `--dump-tensors` per-layer statistics.

**Test models** are located via the `USELESSINFER_MODELS` environment variable (on this machine they live under the `models/` directory of the swiftinfer project).

---

## 8. Performance Targets and Benchmarks

**Local baseline** (llama.cpp build 12977, M2 Max 12-core CPU + 30-core GPU, 32 GiB; `llama-bench -p 512 -n 128 -r 2`; single measurement, order-of-magnitude only; re-run under identical conditions at acceptance time):

| Model | Quant | Backend | pp512 (t/s) | tg128 (t/s) |
|---|---|---|---|---|
| SmolLM2-135M-Instruct | Q8_0 | CPU (8 threads, with Accelerate BLAS) | 1750 | 280 |
| SmolLM2-135M-Instruct | Q8_0 | Metal | 21855 | 407 |
| OLMoE-1B-7B-0924-Instruct | Q4_0 | CPU (8 threads, with Accelerate BLAS) | 309 | 88.7 |
| OLMoE-1B-7B-0924-Instruct | Q4_0 | Metal | 2316 | 267.5 |

```bash
llama-bench -m MODEL.gguf -p 512 -n 128 -r 2 -ngl 0,99 -t 8 -o md   # ngl 0 = CPU, 99 = Metal
```

**Reading the numbers**

- OLMoE Q4_0 decode reads about 0.70 GB of weights per token (estimated from tensor sizes: 16 layers of attention + 8 of 64 experts + lm_head). 267 t/s ≈ 187 GB/s, about 62% of the spec bandwidth of a 30-core-GPU M2 Max (300 GB/s); the theoretical ceiling is about 430 t/s.
- SmolLM2-135M on Metal at 407 t/s is ≈ 2.5 ms per token, far below bandwidth limits: small-model decode is dominated by **encode / dispatch overhead**. The per-step CPU encode time of the Metal backend is a key metric for M4.

**Targets** (relative to the local llama.cpp baseline; recalibrate with profiles after M2 / M4):

| Milestone | Target |
|---|---|
| M2 (CPU) | tg ≥ 80% (SmolLM2 ≥ 224 t/s, OLMoE ≥ 71 t/s); pp ≥ 50% without BLAS, ≥ 80% with Accelerate |
| M3 (engine) | Aggregate throughput with 8 concurrent requests ≥ 3× a single stream; paged attention overhead vs. contiguous < 3% |
| M4 (Metal) | tg ≥ 80% (SmolLM2 ≥ 326 t/s, OLMoE ≥ 214 t/s); pp ≥ 60% (OLMoE ≥ 1390 t/s); weight memory ≈ file size (zero-copy, no doubling) |
| M5 (MoE) | Qwen3-30B-A3B Q4_K_M runs, tg ≥ 70% of llama.cpp |
| M6 (cache) | TTFT of a second request sharing a 2k-token system prompt drops ≥ 80%; SSD read-back TTFT is lower than recompute (prefixes ≥ 4k tokens) |

**Optimization candidates** (ordered by gain / cost; decide with profiles after M4; Metal concurrent dispatch + barriers landed in M4 and is worth +16% tg): op fusion (rmsnorm+mul, merged q/k rope, fused residual) → asynchronous scheduling (CPU prepares the next step) → GPU sampling → a dedicated quantized-KV attention path → speculative decoding.

**`bench` output** follows llama-bench's pp / tg methodology and additionally reports bandwidth utilization, per-step CPU encode time, KV usage and prefix hit rate.

---

## 9. Milestones

| Milestone | Theme | Depends on | Estimate (one person, AI-assisted; scheduling aid only) | Done |
|---|---|---|---|---|
| M0 | Scaffolding | - | 0.5 wk | [x] |
| M1 | GGUF + scalar CPU dense inference | M0 | 2–3 wk | [x] |
| M2 | CPU performance (SIMD / threads / K-quants) | M1 | 2 wk | [x] |
| M3 | Engine core + KV options | M1 | 2–3 wk | [x] |
| M4 | Metal backend | M1 (parallel with M3) | 3–4 wk | [x] |
| M5 | MoE | M3, M4 | 2 wk | [x] |
| M6 | Prefix cache + tiering + serving | M3, M5 | 2–3 wk | [x] |
| M7 | Extension pool (as needed) | - | - | [ ] (speculative decoding done) |

### M0 Scaffolding

- `build.zig`: options `-Dmetal`, `-Dsimd`, `-Dcuda` (stub, default off); steps `run` / `test` / `bench` / `fmt-check`. `build.zig.zon` sets `.minimum_zig_version = "0.16.0"`.
- CI: macOS arm64 + Linux x86_64 run `zig build test` and `zig fmt --check`, plus a cross-compile check with `-Dtarget=x86_64-linux`.
- Add a `LICENSE` file with the standard MIT text. The copyright line is still to be confirmed (default: `Copyright (c) 2026 uselessinfer contributors`).
- Extend the existing `AGENTS.md` (currently one line: all documents are in English) with build / test commands, the four seams, coding conventions, `USELESSINFER_MODELS`, and "read initiative.md before changing anything"; `CLAUDE.md` can simply point to it.
- **Acceptance:** `zig build test` is green; `zig build run -- --help` prints usage.

```zig
// build.zig (excerpt)
const metal = b.option(bool, "metal", "Enable the Metal backend (macOS only)") orelse (target.result.os.tag == .macos);
const simd = b.option(bool, "simd", "Enable SIMD in the CPU backend") orelse true;
const opts = b.addOptions();
opts.addOption(bool, "metal", metal);
opts.addOption(bool, "simd", simd);
mod.addOptions("build_options", opts);
if (metal) {
    mod.addCSourceFile(.{ .file = b.path("src/backend/metal/shim.m"), .flags = &.{"-fobjc-arc"} });
    mod.linkFramework("Metal", .{});
    mod.linkFramework("Foundation", .{});
}
```

### M1 GGUF + Scalar CPU Dense Inference

- **Scope:** `gguf` (reader + `inspect`); `quant`: dequantization for F32 / F16 / BF16 / Q8_0 / Q4_0 / Q6_K; `tokenizer`: byte-level BPE + olmo / smollm / qwen2 pre-tokenizers + ChatML; the `Backend` interface + CPU scalar implementations of every dense op; `Decoder` + the llama architecture; contiguous KV (f16); greedy / temperature sampling; the `run` command.
- **Acceptance:**

```bash
zig build -Doptimize=ReleaseFast
uselessinfer inspect $USELESSINFER_MODELS/SmolLM2-135M-Instruct-Q8_0.gguf   # matches llama-gguf
uselessinfer run -m SmolLM2-135M-Instruct-Q8_0.gguf -p "The capital of France is" -n 32 --temp 0
```

  - Numerical criteria are in §7; a 1000-case `llama-tokenize` diff passes with zero mismatches; GGUF fuzzing finds no panic.

**As built (M1).** Everything in the scope above landed and the acceptance commands pass.

- **Oracle.** llama.cpp quantizes activations and M1 does not, so logits and greedy tokens are compared with llama.cpp running an F32 twin of the model (§6.3, `tools/compare_generate.py`). SmolLM2 in Q8_0, Q4_0, Q6_K, F16, BF16 and F32 agrees with it: the largest last-token logit difference is 0.0042 (BF16), and the 32 greedy tokens and the text that `run -p` prints are identical in every format. Q6_K needs row lengths that are multiples of 256, so the requantized 576-wide SmolLM2 has only its 30 `ffn_down` tensors in Q6_K; the rest of that path is covered by the synthetic fixtures.
- **Tests.** `zig build test` runs 108 tests (102 without `USELESSINFER_MODELS`, which skips the model-gated ones; 105 with only the local GGUF models, because three tokenizer tests also want llama.cpp's vocabulary-only files). The conformance suite and the end-to-end tests live under `tests/` (`ref_ops.zig` and `ref_model.zig` are naive f64 oracles; `model_e2e.zig` compares the decoder with the oracle for every dtype and for MHA / MQA / partial rotary / a large rope base / linear rope scaling). The tiny GGUF generator is `src/model/fixture.zig`. Deliberately broken kernels and decoders were all caught (12 of 12 kernel mutants, 15 of 15 model-layer mutants).
- **Tokenizer.** `llama-tokenize` diffs (`tools/compare_llama.py tokenize`, about 2200 to 3000 generated cases per vocabulary, with and without special-token parsing) have zero mismatches on SmolLM2 and OLMoE and on llama.cpp's public vocabulary-only files for llama-bpe, qwen2, starcoder, gpt-2 and refact (see §6.11).
- **Robustness.** Loaders explain a rejected file through `core/diag.zig` instead of logging (the test runner fails any test that logs an error); `hparams` bounds every dimension; `Model.load` survives 3000 randomly corrupted headers and every truncated prefix of a valid file without a crash or a leak. A GGUF without tensors may omit the alignment padding, as llama.cpp's vocabulary-only files do.
- **Deviations from the draft.** Split GGUF files moved to M5. The generator and the comparison tools are Python (`gen_unicode.py`, `compare_llama.py`, `compare_generate.py`) instead of the planned Zig and shell scripts. ChatML is the only chat format and SentencePiece tokenizers (Llama 2, Mistral) are not supported yet (§6.11). `run` also takes `--prompt-ids` and `--logits-stats`, which the oracle scripts use, and there is a `tokenize` command.
- **Baseline for M2** (M2 Max, ReleaseFast, SmolLM2 Q8_0): about 15 tokens/s generation and 17 tokens/s on a 5-token prompt, against llama.cpp's 280 (tg128) and 1750 (pp512) on the CPU. A `sample` profile puts 98.5% of the decode time in `quant.q8_0.dotF32`, so M2 is mostly the integer dot kernel plus threading.

### M2 CPU Performance

- **Scope:** SIMD kernels (`-Dsimd`), thread pool, `sdot` inline asm, `vec_dot` for Q4_K / Q5_K / Q6_K / Q8_K, GEMM blocking, optional Accelerate, the `bench` command and regression thresholds.
- **Acceptance:** the M2 targets in §8; `--simd=off` and `on` agree within tolerance.

**As built (M2).**

- **Speed (SmolLM2-135M-Instruct Q8_0, M2 Max, 8 threads, ReleaseFast, `bench -p 512 -n 128 -r 3`):** pp512 1758.36 ± 21.44 t/s, tg128 339.78 ± 6.14 t/s. The M1 baseline was about 15 tg / 17 pp, and the §8 llama.cpp CPU baseline is 1750 / 280, so both targets (tg ≥ 80% = 224, pp ≥ 50% without BLAS = 875 and even the 80% = 1400 mark) are exceeded without Accelerate; no `-Daccelerate` path was added.
- **Kernels.** The thread pool is `src/backend/cpu/pool.zig` (dynamic chunks, spin then futex `io.futexWaitUncancelable`, `hold` during a step). `src/core/simd.zig` has the aarch64 `sdot` inline asm (portable widening fallback), `dot16` / `dot32`, and the vector `exp` (relative error < 3e-7). Integer kernels exist for Q8_0 and Q4_0 against Q8_0 activations, and for Q4_K, Q5_K and Q6_K against Q8_K; each has a scalar/SIMD twin, a four-row `vecDot4`, and bit-identical results across SIMD on/off, thread counts and one-row/four-row paths. `Q8_K` follows llama.cpp's scaling (the signed maximum maps to -128, f32 scale, 16 `bsums`). Matmul fuses adjacent shared-input ops (q/k/v, gate/up) into one quantization and one parallel region, uses `vecDot4` row tiles across tokens, and quantizes activations into backend-owned scratch (no steady-state allocation). Rope caches its inverse-frequency table in the backend; attention, norms, SwiGLU and elementwise ops have SIMD forms and attention parallelizes over (token, head).
- **Formats validated against llama.cpp.** `Q4_K`, `Q5_K`, `Q6_K` `dequantRow` is bit-identical to llama.cpp's F32 dequantization on llama-quantize output (Q4_K_M, Q5_K_M, Q6_K, Q4_K_S fixtures of a 256-wide tiny llama model). SmolLM2's width 576 is not a multiple of 256, so llama-quantize's Q4_K_M file for it falls back to Q5_0 (166 tensors) and Q8_0 (15 tensors); the Q4_K/Q5_K/Q8_K paths are covered by the fixture conformance tests and the dequant comparison, while Q5_0/Q5_1 are outside M2's scope.
- **Oracle.** `compare_generate.py --direct` on SmolLM2 Q8_0, Q4_0 and Q6_K: Q4_0 and Q6_K reproduce llama.cpp's 32 greedy tokens and text, with logits differing by up to 0.34/0.61 because the surrounding float ops accumulate in a different order; Q8_0 matches the first 11 greedy tokens and diverges at token 12 (llama 1796, ours 3575) with a candidate-logit gap of 0.00977 < 1e-2, which is the §7 acceptance rule for a near tie. The direct-mode script applies that rule; the twin mode remains at 1e-2 logits. The M1 F32-twin golden test moved to llama.cpp's direct Q8_0 values and checks the same divergence gap.
- **Tests.** `zig build test` covers the pool invariants, `sdot` / `expV`, every format's quantize/dequantize/dot oracle, `vecDot4` and SIMD/scalar equality, thread-count and SIMD equivalence at the op and model level, Q4_K/Q5_K/Q6_K fixtures, shared-input fusion, and the golden SmolLM2 test. `zig build test`, `zig build fmt-check` and `-Dtarget=x86_64-linux` pass; model-gated tests pass with `USELESSINFER_MODELS`.
- **Deviations from the draft.** Accelerate (`cblas_sgemm`) and `smmla` were not needed. The activation quantizer is expressed as `quantizeAct` on the format rather than only `quantizeRow`; Q4_K/Q5_K fixtures are generated as valid random blocks (like Q4_0/Q6_K in M1) because we only decode/run those formats and llama-quantize is the encoder for tests. `run` gained `--threads`, `--simd` and the debug `--logits-at` option; the CLI has `bench`.

### M3 Engine Core + KV Options

- **Scope:** Request / Scheduler (token budget, chunked prefill, preemption); `KVSpec` / BlockPool / Manager (paged + contiguous + sliding); KV dtypes (f16 / q8_0 / q4_0); paged attention on CPU; the full Sampler; `run --parallel N`.
- **Acceptance:** greedy outputs of concurrent requests equal those of running each alone; outputs are unchanged after a preemption and recovery; BlockPool property tests pass; end-to-end tests cover the KV option matrix; the M3 targets in §8.

**As built (M3).** Everything in the scope above landed and the acceptance commands pass. The plan, the design and the full list of deviations are in [`m3-engine.md`](m3-engine.md) (section 7).

- **Structure.** `kv/spec.zig` turns the layers' `KVSpec`s and a `KVConfig` into a plan (layers with an equal spec share one pool and one block table, up to four groups, so hybrid sliding/full models work; paged or contiguous; K and V types f32, f16, bf16, q8_0 or q4_0 separately; a budget as a fraction, bytes or a block count), `block_pool.zig` and `manager.zig` do the accounting, `engine/executor.zig` runs one batch of any mix of sequences, `Runner` is now a one-sequence contiguous manager over it, and `request.zig`, `scheduler.zig` and `engine.zig` add requests, vLLM-style scheduling (no prefill/decode phases, chunked prefill, preemption by recompute) and the engine's `step`. The sampler has min-p, the three penalties and logprobs. The `Backend` interface did not change.
- **Batching is invisible.** A request gives the same tokens and the same logits, bit for bit, alone or among others, with any chunking, layout, cache type, window or thread count, and after being preempted and recomputed. The tests compare bits without a tolerance (`tests/engine_e2e.zig`: 200 configurations, preemption on four pools, a hybrid model against the f64 oracle, random workloads, SmolLM2 with 4 concurrent requests); deliberately broken `trim`, preemption and q4_0 rounding were caught.
- **Speed (SmolLM2 Q8_0, M2 Max, 8 threads, ReleaseFast).** Single stream: runner pp512 1809 / tg128 330 t/s, engine 1835 / 319, the same as M2 in alternating runs of both builds. 8 concurrent requests: 991 t/s aggregate, 3.1x one request (3.06 to 3.13 over four alternating rounds): the 3x target is met with a small margin; the matmul amortizes the batch, `act_mul` and the per-request sampling do not, and thread hand-off (about 10 us per parallel region) is what makes finer chunks no help. Paged against contiguous: no measurable overhead (1 to 2% noise). A q8_0 or q4_0 cache costs 23 to 24% of the 8-request throughput (the attention over it is the scalar reference).
- **Deviations from the draft.** No reserved null block (a released table entry is written as 0; entries outside the attended range may hold anything); no copy-on-write (only full blocks are shared, by the prefix cache); the hash index and prefix matching moved to M6; `Budget.fraction` is a fraction of the memory for the KV cache alone, and byte and fraction budgets never allocate more than the sequences can use; stop strings wait for M6 (they need text; done there), stop tokens are reported with `finish = .stop`; `Arch.swa_pattern` says which layers slide and `KVConfig.window` is a lossy override; `run` and `bench` gained `--parallel` and the `--kv-*` options.

### M4 Metal Backend

- **Scope:** `shim.m` + `metal.zig`; segmented zero-copy `wrapHost`; the kernel list in §6.6; Fallback to CPU; all-green conformance; `--backend metal`.
- **Acceptance:** zero-copy works on a real GGUF file mapping (first acceptance item of §6.6); the M4 targets in §8; results match the CPU within tolerance.
- **Parallel with M3:** the two share only the `Backend` interface and can proceed independently.

**As built (M4).** Everything in the scope above landed and the acceptance commands pass. The plan, the design, the profile and the full list of deviations are in [`m4-metal.md`](m4-metal.md) (section 7).

- **Structure.** `src/backend/metal/` (shim, `metal.zig`, params with generated MSL declarations, lazily specialized pipelines, per-op host code under `ops/`, kernels under `kernels/`), `src/backend/fallback.zig` (runs of ops the primary supports go to it, the rest to the CPU) and `choose.zig` (`--backend auto|cpu|metal`; the default stays `cpu`). Weights are wrapped zero-copy from the file mapping (peak resident memory 25 MB for a 136 MB file on Metal, 157 MB on the CPU backend). Activations stay f32 and weights are decoded as they are read, so Metal agrees with the CPU within tolerance, not bit for bit, and is not bit-invariant to batch composition; the CPU keeps the bit-exact contract of M3 and the model and engine tests run on both with a per-target tolerance (`tests/target.zig`).
- **Speed (SmolLM2 Q8_0, M2 Max, ReleaseFast, `bench -p 512 -n 128 -r 5 --backend metal`).** pp512 15.4k to 15.9k t/s (target 13.1k; llama.cpp measured now: 21.9k), tg128 346 to 363 t/s (target 326; llama.cpp now: 381), 8 concurrent requests 1784 t/s aggregate in generation. Both targets are met: pp512 by 18 to 21%, tg128 by 6 to 11% (and the tg target is also met against today's llama.cpp: 80% of 381 is 305).
- **What mattered.** A matrix-unit prefill attention (`attention_mm`: 20 ms to 3 ms of a prefill step), threadgroup memory kept near 12 KB, a concurrent encoder with tracked barriers (tg +16%), chunks of 4 tokens in the vector matmul. A simdgroup barrier does not order lane accesses against `simdgroup_load` / `simdgroup_store` on this hardware: it needed threadgroup barriers (m4-metal.md 7.3).
- **Oracle.** Against llama.cpp's F32 twin and against its Metal run the greedy tokens are identical (32 of 32, also with prompts of 117 and 150 tokens that run `attention_mm`); the last-token logits differ by at most 0.003 from the twin and at most 0.016 from its Metal run. `--direct` against llama.cpp's *CPU* path fails the near-tie rule at token 11, because that path rounds activations to Q8 and Metal does not; the acceptance for Metal is the twin and `--ref-gpu`.
- **Deviations from the draft.** Concurrent dispatch was built in M4; `mul_mm` has f32 tiles; attention is two kernels split at 32 new tokens per sequence; `bench` does an untimed warm-up and prints the GPU's accounting; `submit` waits for the previous command buffer.
- **Size budget (§3, item 8).** Measured at the end of M4 on `src/` with the `test "..."` blocks removed: 11.4k lines of core Zig, 9.0k without comments and blank lines. The Metal host code is 1.8k of the 11.4k (1.4k without comments) plus a 193-line Objective-C shim and 893 lines of `.metal`, which the budget excludes. Counting comments the soft limit of about 10k is passed by 14%; M5 and M6 start from there, so a milestone that adds more than it removes should say what it will trim. No file is over 500 lines except `tests/conformance.zig` (501).

### M5 MoE

- **Scope:** `moe_route` / `matmul_id` / `moe_combine` (CPU + Metal); olmoe, qwen3moe and mixtral architectures; shared experts and leading dense layers; Q4_K / Q6_K usable on Metal; MoE fixtures.
- **Acceptance:** OLMoE q4_0 / q8_0 match llama.cpp; Qwen3-30B-A3B Q4_K_M runs and meets the M5 target in §8.

**As built (M5).** The MoE ops, models and tests landed on both backends and the acceptance commands pass on OLMoE-1B-7B q4_0 and q8_0; the Qwen3-30B-A3B run is open (the 18.6 GB file is not on this machine) and split GGUF files (§6.2) were not implemented. The plan, the design, the oracle runs and the full list of deviations are in [`m5-moe.md`](m5-moe.md) (section 7).

- **Structure.** Three ops (`moe_route`, `matmul_id` with an optional grouping `map`, `moe_combine`) in the `Backend` seam; CPU kernels in `src/backend/cpu/moe.zig` (counting sort by expert, the activation rows quantized once per call, four-row dots); Metal kernels in `kernels/moe.metal` with a simdgroup-per-token router, a single-threadgroup atomic `moe_map` and two `matmul_id` paths chosen by pairs per expert (`mul_mm_id` tiles above `moe_mm_min_pairs` 11, `mul_mv_id` below; measured crossover about 90 tokens on OLMoE); `olmoe` and `qwen3moe` declarations plus `llama` with experts (Mixtral), qk-norm (`full_width` / `per_head`), shared experts and leading dense layers in the model layer; MoE fixtures and the f64 oracle. `simd.expf` is now the `exp` of every CPU kernel that takes `exp` of data (the router, attention softmax, SiLU / GELU): `@exp` on f32 resolved to compiler_rt's `expf` in an executable and to libSystem's in a test binary, and one ulp in a router weight moved a logit by 0.03 on OLMoE.
- **Speed (OLMoE-1B-7B q4_0, M2 Max, ReleaseFast, llama.cpp in the same minutes under load average 6 to 9).** CPU 8 threads: pp512 189 / tg128 72.6 t/s (loaded run 175 / 71.1; llama.cpp 233 to 258 / 62.7 to 73.4; targets 155 / 71 met). Metal: pp512 1501 / tg128 221.6 t/s clean (loaded run 1489 / 213.7; llama.cpp 2130 to 2942 / 206.7 to 215; targets 1390 / 214 met, tg at the line under load). A decode step is 340 dispatches and 259 barriers. SmolLM2 Q8_0 on the same binary: CPU 1723 / 314 t/s, Metal 16.0k / 367 t/s, no regression from M4.
- **What mattered.** `map` was split into `map` and `map_up` for the gate and up products so the barrier tracker can overlap them (275 to 259 barriers, +5% tg); `moe_map` as one threadgroup with atomics; the Q4_0 mat-vec (`mv_q4_0`, masked nibbles against pre-divided activations) for the experts' decode; a bit-identical Q6_K vector dot on the CPU for the lm head. Mutation testing of the Metal kernels and hazards (about fifty mutants) found two missing conformance cases (expert ties 32 apart within a lane; an expert with more pair tiles than the grid has), which were added.
- **Oracle.** `compare_generate.py` on the default prompt passes for q4_0 and q8_0 on both backends: CPU `--direct` identical tokens and text (largest logit diff 0.018 / 0.074), Metal `--direct --ref-gpu` identical with 1e-4 / 5e-4. Metal matches llama.cpp's Metal run to 0.0052 on 55- and 120-token prompts too (the q8_0 120-token run diverges once at a gap of 0.0108, just over the near-tie rule). The CPU on the longer prompts falls outside the 1e-2 near-tie rule (q4_0 at 55 tokens, both at 120); on the same prompt llama.cpp's own CPU and Metal runs differ by 6.6% in logit sum and our CPU with SIMD on and off by 0.2 in the logits, so the integer activation rounding itself is larger than the rule there. The model-gated OLMoE test records llama.cpp's first and last logits and 32 greedy tokens and passes on both targets.
- **Deviations from the draft.** Split GGUF files (§6.2) stayed open; Qwen3-30B-A3B was not run (file absent); Mixtral needs `--prompt-ids` (SentencePiece); only the MoE architectures were added (no dense qwen2 / qwen3 declarations); `Options` moved to `src/backend/metal/options.zig` so the stub compiles with `-Dmetal=false`; the CPU validates `map` without using it; `moe_map` caps at 512 experts (above, the vector kernel runs); the Metal K-quant kernels are still slow (about 96 GB/s Q4_K, 164 GB/s Q6_K).
- **Size budget (§3, item 8).** Measured at the end of M5 on `src/` with the `test "..."` blocks removed: 12.6k lines of core Zig, 10.0k without comments and blank lines (M4: 11.4k and 9.0k). Counting comments the soft limit is passed by 26% and without comments it is at the limit; the 254 new `.metal` lines are excluded. No file is over 500 lines.

### M6 Prefix Cache + Tiering + Serving

- **Scope:** hash-chain prefix cache; RAM / SSD tiering; HTTP server (OpenAI-compatible, SSE); chat-template polish; `/metrics`.
- **Acceptance:** the M6 targets in §8; the SSD cache still hits after a restart; both `curl` and the OpenAI SDK work.

**As built (M6).** The scope landed on both backends and the three §8 targets are met on this machine with margin; the real OpenAI SDK
was not run (the package is not installed here: `tools/openai_sdk_check.py` runs it against a server wherever it is), and Mistral's chat
formats stayed out (they need SentencePiece). Everything is in `docs/plans/m6-cache-server.md` section 7; in short:

- **Structure.** `kv/cache.zig` (`PrefixCache` over the manager and the pools), `kv/tier.zig` + `kv/lru.zig` (RAM tier and files), `engine/fingerprint.zig`, `tokenizer/stop.zig`, the chat formats in `tokenizer/chat.zig`, `server/` (`api`, `service`, `http`, `server`), `cli/serve.zig`, the `--prefix-cache` / `--kv-ram-tier` / `--kv-ssd-dir` / `--kv-ssd-max-size` options of `run`, `bench` and `serve`, `fixture.Options.tokenizer`, `tools/bench_server.py`.
- **Targets (SmolLM2-135M Q8_0 and OLMoE-1B-7B q4_0, M2 Max, ReleaseFast).** TTFT of a second request that shares a ~2k-token system prompt: SmolLM2 CPU 2098 to 42.6 ms (-98.0%), SmolLM2 Metal 181.9 to 16.9 ms (-90.7%), OLMoE Metal 1491 to 41.0 ms (-97.2%); target -80%. A 4.5k-token prefix after a real restart of the server, read back from the files instead of recomputed: SmolLM2 CPU 8116 to 127.6 ms, Metal 483.0 to 78.2 ms, OLMoE Metal 3406 to 354.4 ms (the files were in the page cache; cold-disk reads were not measured).
- **Correctness.** A request that finds a cached prefix gives, on the CPU, the same tokens and logits bit for bit as alone on the single-stream runner (cache types, block sizes 1 to 16, chunking, preemption, salts, hybrid models, RAM tier, files after a restart); on Metal within the batching tolerance. A model-based random test (every live block holds the contents of its own prefix) covers full and window groups, preemption and a tier. Chat prompts equal llama.cpp's in token ids; the greedy answers of the server equal llama-server's on 5 of 8 requests (SmolLM2 3 of 5, OLMoE 2 of 3), the rest diverging at near-ties that the plain `run --chat` reproduces.
- **Mutation checks.** 34 mutants of the cache, tiers, scheduler hooks, chat formats, stop matcher and fingerprint: 33 caught, one equivalent; the first run found four missing tests, now written (`docs/plans/m6-cache-server.md` 7.2).
- **What mattered.** Making the index chains of block ids instead of a hash map (a map with removals gets slower and slower: tombstones); checking parent and tokens, not the hash alone; the window-aware match (with the small pools a window group gets, a second turn would never hit otherwise); keeping the engine thread out of the connection threads' way (`step` runs without the mutex) and writing blocks to files when idle; a directory per model, found by a restart test in which a second model overwrote the first one's files.
- **Deviations from the draft.** No Mistral template; writes to files are synchronous on the engine thread (evictions and idle rounds), not asynchronous; the size limit is per model; the fingerprint samples 12 KiB of each weight tensor; `n` above 1, tools and JSON response formats are refused; `serve` has no authentication, TLS or connection timeouts.
- **Size budget (§3, item 8).** `src/` without `test "..."` blocks and without the `*_tests.zig` files: 15.8k lines of core Zig, 12.7k without comments and blank lines (M5: 12.6k and 10.0k). The soft limit of about 10k is passed by 58% counting comments and 27% without; M6 added 2.8k (the server 1.8k, the cache and tiers 1.1k, less what moved into tests). Three files are over 500 lines: `server/api.zig` (518) and the test files `kv/cache_tests.zig` (566) and `tests/server_e2e.zig` (502).

### M7 Extension Pool (as needed, unscheduled)

CUDA implementation · MLA (deepseek2) · state caches (Mamba / Qwen3-Next-style hybrids) · ~~speculative decoding~~ (done: prompt lookup, below) · grammar constraints · safetensors / MLX loader · multi-model LRU · TP · Affine KV · GPU sampling · Vulkan.

**As built (M7: speculative decoding by prompt lookup).** The first item taken from the pool landed on both backends, for greedy and for
sampled requests, and a request gives the same tokens with it and without it (on the CPU the same logits bit for bit;
plan and details: `docs/plans/m7-speculative.md`). It is off unless `--spec-draft N` is given.

- **Structure.** `engine/spec.zig` (the lookup of the longest earlier copy of the text's tail, a per-request controller that backs off after drafts that fail, `Source` for any other guesser); the executor takes `SeqStep.draft` and `rows` (the logits of the last `rows` tokens) in place of `want_logits`; the scheduler gives drafts to requests that reach the end of their tokens, out of the budget and the free blocks that the real work left, never at the cost of a preemption; the engine verifies a draft by sampling its rows in turn with the request's own sampler, and credits `n_computed` with the confirmed tokens before it registers blocks in the prefix cache. `--spec-draft`, `--spec-ngram-max`, `--spec-ngram-min` on `run` and `serve`; `/metrics` has `spec_*` counters; `tools/bench_spec.py`.
- **Why it is exact, for sampled requests too.** Every token is sampled from the row it would have without drafts, with the request's own sampler, history and random stream; a draft only decides which rows are computed ahead of time. No rejection sampling is involved, and none is needed: it would keep the distribution of the output but not the stream.
- **Speed (M2 Max, ReleaseFast; machine never idle, load average 4 to 8).** SmolLM2-135M Q8_0 asked to repeat a 100-word passage: 2.23x / 2.54x on the CPU (draft 4 / 8), 3.14x / 3.86x on Metal, 97% of the drafted tokens confirmed; temperature 0.8: 1.96x / 2.08x and 2.54x / 2.76x. A Python class 1.14x (CPU) and 1.19x (Metal), an explanation 1.09x, a JSON list or a count 1.00x (the backoff keeps drafts that fail from costing more than 3%; without it count ran at 0.76x / 0.60x). OLMoE-1B-7B q4_0 (a model with experts: the extra tokens of a step wake more experts, so only copied text pays): 1.43x / 1.41x on Metal and 1.16x / 1.10x on the CPU for the passage, 0.97x to 1.03x for the rest; the engine asks for longer n-grams (4 to 6, where a dense model uses 2 to 3), which turned a loss of 3 to 7% into one of 0 to 3%. `llama-lookup` on the same copy task: about 300 ms against our 267 ms.
- **Tests.** The lookup against a plain search; the scheduler's draft pass on a fake model; scripted drafts that are right, spoiled or wrong, against the single-stream runner, over cache types and layouts, windows, chunking, threads, preemption, the prefix cache, hybrid and MoE models, stop ids and limits inside a confirmed run, penalties and logprobs, sampled requests and aborts, with nothing computed twice; the server; SmolLM2 with the real lookup. 29 mutants of the logic: 27 caught, 2 equivalent.
- **Deviations from the plan and open items.** Sampled requests are drafted too (the plan said greedy only); the n-gram lengths depend on the model; drafts cost up to 3% where they do not help, which a cost model of the step (the CPU and a model with experts pay for extra tokens, Metal on a small dense model hardly does) could remove; the output matrix is computed in full for every drafted position (a greedy request without penalties needs only the argmax); on Metal a near tie can go the other way because the step has another shape (OLMoE, once, gap 0.005); no draft model and no tree of candidates.
- **Size budget (§3, item 8).** 16.2k lines of core Zig, 12.9k without comments and blank lines (M6: 15.8k and 12.7k); `spec.zig` is 145.

**Stage gates.** Review whether the interfaces feel right after M1. After M2 / M4, compare against the §8 baseline; if we are below 50%, profile first and then decide whether to continue.

**Cut order** (when the schedule is tight): SSD tiering → mini-Jinja → Accelerate → MXFP4 → `/metrics` → quant types beyond the base set.

---

## 10. Risks

| Risk | Impact | Mitigation / what is already verified |
|---|---|---|
| The Zig 0.16 standard library moves fast | Large edits on upgrade | Pin 0.16.0; confine heavy std use (http, threads, files) to a few thin modules |
| CPU int8 kernels miss the performance target | M2 fails | Confirmed that LLVM does not form `sdot`; use inline asm (verified correct); inspect the disassembly of every hot kernel |
| Metal kernels cannot catch up with llama.cpp | M4 fails | Follow its tiering (GEMV / GEMM / `_id`); `Fallback` lets us replace kernels one by one; measure per-step encode overhead first |
| Zero-copy does not hold for file mappings | Weight memory doubles | First acceptance item of M4; fallback: chunked copy into `MTLBuffer`s and release the mmap |
| A model exceeds `maxBufferLength` or the working set | Cannot load | Segmented `wrapHost` (tensors never straddle segments); document that a model must fit within `recommendedMaxWorkingSetSize` |
| Tokenizer correctness (Unicode categories, pre-tokenization) | Output differs from the reference | Diff against `llama-tokenize`; tables generated by `tools/gen_unicode.py` |
| Chat templates (Jinja) are a lot of work | Blocks chat models | Hard-code common templates first; mini-Jinja later, can be cut |
| Per-architecture numerical details (rope variants, norm placement, softcap, renormalization switches) | Diffing fails | A checklist per arch; per-layer diff with `llama-eval-callback` |
| MoE expert imbalance / inefficient grouped GEMM at small batch | M5 performance | Per-pair GEMV for small batches; exercise the MoE path with OLMoE from M2 / M4 on |
| Metal cannot run in CI | Regressions slip through | CPU conformance in CI; Metal tests run locally; `-Dmetal` can be turned off |
| GGUF is untrusted input | Security | Defensive parsing + fuzzing (§6.2) |
| Scope creep | Delays | Non-goals list + stage gates + cut order; "reserved is not implemented" |

---

## 11. Extension Guide (touch-point budget)

| To add | Touch points | Done when |
|---|---|---|
| A model architecture | `model/arch/<name>.zig` (≤ 100 lines) + 1 registry line | Matches llama.cpp in diffing |
| A quantization type | `quant/<type>.zig` (block struct + dequant + dot) + 1 table row + (Metal) 1 kernel instantiation line | Dequantization matches the reference; conformance is green |
| An op | A new `Op` variant + CPU implementation | Other backends fall back automatically while `supports()` is false |
| A backend | `backend/<name>/` implementing the VTable + 1 registry line + a build option | The conformance suite is all green |
| A KV spec | A new `KVSpec` variant + attention parameters | The scheduler is unchanged |
| A sampling strategy | One more stage in `engine/sampler.zig` | Unit tests |

---

## 12. Decisions to Confirm (defaults in parentheses)

0. **Documentation language** (English, already decided by `AGENTS.md`).
1. **Project and binary name** (`uselessinfer`).
2. **Platforms** (macOS arm64 first-class; Linux x86_64 / arm64 with the CPU backend only, which must build and pass tests; no Windows).
3. **Zig version** (pinned to 0.16.0).
4. **License** (MIT, decided; the `LICENSE` file is added in M0, and §2 states the rule for reference code).
5. **First architectures and quant set** (architectures: llama / qwen2 / qwen3 / olmoe / qwen3moe / mixtral; quantizations: F32 / F16 / BF16 / Q8_0 / Q4_0 / Q4_K / Q5_K / Q6_K).
6. **Shader distribution** (runtime-compiled MSL by default; offline metallib optional).
7. **Chat-template priority** (hard-coded common templates first, mini-Jinja later).
8. **Prefix-cache design** (hash chain; radix tree as an unscheduled alternative).

---

## Appendix A: Verified Facts (spikes)

All spikes were done under `/tmp` and nothing was written into this repo; the conclusions are below and the spikes can be redone when needed.

| # | Assumption | What we did | Result |
|---|---|---|---|
| 1 | Zig 0.16 compiles ObjC and links Metal | `addCSourceFile(.m, "-fobjc-arc")` + `linkFramework("Metal")` + `link_libc` | Pass |
| 2 | MSL source can be compiled at run time | `newLibraryWithSource` | Pass (no offline metallib needed) |
| 3 | Page-aligned mmap memory wraps zero-copy as an `MTLBuffer` | `std.posix.mmap` anonymous pages → `newBufferWithBytesNoCopy` (16 KiB pages) | Pass, kernel result correct; file mappings not yet verified (see §6.6) |
| 4 | `@Vector` f32 FMA emits NEON `fmla` | `-femit-asm` | Pass |
| 5 | `@Vector` int8 multiply-accumulate reduction emits `sdot` | same | **Not emitted**: got `smull/saddl/addv`, with a horizontal reduction per block |
| 6 | Inline-asm `sdot` | `asm` with `"+w"` constraint, diffed against scalar | Pass, results equal (11 `sdot` instructions); the `dot16` and `Kernels` snippets in §6.5 also compile and pass a test |
| 7 | `std.simd.suggestVectorLength` | local aarch64 | f32 → 4, f16 → 8, i8 → 16 |
| 8 | Threading primitives | read the standard library | `std.Thread.Pool` removed; `Mutex / Condition / Futex` moved into `std.Io` (they need an `io` handle); `Thread.spawn / join / getCpuCount` remain |
| 9 | `main` signature | read `std/process.zig` | `pub fn main(init: std.process.Init)` with `gpa` / `arena` / `io` / `environ_map` / `minimal.args` |
| 10 | Other std | read the standard library | `std.Io.File.MemoryMap`, `std.posix.mmap`, `std.http.Server`, `std.hash` exist; `std.ArrayList` is unmanaged-style |
| 11 | Local GPU | `MTLDevice` queries | Apple8 family, 30 cores, unified memory, `maxBufferLength` 18.7 GiB, `recommendedMaxWorkingSetSize` 25.0 GiB, Metal 4 |

## Appendix B: GGUF Cheat Sheet

**File layout** (spec v3, checked against the official document): `magic "GGUF"` → `version u32 = 3` → `tensor_count u64` → `metadata_kv_count u64` → `kv[]` → `tensor_info[]` → alignment padding → tensor data. Little-endian; `general.alignment` defaults to 32; a tensor's `offset` is relative to the start of the data region.

**kv value types:** 0 U8 · 1 I8 · 2 U16 · 3 I16 · 4 U32 · 5 I32 · 6 F32 · 7 BOOL · 8 STRING (u64 length + UTF-8) · 9 ARRAY (u32 element type + u64 count) · 10 U64 · 11 I64 · 12 F64.

**tensor_info:** `name` (string) · `n_dims u32` · `dims[n_dims] u64` (`dims[0]` is innermost) · `type u32` · `offset u64`.

**ggml_type:** F32=0 · F16=1 · Q4_0=2 · Q4_1=3 · Q5_0=6 · Q5_1=7 · Q8_0=8 · Q8_1=9 · Q2_K=10 · Q3_K=11 · Q4_K=12 · Q5_K=13 · Q6_K=14 · Q8_K=15 · BF16=30 · MXFP4=39.

**Quant block layouts.** The byte sizes of Q8_0, Q4_0 and Q6_K were checked against tensor sizes in the local files; the rest come from the ggml definitions and must be diffed with `llama-gguf` during implementation.

| Type | Elements per block | Bytes per block | Layout |
|---|---|---|---|
| Q8_0 | 32 | 34 | `f16 d` + `i8[32]` |
| Q4_0 | 32 | 18 | `f16 d` + `u8[16]` (low nibbles are the first 16 elements, high nibbles the last 16; subtract 8, then multiply by d) |
| Q6_K | 256 | 210 | `u8 ql[128]` + `u8 qh[64]` + `i8 scales[16]` + `f16 d` |
| Q4_K | 256 | 144 | `f16 d` + `f16 dmin` + `u8 scales[12]` + `u8 qs[128]` |
| Q5_K | 256 | 176 | `f16 d` + `f16 dmin` + `u8 scales[12]` + `u8 qh[32]` + `u8 qs[128]` |
| Q8_K | 256 | 292 | `f32 d` + `i8 qs[256]` + `i16 bsums[16]` (activation quantization only) |
| MXFP4 | 32 | 17 | `u8` E8M0 scale + `u8[16]` (E2M1 × 32) |

**Tensor names** (llama.cpp convention):

- Global: `token_embd.weight`, `output_norm.weight`, `output.weight` (may be absent; if so, tied).
- Per layer: `blk.N.attn_norm.weight`, `attn_{q,k,v,output}.weight` (may have `.bias`), `attn_{q,k}_norm.weight` (Qwen3: head_dim; OLMoE: full-width n_embd), `ffn_norm.weight`.
- Dense FFN: `ffn_{gate,up,down}.weight`.
- MoE: `ffn_gate_inp.weight`, `ffn_{gate,up,down}_exps.weight`, `ffn_{gate,up,down}_shexp.weight`.

**Metadata keys:** `general.architecture` · `general.alignment` · `{arch}.context_length / embedding_length / block_count / feed_forward_length` · `{arch}.attention.head_count / head_count_kv / layer_norm_rms_epsilon / key_length / value_length / sliding_window` · `{arch}.rope.freq_base / dimension_count / scaling.*` · `{arch}.vocab_size` · MoE keys in §6.8 · `tokenizer.ggml.model / pre / tokens / scores / token_type / merges / bos_token_id / eos_token_id / padding_token_id / add_bos_token` · `tokenizer.chat_template`. The keys confirmed present in the local OLMoE and SmolLM2 files are a subset of these; the rest follow llama.cpp conventions, to be checked against the `gguf-py` constants during implementation.

## Appendix C: Local Environment and Fixtures

| Item | Content |
|---|---|
| Hardware | Apple M2 Max, 12 cores (8 performance + 4 efficiency), 30-core GPU, 32 GiB |
| Toolchain | Zig 0.16.0; Xcode + Metal toolchain; clang |
| llama.cpp | build 12977; `llama-cli / bench / tokenize / eval-callback / gguf / gguf-split / perplexity / server` etc. are installed |
| Missing | Python `gguf` and numpy (so the fixture generator is written in Zig) |

**Test models** (under the `models/` directory of the local swiftinfer project, referenced via `USELESSINFER_MODELS`):

| File | Arch | Quant | Notes |
|---|---|---|---|
| `SmolLM2-135M-Instruct-Q8_0.gguf` (145 MB) | llama | Q8_0 | Tied embeddings; tokenizer gpt2 / pre=smollm; the main M1 test model |
| `olmoe-1b-7b-0924-instruct-q4_0.gguf` (3.9 GB) | olmoe | Q4_0 + Q6_K | 195 tensors; 64 experts / top-8; full-width qk-norm; `output.weight` is Q6_K; tokenizer gpt2 / pre=olmo |
| `olmoe-1b-7b-0924-instruct-q8_0.gguf` (7.4 GB) | olmoe | Q8_0 | Same model, for comparing quantizations |

**Target model** (download separately): Qwen3-30B-A3B Q4_K_M (M5; about 18.6 GB ≈ 17.3 GiB, close to this machine's `maxBufferLength`; larger quantizations trigger segmented Metal mapping).

## Appendix D: References

- vLLM prefix caching design: https://docs.vllm.ai/en/latest/design/prefix_caching.html
- vLLM hybrid KV cache manager: https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager/
- vLLM architecture overview: https://docs.vllm.ai/en/latest/design/arch_overview/
- oMLX: https://github.com/jundot/omlx
- GGUF specification: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
- ggml backend API: https://github.com/ggml-org/llama.cpp/blob/master/ggml/include/ggml-backend.h
