//! Matrix multiplication, `out[t][r] = dot(w[r], x[t])`.
//!
//! Weights of the quantized types are multiplied in integers: the activation rows are first quantized to the weight
//! format's `dot_type` (Q8_0 for Q8_0 and Q4_0, Q8_K for the K-quants), and a dot product is a sum of exact integer
//! block sums that are scaled in float, block by block in a fixed order. A result therefore does not depend on how
//! the rows are spread over threads, on the instruction set, or on whether the rows are processed one at a time or
//! four at a time. The other weight types keep f32 activations.
//!
//! Several `matmul` ops with the same input (q / k / v, gate / up) are executed together by `runFused`: the
//! activations are quantized once and shared, and one parallel region covers all of the output rows.
const std = @import("std");
const quant = @import("../../quant/formats.zig");
const backend = @import("../backend.zig");
const common = @import("common.zig");

const require = common.require;
const Context = common.Context;
const Tensor = backend.Tensor;
const Mat = common.Payload("matmul");

/// A chunk is at most this many bytes of weights, so that the rows it walks for every token stay in the L1 cache.
const chunk_bytes = 64 * 1024;
/// Chunks per thread: enough that a thread that is slow (an efficiency core, a busy machine) only costs the chunks
/// it did not get to, few enough that claiming them stays cheap.
const chunks_per_thread = 4;
/// Most matmuls one fused run covers (a layer has three or two per residual block).
pub const max_fused = 4;

/// One matmul as the chunk functions see it.
const Job = struct {
    w: [*]const u8,
    w_stride: usize,
    x: Tensor,
    out: Tensor,
    n_in: usize,
    n_out: usize,
    n_tok: usize,
    rows_per_chunk: usize,
    // The integer path: quantized activation rows, `act_stride` bytes apart.
    act: [*]const u8 = undefined,
    act_stride: usize = 0,
    dot_int: quant.VecDotFn = undefined,
    dot4: ?quant.VecDot4Fn = null,
    // The float path.
    dot_f32: quant.DotF32Fn = undefined,

    fn rowRange(j: Job, chunk: usize) struct { usize, usize } {
        const r0 = chunk * j.rows_per_chunk;
        return .{ r0, @min(r0 + j.rows_per_chunk, j.n_out) };
    }

    fn intChunk(j: Job, chunk: usize) void {
        const r0, const r1 = j.rowRange(chunk);
        intRows(j, r0, r1);
    }

    fn floatChunk(j: Job, chunk: usize) void {
        const r0, const r1 = j.rowRange(chunk);
        floatRows(j, r0, r1);
    }
};

/// Multiply rows `r0 .. r1` of `j.w` with every token activation row. A four-row tile of weights is visited once
/// and reused across the tokens, which is the GEMM blocking for prefill.
fn intRows(j: Job, r0: usize, r1: usize) void {
    var r = r0;
    if (j.dot4) |dot4| {
        while (r + 4 <= r1) : (r += 4) {
            for (0..j.n_tok) |t| {
                const act = j.act + t * j.act_stride;
                var out4: [4]f32 = undefined;
                dot4(j.w + r * j.w_stride, j.w_stride, act, j.n_in, &out4);
                j.out.rowF32(t, 0, 0)[r..][0..4].* = out4;
            }
        }
    }
    while (r < r1) : (r += 1) {
        for (0..j.n_tok) |t| {
            const act = j.act + t * j.act_stride;
            j.out.rowF32(t, 0, 0)[r] = j.dot_int(j.w + r * j.w_stride, act, j.n_in);
        }
    }
}

fn floatRows(j: Job, r0: usize, r1: usize) void {
    for (0..j.n_tok) |t| {
        const xr = j.x.rowF32(t, 0, 0);
        const dst = j.out.rowF32(t, 0, 0);
        for (r0..r1) |r| dst[r] = j.dot_f32(j.w + r * j.w_stride, xr, j.n_in);
    }
}

/// Quantizes the activation rows `t0 .. t0 + per_chunk` of chunk `chunk`.
const QuantJob = struct {
    x: Tensor,
    dst: [*]u8,
    row_bytes: usize,
    n_tok: usize,
    per_chunk: usize,
    encode: quant.EncodeFn,

    fn run(j: QuantJob, chunk: usize) void {
        const t0 = chunk * j.per_chunk;
        const t1 = @min(t0 + j.per_chunk, j.n_tok);
        for (t0..t1) |t| j.encode(j.x.rowF32(t, 0, 0), j.dst + t * j.row_bytes, j.x.ne[0]);
    }
};

/// Weight rows per chunk: about `chunks_per_thread` chunks per thread, in multiples of four rows (the tile of the
/// four-row kernel), at least four rows and at most what fits in `chunk_bytes`.
pub fn rowsPerChunk(n_out: usize, row_bytes: usize, threads: usize) usize {
    const want = (common.ceilDiv(n_out, chunks_per_thread * threads) + 3) / 4 * 4;
    const cap = @max(4, chunk_bytes / @max(row_bytes, 1) / 4 * 4);
    return @min(@max(want, 4), cap);
}

/// The shared input of a matmul and the fields every variant needs; validates the op shapes.
const Shape = struct { n_in: usize, n_tok: usize };

fn validate(x: Tensor, w: Tensor, out: Tensor) common.Error!Shape {
    try require(x.dtype == .f32 and out.dtype == .f32 and w.dtype != .i32);
    try require(x.nb[0] == 4 and out.nb[0] == 4);
    try require(w.ne[2] == 1 and w.ne[3] == 1);
    try require(x.ne[0] == w.ne[0] and out.ne[0] == w.ne[1]);
    try require(x.ne[1] == out.ne[1] and x.ne[2] == 1 and x.ne[3] == 1 and out.ne[2] == 1 and out.ne[3] == 1);
    return .{ .n_in = w.ne[0], .n_tok = x.ne[1] };
}

fn quantizeAct(cx: *Context, x: Tensor, n_tok: usize, act_type: @import("../../core/dtype.zig").DType) common.Error![]align(common.Context.scratch_alignment) u8 {
    const act = try cx.scratchBytes(n_tok * act_type.rowBytes(x.ne[0]));
    quantizeInto(cx, x, n_tok, act_type, act.ptr);
    return act;
}

/// Quantize the first `n_tok` rows of `x` (f32, `x.nb[1]` apart) to `act_type`, into `dst` (rows of `act_type.rowBytes`).
pub fn quantizeInto(cx: *const Context, x: Tensor, n_tok: usize, act_type: @import("../../core/dtype.zig").DType, dst: [*]u8) void {
    const encode = quant.get(act_type).quantizeAct.?.pick(cx.simd);
    const per_chunk = common.ceilDiv(n_tok, 4 * cx.nThreads());
    const qj: QuantJob = .{ .x = x, .dst = dst, .row_bytes = act_type.rowBytes(x.ne[0]), .n_tok = n_tok, .per_chunk = per_chunk, .encode = encode };
    cx.parallelFor(common.ceilDiv(n_tok, per_chunk), qj, QuantJob.run);
}

pub fn run(cx: *Context, o: Mat) common.Error!void {
    const shape = try validate(o.x, o.w, o.out);
    if (shape.n_tok == 0 or o.w.ne[1] == 0) return;
    const fmt = quant.get(o.w.dtype);
    var job: Job = .{
        .w = o.w.data(),
        .w_stride = o.w.nb[1],
        .x = o.x,
        .out = o.out,
        .n_in = shape.n_in,
        .n_out = o.w.ne[1],
        .n_tok = shape.n_tok,
        .rows_per_chunk = undefined,
    };
    job.rows_per_chunk = rowsPerChunk(job.n_out, job.w_stride, cx.nThreads());
    const n_chunks = common.ceilDiv(job.n_out, job.rows_per_chunk);
    if (fmt.vecDot) |dots| {
        const act = try quantizeAct(cx, o.x, shape.n_tok, fmt.dot_type.?);
        job.act = act.ptr;
        job.act_stride = fmt.dot_type.?.rowBytes(shape.n_in);
        job.dot_int = dots.pick(cx.simd);
        job.dot4 = if (fmt.vecDot4) |d4| d4.pick(cx.simd) else null;
        cx.parallelFor(n_chunks, job, Job.intChunk);
    } else {
        job.dot_f32 = fmt.dotF32Fn(cx.simd);
        cx.parallelFor(n_chunks, job, Job.floatChunk);
    }
}

const Entry = struct {
    w: [*]const u8,
    w_stride: usize,
    out: Tensor,
    n_out: usize,
    rows_per_chunk: usize,
    first_chunk: usize,
};

const FusedJob = struct {
    entries: [*]const Entry,
    n_entries: usize,
    n_in: usize,
    n_tok: usize,
    x: Tensor,
    act: [*]const u8,
    act_stride: usize,
    dot_int: quant.VecDotFn,
    dot4: ?quant.VecDot4Fn,
    dot_f32: quant.DotF32Fn,
    is_int: bool,

    fn run(f: FusedJob, chunk: usize) void {
        var e: usize = 0;
        while (e + 1 < f.n_entries and chunk >= f.entries[e + 1].first_chunk) e += 1;
        const entry = f.entries[e];
        const local = chunk - entry.first_chunk;
        const r0 = local * entry.rows_per_chunk;
        const r1 = @min(r0 + entry.rows_per_chunk, entry.n_out);
        const j: Job = .{
            .w = entry.w,
            .w_stride = entry.w_stride,
            .x = f.x,
            .out = entry.out,
            .n_in = f.n_in,
            .n_out = entry.n_out,
            .n_tok = f.n_tok,
            .rows_per_chunk = entry.rows_per_chunk,
            .act = f.act,
            .act_stride = f.act_stride,
            .dot_int = f.dot_int,
            .dot4 = f.dot4,
            .dot_f32 = f.dot_f32,
        };
        if (f.is_int) {
            intRows(j, r0, r1);
        } else {
            floatRows(j, r0, r1);
        }
    }
};

/// Execute `mats` (which all read the same `x` tensor) in one parallel region, quantizing the activations once.
/// `mats.len` must be between 2 and `max_fused`.
pub fn runFused(cx: *Context, mats: []const Mat) common.Error!void {
    std.debug.assert(mats.len >= 2 and mats.len <= max_fused);
    const x = mats[0].x;
    const first_fmt = quant.get(mats[0].w.dtype);
    // Only fuse matmuls of the same activation path; a mixed run falls back to the single-op path.
    for (mats) |m| {
        const fmt = quant.get(m.w.dtype);
        if ((fmt.dot_type != null) != (first_fmt.dot_type != null)) return runAll(cx, mats);
        if (fmt.dot_type != null and fmt.dot_type.? != first_fmt.dot_type.?) return runAll(cx, mats);
    }
    const shape = try validate(mats[0].x, mats[0].w, mats[0].out);
    for (mats) |m| {
        const s = try validate(m.x, m.w, m.out);
        try require(s.n_in == shape.n_in and s.n_tok == shape.n_tok);
    }
    if (shape.n_tok == 0) return;

    const integer = first_fmt.vecDot != null;
    var entries: [max_fused]Entry = undefined;
    var total_chunks: usize = 0;
    var any_output = false;
    for (mats, 0..) |m, i| {
        const rpc = rowsPerChunk(m.w.ne[1], m.w.nb[1], cx.nThreads());
        entries[i] = .{
            .w = m.w.data(),
            .w_stride = m.w.nb[1],
            .out = m.out,
            .n_out = m.w.ne[1],
            .rows_per_chunk = rpc,
            .first_chunk = total_chunks,
        };
        const chunks = common.ceilDiv(m.w.ne[1], rpc);
        total_chunks += chunks;
        if (m.w.ne[1] != 0) any_output = true;
    }
    if (!any_output) return;

    var job: FusedJob = .{
        .entries = &entries,
        .n_entries = mats.len,
        .n_in = shape.n_in,
        .n_tok = shape.n_tok,
        .x = x,
        .act = undefined,
        .act_stride = 0,
        .dot_int = undefined,
        .dot4 = null,
        .dot_f32 = undefined,
        .is_int = integer,
    };
    if (integer) {
        const act = try quantizeAct(cx, x, shape.n_tok, first_fmt.dot_type.?);
        job.act = act.ptr;
        job.act_stride = first_fmt.dot_type.?.rowBytes(shape.n_in);
        job.dot_int = first_fmt.vecDot.?.pick(cx.simd);
        job.dot4 = if (first_fmt.vecDot4) |d4| d4.pick(cx.simd) else null;
    } else {
        job.dot_f32 = first_fmt.dotF32Fn(cx.simd);
    }
    cx.parallelFor(total_chunks, job, FusedJob.run);
}

fn runAll(cx: *Context, mats: []const Mat) common.Error!void {
    for (mats) |m| try run(cx, m);
}

/// True when two tensors are the same view of the same memory (used to find shared-input matmul runs).
pub fn sameInput(a: Tensor, b: Tensor) bool {
    return a.buf == b.buf and a.off == b.off and a.dtype == b.dtype and
        a.ne[0] == b.ne[0] and a.ne[1] == b.ne[1] and a.nb[0] == b.nb[0] and a.nb[1] == b.nb[1];
}

/// True when `out` may overwrite any byte of `x`, in which case ops that read `x` cannot be fused.
pub fn overlaps(x: Tensor, out: Tensor) bool {
    if (x.buf != out.buf) return false;
    const x0 = x.off;
    const x1 = x.off + x.nbytes();
    const o0 = out.off;
    const o1 = out.off + out.nbytes();
    return x0 < o1 and o0 < x1;
}

test "chunk sizes are tiles of four rows and respect the cache budget" {
    // 576 rows over 8 threads: 4 chunks each would be 18 rows, rounded up to 20.
    try std.testing.expectEqual(@as(usize, 20), rowsPerChunk(576, 612, 8));
    // The tiny cases collapse to one chunk.
    try std.testing.expectEqual(@as(usize, 4), rowsPerChunk(3, 612, 8));
    // A huge output (the lm-head) is capped by the 64 KiB budget: 65536 / 612 = 107 rows, rounded down to 104.
    try std.testing.expectEqual(@as(usize, 104), rowsPerChunk(49152, 612, 8));
    // A row longer than the budget still gets a legal chunk.
    try std.testing.expectEqual(@as(usize, 4), rowsPerChunk(100, 1 << 20, 2));
    for ([_]usize{ 1, 2, 4, 8, 12 }) |threads| {
        for ([_]usize{ 1, 5, 64, 576, 1536, 49152 }) |n_out| {
            const rows = rowsPerChunk(n_out, 612, threads);
            try std.testing.expect(rows >= 4 and rows % 4 == 0);
        }
    }
}
