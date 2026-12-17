//! The ops of a mixture-of-experts feed-forward block: choosing the experts of every token (`route`), multiplying every
//! (token, slot) pair with the expert it chose (`matmulId`), and adding the experts' outputs up (`combine`).
//!
//! `matmulId` groups the pairs by expert and walks each expert's weight rows once for all of its pairs, so a prefill reuses
//! the rows across the tokens that chose the expert, and a decode step is `k` independent matrix-vector products. Every
//! output element is one dot product of one weight row and one activation row, computed by the kernels of `matmul.zig`, so
//! its bits do not depend on the grouping, on the thread count or on the other tokens of the step.
const std = @import("std");
const quant = @import("../../quant/formats.zig");
const backend = @import("../backend.zig");
const common = @import("common.zig");
const matmul = @import("matmul.zig");
const simd = @import("../../core/simd.zig");

const require = common.require;
const Context = common.Context;
const Tensor = backend.Tensor;

/// The weights the selected experts get are divided by their sum, which is clamped from below at this.
const min_weight_sum: f32 = 6.103515625e-5;

fn rowI32(t: Tensor, r1: usize) [*]i32 {
    std.debug.assert(t.dtype == .i32);
    return @ptrCast(@alignCast(t.row(r1, 0, 0)));
}

fn f32Matrix(t: Tensor) bool {
    return t.dtype == .f32 and t.nb[0] == 4 and t.ne[2] == 1 and t.ne[3] == 1;
}

/// Tokens per parallel chunk of the ops that handle a token at a time.
fn tokensPerChunk(cx: *const Context, n_tok: usize) usize {
    return @max(1, common.ceilDiv(n_tok, 4 * cx.nThreads()));
}

const RouteJob = struct {
    logits: Tensor,
    ids: Tensor,
    weights: Tensor,
    n_expert: usize,
    k: usize,
    n_tok: usize,
    per_chunk: usize,
    norm: bool,
    scale: f32,

    fn run(j: RouteJob, chunk: usize) void {
        const t0 = chunk * j.per_chunk;
        for (t0..@min(t0 + j.per_chunk, j.n_tok)) |t| j.token(t);
    }

    /// Softmax over the logits of token `t`, then the `k` largest by repeated selection (a tie goes to the lower index).
    fn token(j: RouteJob, t: usize) void {
        const logits = j.logits.rowF32(t, 0, 0)[0..j.n_expert];
        const ids = rowI32(j.ids, t);
        const w = j.weights.rowF32(t, 0, 0);
        var p: [backend.max_experts]f32 = undefined;
        var max = logits[0];
        for (logits[1..]) |v| max = @max(max, v);
        var sum: f32 = 0;
        for (logits, p[0..j.n_expert]) |v, *e| {
            e.* = simd.expf(v - max);
            sum += e.*;
        }
        const inv = 1 / sum;
        for (p[0..j.n_expert]) |*e| e.* *= inv;
        for (0..j.k) |s| {
            // Probabilities are not negative: the marker -1 of a taken expert and the start value -2 lose to every one.
            var best: usize = 0;
            var best_p: f32 = -2;
            for (p[0..j.n_expert], 0..) |v, i| {
                if (v > best_p) {
                    best_p = v;
                    best = i;
                }
            }
            ids[s] = @intCast(best);
            w[s] = p[best];
            p[best] = -1;
        }
        if (j.norm) {
            var total: f32 = 0;
            for (w[0..j.k]) |v| total += v;
            total = @max(total, min_weight_sum);
            for (w[0..j.k]) |*v| v.* /= total;
        }
        if (j.scale != 1) for (w[0..j.k]) |*v| {
            v.* *= j.scale;
        };
    }
};

pub fn route(cx: *const Context, o: common.Payload("moe_route")) common.Error!void {
    const logits = o.logits;
    try require(f32Matrix(logits) and f32Matrix(o.weights) and o.ids.dtype == .i32 and o.ids.nb[0] == 4);
    try require(o.ids.ne[2] == 1 and o.ids.ne[3] == 1);
    const n_expert = logits.ne[0];
    const k = o.ids.ne[0];
    const n_tok = logits.ne[1];
    try require(n_expert >= 1 and n_expert <= backend.max_experts);
    try require(k >= 1 and k <= n_expert and k <= backend.max_experts_used);
    try require(o.ids.ne[1] == n_tok and o.weights.ne[0] == k and o.weights.ne[1] == n_tok);
    if (n_tok == 0) return;
    const per_chunk = tokensPerChunk(cx, n_tok);
    const job: RouteJob = .{
        .logits = logits,
        .ids = o.ids,
        .weights = o.weights,
        .n_expert = n_expert,
        .k = k,
        .n_tok = n_tok,
        .per_chunk = per_chunk,
        .norm = o.p.norm_topk,
        .scale = o.p.scale,
    };
    cx.parallelFor(common.ceilDiv(n_tok, per_chunk), job, RouteJob.run);
}

/// What the chunks of `matmulId` share: the weights of one op and the pairs grouped by expert.
const IdJob = struct {
    w: [*]const u8,
    w_nb1: usize,
    w_nb2: usize,
    out: Tensor,
    n_in: usize,
    n_out: usize,
    /// Rows of x per token: 1 or `k`.
    n_x: usize,
    k: usize,
    /// Pair `t * k + s`, grouped by expert: those of expert `e` are `order[start[e] .. start[e + 1]]`.
    order: [*]const u32,
    start: [*]const u32,
    /// The experts that have at least one pair.
    active: [*]const u32,
    chunks_per_expert: usize,
    rows_per_chunk: usize,
    // The integer path: quantized activation rows, row `t * n_x + xs` at `acts + that * act_stride`.
    acts: [*]const u8 = undefined,
    act_stride: usize = 0,
    dot_int: quant.VecDotFn = undefined,
    dot4: ?quant.VecDot4Fn = null,
    // The float path reads x itself.
    x: Tensor,
    dot_f32: quant.DotF32Fn = undefined,
    integer: bool,

    fn run(j: IdJob, chunk: usize) void {
        const e = j.active[chunk / j.chunks_per_expert];
        const r0 = (chunk % j.chunks_per_expert) * j.rows_per_chunk;
        const r1 = @min(r0 + j.rows_per_chunk, j.n_out);
        const pairs = j.order[j.start[e]..j.start[e + 1]];
        const we = j.w + @as(usize, e) * j.w_nb2;
        if (j.integer) j.intRows(we, pairs, r0, r1) else j.floatRows(we, pairs, r0, r1);
    }

    fn xRow(j: IdJob, t: usize, s: usize) usize {
        return t * j.n_x + (if (j.n_x == 1) 0 else s);
    }

    /// Rows `r0 .. r1` of one expert against each of its pairs; four rows at a time while there are four.
    fn intRows(j: IdJob, we: [*]const u8, pairs: []const u32, r0: usize, r1: usize) void {
        var r = r0;
        if (j.dot4) |dot4| {
            while (r + 4 <= r1) : (r += 4) {
                for (pairs) |pair| {
                    const t = pair / j.k;
                    const s = pair % j.k;
                    var out4: [4]f32 = undefined;
                    dot4(we + r * j.w_nb1, j.w_nb1, j.acts + j.xRow(t, s) * j.act_stride, j.n_in, &out4);
                    j.out.rowF32(s, t, 0)[r..][0..4].* = out4;
                }
            }
        }
        while (r < r1) : (r += 1) {
            for (pairs) |pair| {
                const t = pair / j.k;
                const s = pair % j.k;
                j.out.rowF32(s, t, 0)[r] = j.dot_int(we + r * j.w_nb1, j.acts + j.xRow(t, s) * j.act_stride, j.n_in);
            }
        }
    }

    fn floatRows(j: IdJob, we: [*]const u8, pairs: []const u32, r0: usize, r1: usize) void {
        for (pairs) |pair| {
            const t = pair / j.k;
            const s = pair % j.k;
            const x = j.x.rowF32(if (j.n_x == 1) 0 else s, t, 0);
            const dst = j.out.rowF32(s, t, 0);
            for (r0..r1) |r| dst[r] = j.dot_f32(we + r * j.w_nb1, x, j.n_in);
        }
    }
};

pub fn matmulId(cx: *Context, o: common.Payload("matmul_id")) common.Error!void {
    const w = o.w;
    const x = o.x;
    const out = o.out;
    const ids = o.ids;
    try require(x.dtype == .f32 and out.dtype == .f32 and x.nb[0] == 4 and out.nb[0] == 4 and w.dtype != .i32);
    try require(ids.dtype == .i32 and ids.nb[0] == 4 and ids.ne[2] == 1 and ids.ne[3] == 1);
    const n_in = w.ne[0];
    const n_out = w.ne[1];
    const n_expert = w.ne[2];
    const k = ids.ne[0];
    const n_tok = ids.ne[1];
    const n_x = x.ne[1];
    try require(w.ne[3] == 1 and n_expert >= 1 and k >= 1);
    try require(x.ne[0] == n_in and (n_x == 1 or n_x == k) and x.ne[2] == n_tok and x.ne[3] == 1);
    try require(out.ne[0] == n_out and out.ne[1] == k and out.ne[2] == n_tok and out.ne[3] == 1);
    try require(!matmul.overlaps(x, out) and !matmul.overlaps(ids, out));
    if (o.map) |m| {
        // The grouping scratch is for a GPU; the CPU groups the pairs in its own memory. It still checks the argument, so
        // that a call a GPU would reject does not pass here.
        try require(m.dtype == .i32 and m.nb[0] == 4 and m.ne[1] == 1 and m.ne[2] == 1 and m.ne[3] == 1);
        try require(m.ne[0] >= backend.matmulIdMapLen(n_expert, k, n_tok));
        try require(!matmul.overlaps(m, x) and !matmul.overlaps(m, out) and !matmul.overlaps(m, ids) and !matmul.overlaps(m, w));
    }
    if (n_tok == 0 or n_out == 0) return;
    const n_pairs = n_tok * k;
    try require(n_pairs <= std.math.maxInt(u32));

    const fmt = quant.get(w.dtype);
    const integer = fmt.vecDot != null;
    const act_type = fmt.dot_type;
    const n_rows = n_x * n_tok;
    // One scratch block: the quantized activation rows, then four lists of 32-bit integers.
    const act_bytes = if (act_type) |a| n_rows * a.rowBytes(n_in) else 0;
    const lists_at = std.mem.alignForward(usize, act_bytes, common.Context.scratch_alignment);
    const scratch = try cx.scratchBytes(lists_at + 4 * (3 * n_expert + 1 + n_pairs));
    const lists: []u32 = @alignCast(std.mem.bytesAsSlice(u32, scratch[lists_at..]));
    const start = lists[0 .. n_expert + 1];
    const cursor = lists[n_expert + 1 ..][0..n_expert];
    const active = lists[2 * n_expert + 1 ..][0..n_expert];
    const order = lists[3 * n_expert + 1 ..][0..n_pairs];

    // Group the pairs by expert (a counting sort, so each expert's pairs stay in order).
    @memset(start, 0);
    for (0..n_tok) |t| {
        for (rowI32(ids, t)[0..k]) |id| {
            try require(id >= 0 and id < n_expert);
            start[@intCast(id + 1)] += 1;
        }
    }
    var n_active: usize = 0;
    for (0..n_expert) |e| {
        if (start[e + 1] != 0) {
            active[n_active] = @intCast(e);
            n_active += 1;
        }
        start[e + 1] += start[e];
    }
    @memcpy(cursor, start[0..n_expert]);
    for (0..n_tok) |t| {
        for (rowI32(ids, t)[0..k], 0..) |id, s| {
            const e: usize = @intCast(id);
            order[cursor[e]] = @intCast(t * k + s);
            cursor[e] += 1;
        }
    }

    const rows_per_chunk = matmul.rowsPerChunk(n_out, w.nb[1], cx.nThreads());
    const chunks_per_expert = common.ceilDiv(n_out, rows_per_chunk);
    var job: IdJob = .{
        .w = w.data(),
        .w_nb1 = w.nb[1],
        .w_nb2 = w.nb[2],
        .out = out,
        .n_in = n_in,
        .n_out = n_out,
        .n_x = n_x,
        .k = k,
        .order = order.ptr,
        .start = start.ptr,
        .active = active.ptr,
        .chunks_per_expert = chunks_per_expert,
        .rows_per_chunk = rows_per_chunk,
        .x = x,
        .integer = integer,
    };
    if (fmt.vecDot) |dots| {
        // The rows of x, `t * n_x + xs`, are `x.nb[1]` apart when x is contiguous in its last dimension.
        try require(x.nb[2] == x.nb[1] * n_x);
        var rows = x;
        rows.ne = .{ x.ne[0], @intCast(n_rows), 1, 1 };
        matmul.quantizeInto(cx, rows, n_rows, act_type.?, scratch.ptr);
        job.acts = scratch.ptr;
        job.act_stride = act_type.?.rowBytes(n_in);
        job.dot_int = dots.pick(cx.simd);
        job.dot4 = if (fmt.vecDot4) |d4| d4.pick(cx.simd) else null;
    } else {
        job.dot_f32 = fmt.dotF32Fn(cx.simd);
    }
    cx.parallelFor(n_active * chunks_per_expert, job, IdJob.run);
}

/// Columns of one block of `combine`: the accumulator stays in the cache and the register file.
const combine_cols = 256;

const CombineJob = struct {
    out: Tensor,
    y: Tensor,
    weights: Tensor,
    shared: ?Tensor,
    n: usize,
    k: usize,
    n_tok: usize,
    per_chunk: usize,

    fn run(j: CombineJob, chunk: usize) void {
        const t0 = chunk * j.per_chunk;
        for (t0..@min(t0 + j.per_chunk, j.n_tok)) |t| j.token(t);
    }

    /// `out = ((y0 * w0 + y1 * w1) + ...) + shared`, a block of columns at a time. The block is complete before it is
    /// stored, so `out` may be the same tensor as `shared`.
    fn token(j: CombineJob, t: usize) void {
        const w = j.weights.rowF32(t, 0, 0);
        const dst = j.out.rowF32(t, 0, 0);
        var c0: usize = 0;
        while (c0 < j.n) : (c0 += combine_cols) {
            const len = @min(combine_cols, j.n - c0);
            var acc: [combine_cols]f32 = undefined;
            const y0 = j.y.rowF32(0, t, 0)[c0..][0..len];
            for (acc[0..len], y0) |*a, v| a.* = v * w[0];
            for (1..j.k) |s| {
                const ys = j.y.rowF32(s, t, 0)[c0..][0..len];
                const ws = w[s];
                for (acc[0..len], ys) |*a, v| a.* += v * ws;
            }
            if (j.shared) |sh| {
                const sv = sh.rowF32(t, 0, 0)[c0..][0..len];
                for (acc[0..len], sv) |*a, v| a.* += v;
            }
            @memcpy(dst[c0..][0..len], acc[0..len]);
        }
    }
};

pub fn combine(cx: *const Context, o: common.Payload("moe_combine")) common.Error!void {
    const y = o.y;
    try require(f32Matrix(o.out) and f32Matrix(o.weights) and y.dtype == .f32 and y.nb[0] == 4 and y.ne[3] == 1);
    const n = o.out.ne[0];
    const n_tok = o.out.ne[1];
    const k = y.ne[1];
    try require(k >= 1 and y.ne[0] == n and y.ne[2] == n_tok);
    try require(o.weights.ne[0] == k and o.weights.ne[1] == n_tok);
    try require(!matmul.overlaps(y, o.out) and !matmul.overlaps(o.weights, o.out));
    if (o.shared) |sh| {
        try require(f32Matrix(sh) and sh.ne[0] == n and sh.ne[1] == n_tok);
        // The same tensor or no common byte: a shifted view would be overwritten before it is read.
        try require(!matmul.overlaps(sh, o.out) or (sh.off == o.out.off and sh.nb[1] == o.out.nb[1]));
    }
    if (n_tok == 0 or n == 0) return;
    const per_chunk = tokensPerChunk(cx, n_tok);
    const job: CombineJob = .{
        .out = o.out,
        .y = y,
        .weights = o.weights,
        .shared = o.shared,
        .n = n,
        .k = k,
        .n_tok = n_tok,
        .per_chunk = per_chunk,
    };
    cx.parallelFor(common.ceilDiv(n_tok, per_chunk), job, CombineJob.run);
}

const testing = std.testing;

/// Memory for a few small tensors on the host.
const Arena = struct {
    mem: [64 * 1024]u8 align(64) = undefined,
    buf: backend.Buffer = undefined,
    top: usize = 0,

    fn init(a: *Arena) void {
        a.buf = .{ .host = &a.mem, .len = a.mem.len };
    }

    fn tensor(a: *Arena, dtype: @import("../../core/dtype.zig").DType, ne: []const u32) Tensor {
        const t = Tensor.init(&a.buf, a.top, dtype, ne);
        a.top = std.mem.alignForward(usize, a.top + t.nbytes(), 64);
        return t;
    }
};

test "route picks the largest probabilities, best first, ties to the lower index" {
    var a: Arena = .{};
    a.init();
    const logits = a.tensor(.f32, &.{ 5, 2 });
    const ids = a.tensor(.i32, &.{ 3, 2 });
    const weights = a.tensor(.f32, &.{ 3, 2 });
    // Token 0: expert 3 first, then 0 and 4, which tie. Token 1: all equal, so the first three.
    logits.f32s()[0..5].* = .{ 1, -2, 0, 2, 1 };
    logits.f32s()[5..10].* = .{ 0, 0, 0, 0, 0 };
    var cx: Context = .{ .gpa = testing.allocator, .simd = false };
    defer cx.deinit();
    try route(&cx, .{ .ids = ids, .weights = weights, .logits = logits, .p = .{ .norm_topk = false } });
    try testing.expectEqualSlices(i32, &.{ 3, 0, 4, 0, 1, 2 }, ids.i32s()[0..6]);
    const e: [5]f64 = .{ @exp(1.0), @exp(-2.0), 1, @exp(2.0), @exp(1.0) };
    var total: f64 = 0;
    for (e) |v| total += v;
    try testing.expectApproxEqRel(@as(f32, @floatCast(e[3] / total)), weights.f32s()[0], 1e-6);
    try testing.expectApproxEqRel(@as(f32, @floatCast(e[0] / total)), weights.f32s()[1], 1e-6);
    try testing.expectApproxEqRel(@as(f32, 0.2), weights.f32s()[3], 1e-6);

    // Renormalized and scaled: the weights of a token add up to the scale.
    try route(&cx, .{ .ids = ids, .weights = weights, .logits = logits, .p = .{ .norm_topk = true, .scale = 2.5 } });
    for (0..2) |t| {
        const w = weights.rowF32(t, 0, 0);
        try testing.expectApproxEqRel(@as(f32, 2.5), w[0] + w[1] + w[2], 1e-6);
    }
}

test "route rejects shapes that do not fit" {
    var a: Arena = .{};
    a.init();
    const logits = a.tensor(.f32, &.{ 4, 2 });
    const weights = a.tensor(.f32, &.{ 3, 2 });
    var cx: Context = .{ .gpa = testing.allocator, .simd = false };
    defer cx.deinit();
    const p: backend.RouteParams = .{ .norm_topk = false };
    // More experts used than there are, and ids of the wrong type or length.
    const too_many = a.tensor(.i32, &.{ 5, 2 });
    try testing.expectError(error.InvalidArgument, route(&cx, .{ .ids = too_many, .weights = a.tensor(.f32, &.{ 5, 2 }), .logits = logits, .p = p }));
    try testing.expectError(error.InvalidArgument, route(&cx, .{ .ids = a.tensor(.f32, &.{ 3, 2 }), .weights = weights, .logits = logits, .p = p }));
    try testing.expectError(error.InvalidArgument, route(&cx, .{ .ids = a.tensor(.i32, &.{ 3, 1 }), .weights = weights, .logits = logits, .p = p }));
}

test "matmulId equals one matmul per pair on its expert, and rejects bad ids" {
    var a: Arena = .{};
    a.init();
    const n_in = 32;
    const n_out = 7;
    const n_expert = 3;
    const k = 2;
    const n_tok = 3;
    const w = a.tensor(.f32, &.{ n_in, n_out, n_expert });
    const x = a.tensor(.f32, &.{ n_in, 1, n_tok });
    const out = a.tensor(.f32, &.{ n_out, k, n_tok });
    const ids = a.tensor(.i32, &.{ k, n_tok });
    var prng = std.Random.DefaultPrng.init(5);
    for (w.f32s()[0..w.nelements()]) |*v| v.* = prng.random().floatNorm(f32);
    for (x.f32s()[0..x.nelements()]) |*v| v.* = prng.random().floatNorm(f32);
    ids.i32s()[0..6].* = .{ 2, 0, 1, 1, 0, 2 };
    var cx: Context = .{ .gpa = testing.allocator, .simd = false };
    defer cx.deinit();
    try matmulId(&cx, .{ .out = out, .x = x, .w = w, .ids = ids });
    for (0..n_tok) |t| for (0..k) |s| {
        const e: usize = @intCast(ids.i32s()[t * k + s]);
        for (0..n_out) |r| {
            const want = quant.get(.f32).dotF32Fn(false)(w.row(r, e, 0), x.rowF32(0, t, 0), n_in);
            try testing.expectEqual(want, out.rowF32(s, t, 0)[r]);
        }
    };
    ids.i32s()[4] = 3; // there are experts 0 .. 2
    try testing.expectError(error.InvalidArgument, matmulId(&cx, .{ .out = out, .x = x, .w = w, .ids = ids }));
    ids.i32s()[4] = -1;
    try testing.expectError(error.InvalidArgument, matmulId(&cx, .{ .out = out, .x = x, .w = w, .ids = ids }));
}

test "combine adds the products in slot order, then the shared output, also in place" {
    var a: Arena = .{};
    a.init();
    const y = a.tensor(.f32, &.{ 3, 2, 1 });
    const weights = a.tensor(.f32, &.{ 2, 1 });
    const out = a.tensor(.f32, &.{ 3, 1 });
    const shared = a.tensor(.f32, &.{ 3, 1 });
    y.f32s()[0..6].* = .{ 1, 2, 3, 10, 20, 30 };
    weights.f32s()[0..2].* = .{ 0.5, 0.25 };
    shared.f32s()[0..3].* = .{ 100, 200, 300 };
    var cx: Context = .{ .gpa = testing.allocator, .simd = false };
    defer cx.deinit();
    try combine(&cx, .{ .out = out, .y = y, .weights = weights, .shared = null });
    try testing.expectEqualSlices(f32, &.{ 3, 6, 9 }, out.f32s()[0..3]);
    try combine(&cx, .{ .out = shared, .y = y, .weights = weights, .shared = shared });
    try testing.expectEqualSlices(f32, &.{ 103, 206, 309 }, shared.f32s()[0..3]);
    // The output may not be (or share bytes with) the expert outputs.
    const inside_y = Tensor.init(&a.buf, y.off + 12, .f32, &.{ 3, 1 });
    try testing.expectError(error.InvalidArgument, combine(&cx, .{ .out = inside_y, .y = y, .weights = weights }));
}
