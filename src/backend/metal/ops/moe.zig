//! The ops of a mixture-of-experts feed-forward block on the GPU: `moe_route`, `matmul_id` and `moe_combine`.
const std = @import("std");
const backend = @import("../../backend.zig");
const params = @import("../params.zig");
const encode = @import("../encode.zig");
const hazards = @import("../hazards.zig");
const DType = @import("../../../core/dtype.zig").DType;

const Encoder = encode.Encoder;
const Error = backend.Error;
const Payload = encode.Payload;
const Tensor = backend.Tensor;
const require = encode.require;

/// Tokens (simdgroups) per threadgroup of `moe_route` (the shader's ROUTE_SG).
const route_tokens = 4;
/// Simdgroups per threadgroup of `mul_mv_id` and the rows each takes (as `mul_mv` with a token or two: 4 rows).
const mv_simdgroups = 4;
const mv_rows_per_simd = 4;
/// The tile of `mul_mm_id` (MM_BM, MM_BN, MM_THREADS, MM_BK of the shader, which are `mul_mm`'s) and the threads of `moe_map`.
const mm_rows = 64;
const mm_pairs = 32;
const mm_threads = 128;
const mm_block_k = 32;
const map_threads = 256;
/// Experts `moe_map` groups at most (MAP_EXPERTS).
const map_experts = 512;

fn weightType(d: DType) bool {
    return switch (d) {
        .f32, .f16, .bf16, .q8_0, .q4_0, .q4_k, .q5_k, .q6_k => true,
        .i32, .q8_k => false,
    };
}

fn isF32(t: Tensor) bool {
    return t.dtype == .f32 and t.nb[0] == 4;
}

fn isI32(t: Tensor) bool {
    return t.dtype == .i32 and t.nb[0] == 4;
}

/// A byte stride for a 32-bit parameter: 0 for a dimension of one element, whose stride means nothing.
fn stride(t: Tensor, dim: usize) Error!u32 {
    return if (t.ne[dim] > 1) encode.u32Of(t.nb[dim]) else 0;
}

/// The tensors share a byte of memory.
fn overlap(a: Tensor, b: Tensor) bool {
    const ra = hazards.Range.of(a) orelse return false;
    const rb = hazards.Range.of(b) orelse return false;
    return ra.overlaps(rb);
}

// ---- moe_route -------------------------------------------------------------------------------------------------------

pub fn supportsRoute(o: Payload(.moe_route)) bool {
    return isF32(o.logits) and isF32(o.weights) and isI32(o.ids);
}

pub fn route(e: *Encoder, o: Payload(.moe_route)) Error!void {
    const logits = o.logits;
    try require(isF32(logits) and isF32(o.weights) and isI32(o.ids));
    try require(logits.ne[2] == 1 and logits.ne[3] == 1 and o.ids.ne[2] == 1 and o.ids.ne[3] == 1 and o.weights.ne[2] == 1 and o.weights.ne[3] == 1);
    const n_expert = logits.ne[0];
    const k = o.ids.ne[0];
    const n_tok = logits.ne[1];
    try require(n_expert >= 1 and n_expert <= backend.max_experts);
    try require(k >= 1 and k <= n_expert and k <= backend.max_experts_used);
    try require(o.ids.ne[1] == n_tok and o.weights.ne[0] == k and o.weights.ne[1] == n_tok);
    try require(!overlap(o.ids, logits) and !overlap(o.weights, logits) and !overlap(o.ids, o.weights));
    if (n_tok == 0) return;
    _ = try e.use("moe_route", &.{});
    e.bind(0, logits);
    e.bind(1, o.ids);
    e.bind(2, o.weights);
    e.args(3, params.MoeRoute{
        .n_expert = n_expert,
        .k = k,
        .n_tok = n_tok,
        .logits_nb1 = try stride(logits, 1),
        .ids_nb1 = try stride(o.ids, 1),
        .w_nb1 = try stride(o.weights, 1),
        .norm = @intFromBool(o.p.norm_topk),
        .scale = o.p.scale,
    });
    e.dispatch(.{ .x = encode.ceilDiv(n_tok, route_tokens) }, .{ .x = 32 * route_tokens });
}

// ---- matmul_id -------------------------------------------------------------------------------------------------------

pub fn supportsMatmulId(o: Payload(.matmul_id)) bool {
    return isF32(o.x) and isF32(o.out) and isI32(o.ids) and weightType(o.w.dtype);
}

pub fn matmulId(e: *Encoder, o: Payload(.matmul_id)) Error!void {
    const w = o.w;
    const x = o.x;
    const out = o.out;
    const ids = o.ids;
    try require(isF32(x) and isF32(out) and isI32(ids) and weightType(w.dtype));
    try require(w.ne[3] == 1 and x.ne[3] == 1 and out.ne[3] == 1 and ids.ne[2] == 1 and ids.ne[3] == 1);
    const n_in = w.ne[0];
    const n_out = w.ne[1];
    const n_expert = w.ne[2];
    const k = ids.ne[0];
    const n_tok = ids.ne[1];
    try require(n_expert >= 1 and k >= 1);
    try require(x.ne[0] == n_in and (x.ne[1] == 1 or x.ne[1] == k) and x.ne[2] == n_tok);
    try require(out.ne[0] == n_out and out.ne[1] == k and out.ne[2] == n_tok);
    // The kernels read x and the ids while they write out; the scratch is not any of them.
    try require(!overlap(out, x) and !overlap(out, ids) and !overlap(out, w));
    if (o.map) |m| {
        try require(isI32(m) and m.ne[1] == 1 and m.ne[2] == 1 and m.ne[3] == 1);
        try require(m.ne[0] >= backend.matmulIdMapLen(n_expert, k, n_tok));
        try require(!overlap(m, x) and !overlap(m, out) and !overlap(m, ids) and !overlap(m, w));
    }
    if (n_tok == 0 or n_out == 0) return;

    const p: params.MulMvId = .{
        .n_in = n_in,
        .n_out = n_out,
        .k = k,
        .n_x = x.ne[1],
        .n_expert = n_expert,
        .w_nb1 = try stride(w, 1),
        .w_nb2 = try stride(w, 2),
        .x_nb1 = try stride(x, 1),
        .x_nb2 = try stride(x, 2),
        .out_nb1 = try stride(out, 1),
        .out_nb2 = try stride(out, 2),
        .ids_nb1 = try stride(ids, 1),
    };
    // Many pairs per expert: tiles, from the pairs grouped by expert. Tiles need whole floats between rows (the store of a
    // tile), and `moe_map` groups up to `map_experts` experts. The pairs of a few tokens are spread so thin over the experts
    // that most of every tile is empty: those go to the vector kernel.
    const aligned = p.x_nb1 % 4 == 0 and p.x_nb2 % 4 == 0 and p.out_nb1 % 4 == 0 and p.out_nb2 % 4 == 0;
    const busy = @as(u64, k) * n_tok >= @as(u64, e.cx.moe_mm_min_pairs) * n_expert;
    if (o.map) |m| {
        if (e.cx.simdgroup_matrix and busy and aligned and n_expert <= map_experts) {
            return mulMmId(e, w, x, out, ids, m, p, n_tok);
        }
    }
    try mulMvId(e, w, x, out, ids, p, n_tok);
}

/// One threadgroup row per pair, each pair against the matrix of its expert.
fn mulMvId(e: *Encoder, w: Tensor, x: Tensor, out: Tensor, ids: Tensor, p: params.MulMvId, n_tok: u32) Error!void {
    _ = try e.use("mul_mv_id", &.{ params.fc(.dtype, @intFromEnum(w.dtype)), params.fc(.nt, 1), params.fc(.nr, mv_rows_per_simd) });
    e.bind(0, w);
    e.bind(1, x);
    e.bind(2, out);
    e.bind(3, ids);
    e.args(4, p);
    e.dispatch(.{ .x = encode.ceilDiv(p.n_out, mv_simdgroups * mv_rows_per_simd), .y = p.k * n_tok }, .{ .x = 32 * mv_simdgroups });
}

/// The pairs grouped by expert, then tiles of `mm_rows` weight rows by `mm_pairs` pairs for each expert.
fn mulMmId(e: *Encoder, w: Tensor, x: Tensor, out: Tensor, ids: Tensor, map: Tensor, p: params.MulMvId, n_tok: u32) Error!void {
    _ = try e.use("moe_map", &.{});
    e.bind(0, ids);
    e.bind(1, map);
    e.args(2, params.MoeMap{ .n_expert = p.n_expert, .k = p.k, .n_tok = n_tok, .ids_nb1 = p.ids_nb1 });
    e.dispatch(.{ .x = 1 }, .{ .x = map_threads });
    e.barrier(); // the products read what the grouping wrote

    _ = try e.use("mul_mm_id", &.{params.fc(.dtype, @intFromEnum(w.dtype))});
    e.bind(0, w);
    e.bind(1, x);
    e.bind(2, out);
    e.bind(3, map);
    e.args(4, params.MulMmId{
        .n_in = p.n_in,
        .n_out = p.n_out,
        .k = p.k,
        .n_x = p.n_x,
        .n_expert = p.n_expert,
        .w_nb1 = p.w_nb1,
        .w_nb2 = p.w_nb2,
        .x_nb1 = p.x_nb1,
        .x_nb2 = p.x_nb2,
        .out_nb1 = p.out_nb1,
        .out_nb2 = p.out_nb2,
    });
    // As `mul_mm`: the tiles of w and of the pairs' activations, and the same memory staging a tile on its way out. The
    // grid has as many pair tiles along y as tokens (an expert has one pair per token at most when a router chose); a
    // threadgroup takes more than one when an expert has more pairs than that.
    const tiles = (mm_rows + mm_pairs) * mm_block_k * @sizeOf(f32);
    e.threadgroupMemory(0, @max(tiles, mm_rows * mm_pairs * @sizeOf(f32)));
    e.dispatch(.{ .x = encode.ceilDiv(p.n_out, mm_rows), .y = encode.ceilDiv(n_tok, mm_pairs), .z = p.n_expert }, .{ .x = mm_threads });
}

// ---- moe_combine -----------------------------------------------------------------------------------------------------

pub fn supportsCombine(o: Payload(.moe_combine)) bool {
    return isF32(o.out) and isF32(o.y) and isF32(o.weights) and (if (o.shared) |s| isF32(s) else true);
}

pub fn combine(e: *Encoder, o: Payload(.moe_combine)) Error!void {
    const y = o.y;
    try require(isF32(o.out) and isF32(o.weights) and isF32(y) and y.ne[3] == 1);
    try require(o.out.ne[2] == 1 and o.out.ne[3] == 1 and o.weights.ne[2] == 1 and o.weights.ne[3] == 1);
    const n = o.out.ne[0];
    const n_tok = o.out.ne[1];
    const k = y.ne[1];
    try require(k >= 1 and y.ne[0] == n and y.ne[2] == n_tok);
    try require(o.weights.ne[0] == k and o.weights.ne[1] == n_tok);
    try require(!overlap(y, o.out) and !overlap(o.weights, o.out));
    if (o.shared) |sh| {
        try require(isF32(sh) and sh.ne[0] == n and sh.ne[1] == n_tok and sh.ne[2] == 1 and sh.ne[3] == 1);
        // The same tensor or no common byte: a shifted view would be overwritten before it is read.
        try require(!overlap(sh, o.out) or (sh.off == o.out.off and sh.buf.handle == o.out.buf.handle and sh.nb[1] == o.out.nb[1]));
    }
    if (n_tok == 0 or n == 0) return;
    _ = try e.use("moe_combine", &.{});
    e.bind(0, y);
    e.bind(1, o.weights);
    e.bind(2, o.shared orelse y); // something valid to bind: it is not read without `has_shared`
    e.bind(3, o.out);
    e.args(4, params.MoeCombine{
        .n = n,
        .k = k,
        .n_tok = n_tok,
        .y_nb1 = try stride(y, 1),
        .y_nb2 = try stride(y, 2),
        .w_nb1 = try stride(o.weights, 1),
        .out_nb1 = try stride(o.out, 1),
        .shared_nb1 = if (o.shared) |sh| try stride(sh, 1) else 0,
        .has_shared = @intFromBool(o.shared != null),
    });
    const threads = 256;
    e.dispatch(.{ .x = encode.ceilDiv(n, threads), .y = n_tok }, .{ .x = threads });
}
