//! Matrix multiplication on the GPU.
const std = @import("std");
const backend = @import("../../backend.zig");
const params = @import("../params.zig");
const encode = @import("../encode.zig");
const DType = @import("../../../core/dtype.zig").DType;

const Encoder = encode.Encoder;
const Error = backend.Error;
const Payload = encode.Payload;
const require = encode.require;

/// Simdgroups per threadgroup of `mul_mv` (the shader's NSG).
const mv_simdgroups = 4;
/// Most tokens one `mul_mv` dispatch covers: the weights are read once for all of them. More tokens are done in
/// chunks: the variants for 7 and 8 tokens are slower than two dispatches of 4 (8 concurrent requests decode at half the
/// speed with one), and 4 is as good as any size from 4 to 6 elsewhere.
const mv_max_tokens = 4;
/// Rows of weights and tokens in a tile of `mul_mm`, and its threads per threadgroup (the shader's MM_BM, MM_BN,
/// MM_THREADS); the inner dimension goes `mm_block_k` (MM_BK) elements at a time.
const mm_rows = 64;
const mm_tokens = 32;
const mm_threads = 128;
const mm_block_k = 32;

/// The weight types the kernels decode.
fn weightType(d: DType) bool {
    return switch (d) {
        .f32, .f16, .bf16, .q8_0, .q4_0, .q4_k, .q5_k, .q6_k => true,
        .i32, .q8_k => false,
    };
}

pub fn supports(o: Payload(.matmul)) bool {
    return o.x.dtype == .f32 and o.out.dtype == .f32 and o.x.nb[0] == 4 and o.out.nb[0] == 4 and weightType(o.w.dtype);
}

pub fn run(e: *Encoder, o: Payload(.matmul)) Error!void {
    const x = o.x;
    const w = o.w;
    const out = o.out;
    try require(x.dtype == .f32 and out.dtype == .f32 and w.dtype != .i32);
    try require(x.nb[0] == 4 and out.nb[0] == 4);
    try require(w.ne[2] == 1 and w.ne[3] == 1);
    try require(x.ne[0] == w.ne[0] and out.ne[0] == w.ne[1]);
    try require(x.ne[1] == out.ne[1] and x.ne[2] == 1 and x.ne[3] == 1 and out.ne[2] == 1 and out.ne[3] == 1);
    const n_tok = x.ne[1];
    if (n_tok == 0 or w.ne[1] == 0) return;
    // Rows of x and out are only used when there is more than one token; a single row's stride may be anything.
    const x_nb1: u32 = if (n_tok > 1) @intCast(x.nb[1]) else 0;
    const out_nb1: u32 = if (n_tok > 1) @intCast(out.nb[1]) else 0;

    // More tokens than one tile of `mul_mm` has: tiles on the matrix units. Below that its few threadgroups leave the GPU
    // idle, and chunks of `mul_mv` are as fast or faster (up to 32 tokens: 3.3k t/s against 2.8k in a prefill by steps of
    // 32; at 48: 4.5k against 3.8k). (The store of a tile wants whole floats between rows.)
    if (n_tok > mm_tokens and e.cx.simdgroup_matrix and x_nb1 % 4 == 0 and out_nb1 % 4 == 0) {
        return mulMm(e, w, x, out, x_nb1, out_nb1);
    }

    var t0: u32 = 0;
    while (t0 < n_tok) {
        const nt = @min(n_tok - t0, mv_max_tokens);
        try mulMv(e, w, x, out, t0, nt, x_nb1, out_nb1);
        t0 += nt;
    }
}

/// Tokens `t0 .. t0 + nt` (at most 8) against all rows of `w`.
fn mulMv(e: *Encoder, w: backend.Tensor, x: backend.Tensor, out: backend.Tensor, t0: u32, nt: u32, x_nb1: u32, out_nb1: u32) Error!void {
    const rows_per_simd: u32 = if (nt <= 2) 4 else 2;
    _ = try e.use("mul_mv", &.{ params.fc(.dtype, @intFromEnum(w.dtype)), params.fc(.nt, nt), params.fc(.nr, rows_per_simd) });
    e.bind(0, w);
    e.bindFrom(1, x, @as(usize, t0) * x.nb[1]);
    e.bindFrom(2, out, @as(usize, t0) * out.nb[1]);
    e.args(3, params.MulMv{
        .n_in = w.ne[0],
        .n_out = w.ne[1],
        .w_nb1 = if (w.ne[1] > 1) @intCast(w.nb[1]) else 0,
        .x_nb1 = x_nb1,
        .out_nb1 = out_nb1,
    });
    const rows_per_group = mv_simdgroups * rows_per_simd;
    e.dispatch(.{ .x = encode.ceilDiv(w.ne[1], rows_per_group) }, .{ .x = 32 * mv_simdgroups });
}

/// All tokens against all rows of `w`, in tiles of `mm_rows` rows x `mm_tokens` tokens.
fn mulMm(e: *Encoder, w: backend.Tensor, x: backend.Tensor, out: backend.Tensor, x_nb1: u32, out_nb1: u32) Error!void {
    _ = try e.use("mul_mm", &.{params.fc(.dtype, @intFromEnum(w.dtype))});
    e.bind(0, w);
    e.bind(1, x);
    e.bind(2, out);
    e.args(3, params.MulMm{
        .n_in = w.ne[0],
        .n_out = w.ne[1],
        .n_tok = x.ne[1],
        .w_nb1 = if (w.ne[1] > 1) @intCast(w.nb[1]) else 0,
        .x_nb1 = x_nb1,
        .out_nb1 = out_nb1,
    });
    // The tiles of w and of x; the same memory stages the result of a tile on the edge of the output.
    const tiles = (mm_rows + mm_tokens) * mm_block_k * @sizeOf(f32);
    e.threadgroupMemory(0, @max(tiles, mm_rows * mm_tokens * @sizeOf(f32)));
    e.dispatch(.{ .x = encode.ceilDiv(w.ne[1], mm_rows), .y = encode.ceilDiv(x.ne[1], mm_tokens) }, .{ .x = mm_threads });
}
