//! rmsnorm and rope on the GPU.
const std = @import("std");
const backend = @import("../../backend.zig");
const params = @import("../params.zig");
const encode = @import("../encode.zig");

const Encoder = encode.Encoder;
const Error = backend.Error;
const Op = backend.Op;
const Payload = encode.Payload;
const require = encode.require;

pub fn supportsRmsnorm(o: Payload(.rmsnorm)) bool {
    return o.x.dtype == .f32 and o.out.dtype == .f32 and o.x.nb[0] == 4 and o.out.nb[0] == 4 and
        (o.w == null or (o.w.?.dtype == .f32 and o.w.?.nb[0] == 4));
}

pub fn rmsnorm(e: *Encoder, o: Payload(.rmsnorm)) Error!void {
    const x = o.x;
    const out = o.out;
    try require(x.dtype == .f32 and out.dtype == .f32 and x.nb[0] == 4 and out.nb[0] == 4);
    try require(std.mem.eql(u32, &x.ne, &out.ne));
    const n = x.ne[0];
    if (o.w) |w| try require(w.dtype == .f32 and w.nb[0] == 4 and w.ne[0] == n and w.nrows() == 1);
    const rows = x.nrows();
    if (rows == 0 or n == 0) return;

    const pipe = try e.use("rmsnorm", &.{});
    e.bind(0, x);
    e.bind(1, o.w orelse x); // not read without a weight
    e.bind(2, out);
    e.args(3, params.Rmsnorm{
        .n = n,
        .ne1 = x.ne[1],
        .ne2 = x.ne[2],
        .x_nb1 = @intCast(x.nb[1]),
        .x_nb2 = @intCast(x.nb[2]),
        .x_nb3 = @intCast(x.nb[3]),
        .out_nb1 = @intCast(out.nb[1]),
        .out_nb2 = @intCast(out.nb[2]),
        .out_nb3 = @intCast(out.nb[3]),
        .eps = o.eps,
        .has_weight = @intFromBool(o.w != null),
    });
    // About four elements per thread, a whole number of SIMD groups, at most 256 threads.
    const threads: u32 = @min(@min(256, pipe.max_threads), std.mem.alignForward(u32, encode.ceilDiv(n, 4), 32));
    e.dispatch(.{ .x = @intCast(rows) }, .{ .x = threads });
}

pub fn supportsRope(o: Payload(.rope)) bool {
    const p = o.p;
    const factors_ok = if (p.freq_factors) |f| f.dtype == .f32 and f.nb[0] == 4 else true;
    return o.q.dtype == .f32 and o.k.dtype == .f32 and o.q.nb[0] == 4 and o.k.nb[0] == 4 and o.pos.dtype == .i32 and
        p.n_dims / 2 <= params.max_rope_pairs and factors_ok;
}

pub fn rope(e: *Encoder, o: Payload(.rope)) Error!void {
    const q = o.q;
    const k = o.k;
    const p = o.p;
    try require(q.dtype == .f32 and k.dtype == .f32 and q.nb[0] == 4 and k.nb[0] == 4);
    try require(o.pos.dtype == .i32 and o.pos.nb[0] == 4);
    const n_tok = q.ne[2];
    try require(k.ne[2] == n_tok and o.pos.ne[0] == n_tok and q.ne[3] == 1 and k.ne[3] == 1);
    try require(q.ne[0] == k.ne[0] and p.n_dims <= q.ne[0] and p.n_dims % 2 == 0 and p.n_dims / 2 <= params.max_rope_pairs);
    var factors: ?[*]const f32 = null;
    if (p.freq_factors) |f| {
        try require(f.dtype == .f32 and f.nb[0] == 4 and f.ne[0] >= p.n_dims / 2);
        factors = f.rowF32(0, 0, 0);
    }
    if (n_tok == 0 or p.n_dims == 0) return;

    const table = &e.cx.rope;
    table.update(p, factors);
    var rp: params.Rope = .{
        .n_pairs = p.n_dims / 2,
        .neox = @intFromBool(p.style == .neox),
        .n_head = q.ne[1],
        .n_kv = k.ne[1],
        .q_nb1 = @intCast(q.nb[1]),
        .q_nb2 = if (n_tok > 1) @intCast(q.nb[2]) else 0,
        .k_nb1 = @intCast(k.nb[1]),
        .k_nb2 = if (n_tok > 1) @intCast(k.nb[2]) else 0,
        .f_hi = undefined,
        .f_lo = undefined,
    };
    @memcpy(rp.f_hi[0..rp.n_pairs], table.hi[0..rp.n_pairs]);
    @memcpy(rp.f_lo[0..rp.n_pairs], table.lo[0..rp.n_pairs]);

    _ = try e.use("rope", &.{});
    e.bind(0, q);
    e.bind(1, k);
    e.bind(2, o.pos);
    e.args(3, rp);
    const heads = q.ne[1] + k.ne[1];
    // 32 pairs along x, the heads along y: a threadgroup of 32 x 8 covers a whole token's heads for typical models.
    const tx: u32 = @min(32, rp.n_pairs);
    const ty: u32 = @min(8, heads);
    e.dispatch(.{ .x = encode.ceilDiv(rp.n_pairs, tx), .y = encode.ceilDiv(heads, ty), .z = n_tok }, .{ .x = tx, .y = ty });
}
