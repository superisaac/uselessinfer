//! RMS normalization and rotary position embedding.
const std = @import("std");
const backend = @import("../backend.zig");
const simd = @import("../../core/simd.zig");
const common = @import("common.zig");

const require = common.require;
const Context = common.Context;

/// Sum of the squares of `n` values: f64 accumulation in the scalar reference, four vector accumulators in f32 with
/// vectors on (about 1e-6 relative to the reference for the sizes of a model's hidden dimension).
fn sumSquares(use_simd: bool, x: [*]const f32, n: usize) f32 {
    if (!use_simd) {
        var sum: f64 = 0;
        for (0..n) |i| sum += @as(f64, x[i]) * x[i];
        return @floatCast(sum);
    }
    const L = simd.f32_lanes;
    const V = @Vector(L, f32);
    var a: [4]V = .{ @splat(0), @splat(0), @splat(0), @splat(0) };
    var i: usize = 0;
    while (i + 4 * L <= n) : (i += 4 * L) {
        inline for (0..4) |u| {
            const v: V = x[i + u * L ..][0..L].*;
            a[u] = @mulAdd(V, v, v, a[u]);
        }
    }
    var acc = (a[0] + a[1]) + (a[2] + a[3]);
    while (i + L <= n) : (i += L) {
        const v: V = x[i..][0..L].*;
        acc = @mulAdd(V, v, v, acc);
    }
    var sum = @reduce(.Add, acc);
    while (i < n) : (i += 1) sum += x[i] * x[i];
    return sum;
}

pub fn rmsnorm(cx: *const Context, o: common.Payload("rmsnorm")) common.Error!void {
    const x = o.x;
    const out = o.out;
    try require(x.dtype == .f32 and out.dtype == .f32 and x.nb[0] == 4 and out.nb[0] == 4);
    try require(std.mem.eql(u32, &x.ne, &out.ne));
    const n = x.ne[0];
    var weight: ?[*]const f32 = null;
    if (o.w) |w| {
        try require(w.dtype == .f32 and w.nb[0] == 4 and w.ne[0] == n and w.nrows() == 1);
        weight = w.rowF32(0, 0, 0);
    }
    for (0..x.ne[3]) |d3| for (0..x.ne[2]) |d2| for (0..x.ne[1]) |d1| {
        const src = x.rowF32(d1, d2, d3);
        const dst = out.rowF32(d1, d2, d3);
        const mean_square: f32 = if (cx.simd)
            sumSquares(true, src, n) / @as(f32, @floatFromInt(n))
        else
            @floatCast(sumSquares(false, src, n) / @as(f64, @floatFromInt(n)));
        const scale: f32 = 1 / @sqrt(mean_square + o.eps);
        if (weight) |wt| {
            for (0..n) |i| dst[i] = src[i] * scale * wt[i];
        } else {
            for (0..n) |i| dst[i] = src[i] * scale;
        }
    };
}

const max_pairs = common.max_head_dim / 2;

pub fn rope(cx: *common.Context, o: common.Payload("rope")) common.Error!void {
    const q = o.q;
    const k = o.k;
    const p = o.p;
    try require(q.dtype == .f32 and k.dtype == .f32 and q.nb[0] == 4 and k.nb[0] == 4);
    try require(o.pos.dtype == .i32 and o.pos.nb[0] == 4);
    const n_tok = q.ne[2];
    try require(k.ne[2] == n_tok and o.pos.ne[0] == n_tok and q.ne[3] == 1 and k.ne[3] == 1);
    try require(q.ne[0] == k.ne[0] and p.n_dims <= q.ne[0] and p.n_dims % 2 == 0 and p.n_dims <= max_pairs * 2);
    const half = p.n_dims / 2;
    var factors: ?[*]const f32 = null;
    if (p.freq_factors) |f| {
        try require(f.dtype == .f32 and f.nb[0] == 4 and f.ne[0] >= half);
        factors = f.rowF32(0, 0, 0);
    }

    // The inverse frequencies depend only on the parameters: compute them once per distinct set.
    var stale = cx.rope_n_dims != p.n_dims or cx.rope_has_factors != (factors != null) or
        cx.rope_base != p.freq_base or cx.rope_scale != p.freq_scale;
    if (!stale) {
        if (factors) |f| {
            for (0..half) |i| {
                if (cx.rope_factors[i] != f[i]) {
                    stale = true;
                    break;
                }
            }
        }
    }
    if (stale) {
        cx.rope_n_dims = p.n_dims;
        cx.rope_has_factors = factors != null;
        cx.rope_base = p.freq_base;
        cx.rope_scale = p.freq_scale;
        for (0..half) |i| {
            const exponent = -2.0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(p.n_dims));
            var freq = std.math.pow(f64, p.freq_base, exponent);
            if (factors) |f| {
                cx.rope_factors[i] = f[i];
                freq /= f[i];
            }
            cx.rope_freqs[i] = freq;
        }
    }

    var cos: [max_pairs]f32 = undefined;
    var sin: [max_pairs]f32 = undefined;
    const pos = o.pos.i32s();
    for (0..n_tok) |t| {
        const position: f64 = @floatFromInt(pos[t]);
        for (0..half) |i| {
            const theta = position * p.freq_scale * cx.rope_freqs[i];
            cos[i] = @floatCast(@cos(theta));
            sin[i] = @floatCast(@sin(theta));
        }
        for (0..q.ne[1]) |h| rotate(q.rowF32(h, t, 0), half, p.style, &cos, &sin);
        for (0..k.ne[1]) |h| rotate(k.rowF32(h, t, 0), half, p.style, &cos, &sin);
    }
}

fn rotate(v: [*]f32, half: usize, style: backend.RopeStyle, cos: []const f32, sin: []const f32) void {
    for (0..half) |i| {
        const a = if (style == .norm) 2 * i else i;
        const b = if (style == .norm) 2 * i + 1 else i + half;
        const x0 = v[a];
        const x1 = v[b];
        v[a] = x0 * cos[i] - x1 * sin[i];
        v[b] = x0 * sin[i] + x1 * cos[i];
    }
}
