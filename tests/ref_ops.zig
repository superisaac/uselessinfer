//! Naive reference implementations of the backend ops on plain slices, accumulating in f64.
//! They are the oracle of the conformance suite: simple enough to be checked by reading.
const std = @import("std");

/// out[t][o] = sum_i x[t][i] * w[o][i]
pub fn matmul(out: []f32, x: []const f32, w: []const f32, n_in: usize, n_out: usize, n_tok: usize) void {
    for (0..n_tok) |t| for (0..n_out) |o| {
        var s: f64 = 0;
        for (0..n_in) |i| s += @as(f64, x[t * n_in + i]) * w[o * n_in + i];
        out[t * n_out + o] = @floatCast(s);
    };
}

/// What a quantized-weight matmul sees as its input: the activations quantized to Q8_0 (blocks of 32 values, scale
/// max|x| / 127 stored as f16, round half away from zero) and decoded again. Written out here, independently of the
/// engine's quantizer, so that the two check each other.
pub fn roundTripQ8_0(x: []f32) void {
    std.debug.assert(x.len % 32 == 0);
    var b: usize = 0;
    while (b < x.len) : (b += 32) {
        const block = x[b..][0..32];
        var amax: f32 = 0;
        for (block) |v| amax = @max(amax, @abs(v));
        const d = amax / 127;
        const id: f32 = if (d != 0) 1 / d else 0;
        const stored: f32 = @as(f16, @floatCast(d));
        for (block) |*v| v.* = std.math.clamp(@round(v.* * id), -127, 127) * stored;
    }
}

/// What a Q4_0 KV cache returns for a row: blocks of 32 values, scale `max / -8` (stored as f16) where `max` is the
/// signed element of largest magnitude, quant `min(15, trunc(x / d + 8.5))`, decoded as `(q - 8) * d`. Written out here
/// from the format definition, independently of the engine's encoder.
pub fn roundTripQ4_0(x: []f32) void {
    std.debug.assert(x.len % 32 == 0);
    var b: usize = 0;
    while (b < x.len) : (b += 32) {
        const block = x[b..][0..32];
        var amax: f32 = 0;
        var max: f32 = 0;
        for (block) |v| {
            if (amax < @abs(v)) {
                amax = @abs(v);
                max = v;
            }
        }
        const d = max / -8;
        const id: f32 = if (d != 0) 1 / d else 0;
        const stored: f32 = @as(f16, @floatCast(d));
        for (block) |*v| v.* = (@min(@trunc(v.* * id + 8.5), 15) - 8) * stored;
    }
}

/// The element types of a KV cache.
pub const CacheType = enum { f32, f16, bf16, q8_0, q4_0 };

/// Round rows of `row_len` values to what a cache of type `t` holds, so that an oracle sees what the kernels read.
/// The quantized types use the independent round-trip oracles above.
pub fn roundToCache(t: CacheType, data: []f32, row_len: usize) void {
    switch (t) {
        .f32 => {},
        .f16 => for (data) |*x| {
            x.* = @as(f16, @floatCast(x.*));
        },
        .bf16 => for (data) |*x| {
            const bits: u32 = @bitCast(x.*);
            x.* = @bitCast((bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000); // nearest even; finite values only
        },
        .q8_0 => for (0..data.len / row_len) |r| roundTripQ8_0(data[r * row_len ..][0..row_len]),
        .q4_0 => for (0..data.len / row_len) |r| roundTripQ4_0(data[r * row_len ..][0..row_len]),
    }
}

/// What a K-quant weight matmul sees as its input: the activations quantized to Q8_K (llama.cpp's scaling:
/// the signed maximum maps to -128, `d = -max / 128`, round half away from zero) and decoded again.
pub fn roundTripQ8_K(x: []f32) void {
    std.debug.assert(x.len % 256 == 0);
    var b: usize = 0;
    while (b < x.len) : (b += 256) {
        const block = x[b..][0..256];
        var amax: f32 = 0;
        var max: f32 = 0;
        for (block) |v| {
            if (amax < @abs(v)) {
                amax = @abs(v);
                max = v;
            }
        }
        const iscale: f32 = if (max != 0) -128 / max else 0;
        const d: f32 = if (iscale != 0) 1 / iscale else 0;
        for (block) |*v| {
            const q: f32 = @min(@max(@round(v.* * iscale), -128), 127);
            v.* = d * q;
        }
    }
}

pub fn rmsnorm(out: []f32, x: []const f32, w: ?[]const f32, n: usize, rows: usize, eps: f32) void {
    for (0..rows) |r| {
        var ss: f64 = 0;
        for (x[r * n ..][0..n]) |v| ss += @as(f64, v) * v;
        const scale = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(n)) + eps);
        for (0..n) |i| out[r * n + i] = @floatCast(x[r * n + i] * scale * (if (w) |wt| wt[i] else 1.0));
    }
}

pub fn silu(x: f64) f64 {
    return x / (1.0 + @exp(-x));
}

pub fn gelu(x: f64) f64 {
    return 0.5 * x * (1.0 + std.math.tanh(@sqrt(2.0 / std.math.pi) * (x + 0.044715 * x * x * x)));
}

/// Rotate one head vector in place. `norm` pairs (2i, 2i+1), `neox` pairs (i, i + n_dims/2).
pub fn rope(v: []f32, pos: f64, n_dims: usize, neox: bool, base: f64, scale: f64, factors: ?[]const f32) void {
    for (0..n_dims / 2) |i| {
        var freq = std.math.pow(f64, base, -2.0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(n_dims)));
        if (factors) |f| freq /= f[i];
        const theta = pos * scale * freq;
        const a = if (neox) i else 2 * i;
        const b = if (neox) i + n_dims / 2 else 2 * i + 1;
        const x0: f64 = v[a];
        const x1: f64 = v[b];
        v[a] = @floatCast(x0 * @cos(theta) - x1 * @sin(theta));
        v[b] = @floatCast(x0 * @sin(theta) + x1 * @cos(theta));
    }
}

pub const Attn = struct {
    n_head: usize,
    n_kv: usize,
    dk: usize,
    dv: usize,
    scale: f32,
    softcap: f32 = 0,
    /// 0 attends to everything up to the query position.
    window: usize = 0,
};

/// One query token at position `pos`. q: [n_head][dk], k: [ctx][n_kv][dk], v: [ctx][n_kv][dv],
/// out: [n_head][dv]. Plain two-pass softmax.
pub fn attention(gpa: std.mem.Allocator, out: []f32, q: []const f32, k: []const f32, v: []const f32, pos: usize, a: Attn) !void {
    const lo = if (a.window > 0 and pos + 1 > a.window) pos + 1 - a.window else 0;
    const scores = try gpa.alloc(f64, pos + 1);
    defer gpa.free(scores);
    for (0..a.n_head) |h| {
        const kvh = h / (a.n_head / a.n_kv);
        var max: f64 = -std.math.inf(f64);
        for (lo..pos + 1) |j| {
            var s: f64 = 0;
            for (0..a.dk) |d| s += @as(f64, q[h * a.dk + d]) * k[(j * a.n_kv + kvh) * a.dk + d];
            s *= a.scale;
            if (a.softcap > 0) s = a.softcap * std.math.tanh(s / a.softcap);
            scores[j] = s;
            max = @max(max, s);
        }
        var sum: f64 = 0;
        for (lo..pos + 1) |j| {
            scores[j] = @exp(scores[j] - max);
            sum += scores[j];
        }
        for (0..a.dv) |d| {
            var acc: f64 = 0;
            for (lo..pos + 1) |j| acc += scores[j] * v[(j * a.n_kv + kvh) * a.dv + d];
            out[h * a.dv + d] = @floatCast(acc / sum);
        }
    }
}

/// The experts of every token: `p = softmax(logits)` in f64, the `k` largest (best first, a tie goes to the lower index),
/// their weights `p`, divided by their sum (at least 6.1e-5) when `norm`, times `scale`. logits: `[n_tok][n_expert]`.
pub fn moeRoute(ids: []i32, weights: []f32, logits: []const f32, n_expert: usize, k: usize, n_tok: usize, norm: bool, scale: f32) void {
    for (0..n_tok) |t| {
        var p: [512]f64 = undefined;
        var max: f64 = -std.math.inf(f64);
        for (logits[t * n_expert ..][0..n_expert]) |v| max = @max(max, v);
        var sum: f64 = 0;
        for (0..n_expert) |i| {
            p[i] = @exp(@as(f64, logits[t * n_expert + i]) - max);
            sum += p[i];
        }
        for (p[0..n_expert]) |*v| v.* /= sum;
        var picked: [32]f64 = undefined;
        for (0..k) |s| {
            var best: usize = 0;
            for (0..n_expert) |i| {
                if (p[i] > p[best]) best = i;
            }
            ids[t * k + s] = @intCast(best);
            picked[s] = p[best];
            p[best] = -1;
        }
        var total: f64 = 0;
        for (picked[0..k]) |v| total += v;
        for (0..k) |s| {
            var v = picked[s];
            if (norm) v /= @max(total, 6.103515625e-5);
            weights[t * k + s] = @floatCast(v * scale);
        }
    }
}

/// `out[t] = sum_s weights[t][s] * y[t][s]` (+ `shared[t]`), in the order and with the roundings the op specifies: every
/// product is rounded to f32 first and the terms are added in slot order. y: `[n_tok][k][n]`.
pub fn moeCombine(out: []f32, y: []const f32, weights: []const f32, shared: ?[]const f32, n: usize, k: usize, n_tok: usize) void {
    for (0..n_tok) |t| for (0..n) |i| {
        var acc: f32 = y[(t * k) * n + i] * weights[t * k];
        for (1..k) |s| acc += y[(t * k + s) * n + i] * weights[t * k + s];
        if (shared) |sh| acc += sh[t * n + i];
        out[t * n + i] = acc;
    };
}

test "route oracle on a hand-checked token" {
    // exp(0), exp(ln 2), exp(ln 3), exp(ln 4) / 10 = 0.1, 0.2, 0.3, 0.4.
    const logits = [_]f32{ 0, @log(2.0), @log(3.0), @log(4.0) };
    var ids: [2]i32 = undefined;
    var w: [2]f32 = undefined;
    moeRoute(&ids, &w, &logits, 4, 2, 1, false, 1);
    try std.testing.expectEqualSlices(i32, &.{ 3, 2 }, &ids);
    try std.testing.expectApproxEqAbs(@as(f32, 0.4), w[0], 1e-7);
    try std.testing.expectApproxEqAbs(@as(f32, 0.3), w[1], 1e-7);
    moeRoute(&ids, &w, &logits, 4, 2, 1, true, 2);
    try std.testing.expectApproxEqAbs(@as(f32, 2 * 4.0 / 7.0), w[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2 * 3.0 / 7.0), w[1], 1e-6);
}

test "combine oracle adds in slot order" {
    // 2^24 + 1 is not representable: the order of the additions changes the result.
    const y = [_]f32{ 16777216, 1, 1 };
    const w = [_]f32{ 1, 1, 1 };
    var out: [1]f32 = undefined;
    moeCombine(&out, &y, &w, null, 1, 3, 1);
    try std.testing.expectEqual(@as(f32, 16777216), out[0]); // (2^24 + 1) + 1, each step rounding back to 2^24
    const shared = [_]f32{2};
    moeCombine(&out, &y, &w, &shared, 1, 3, 1);
    try std.testing.expectEqual(@as(f32, 16777218), out[0]);
}

test "q4_0 round trip oracle on a hand-checked block" {
    var x: [32]f32 = @splat(0);
    // The largest magnitude is -4, so d = 0.5; x / d + 8.5 = 8.5 + 2 * x truncates to the quant.
    x[0] = -4; // quant 0 (the end that lands on the grid)
    x[1] = 3.6; // 7.2 + 8.5 = 15.7 -> 15
    x[2] = 4; // 8 + 8.5 = 16.5 -> saturates at 15, decodes to 3.5
    x[3] = 0.74; // 1.48 + 8.5 = 9.98 -> 9, decodes to 0.5
    x[4] = -0.26; // -0.52 + 8.5 = 7.98 -> 7, decodes to -0.5
    var y = x;
    roundTripQ4_0(&y);
    try std.testing.expectEqual(@as(f32, -4), y[0]);
    try std.testing.expectEqual(@as(f32, 3.5), y[1]);
    try std.testing.expectEqual(@as(f32, 3.5), y[2]);
    try std.testing.expectEqual(@as(f32, 0.5), y[3]);
    try std.testing.expectEqual(@as(f32, -0.5), y[4]);
    try std.testing.expectEqual(@as(f32, 0), y[9]); // a zero is quant 8
    var zeros: [32]f32 = @splat(0);
    roundTripQ4_0(&zeros);
    for (zeros) |v| try std.testing.expectEqual(@as(f32, 0), v);
}

test "q8_0 round trip oracle on a hand-checked block" {
    var x: [64]f32 = @splat(0);
    // First block: scale 127 / 127 = 1 (exactly representable), so values land on integers, ties away from zero.
    x[0] = 127;
    x[1] = -63.5;
    x[2] = 0.4;
    x[3] = 2.5;
    // Second block: scale 254 / 127 = 2.
    x[32] = -254;
    x[33] = 3; // 1.5 steps: rounds to 2 steps
    var y = x;
    roundTripQ8_0(&y);
    try std.testing.expectEqual(@as(f32, 127), y[0]);
    try std.testing.expectEqual(@as(f32, -64), y[1]);
    try std.testing.expectEqual(@as(f32, 0), y[2]);
    try std.testing.expectEqual(@as(f32, 3), y[3]);
    try std.testing.expectEqual(@as(f32, -254), y[32]);
    try std.testing.expectEqual(@as(f32, 4), y[33]);
    try std.testing.expectEqual(@as(f32, 0), y[40]); // zeros stay zero
    var zeros: [32]f32 = @splat(0); // an all-zero block has no scale
    roundTripQ8_0(&zeros);
    for (zeros) |v| try std.testing.expectEqual(@as(f32, 0), v);
}

test "attention oracle on a hand-checked case" {
    // One head, one key/value pair per position: uniform scores give the mean of the values.
    const q = [_]f32{ 0, 0 };
    const k = [_]f32{ 1, 1, 2, 2 };
    const v = [_]f32{ 10, 20 };
    var out: [1]f32 = undefined;
    try attention(std.testing.allocator, &out, &q, &k, &v, 1, .{ .n_head = 1, .n_kv = 1, .dk = 2, .dv = 1, .scale = 1 });
    try std.testing.expectApproxEqAbs(@as(f32, 15), out[0], 1e-6);
}

test "rope oracle rotates by the expected angle" {
    var v = [_]f32{ 1, 0, 0, 1 };
    rope(&v, 1, 4, false, 1, 1, null); // base 1: every pair rotates by exactly one radian
    try std.testing.expectApproxEqAbs(@cos(@as(f32, 1)), v[0], 1e-6);
    try std.testing.expectApproxEqAbs(@sin(@as(f32, 1)), v[1], 1e-6);
    try std.testing.expectApproxEqAbs(-@sin(@as(f32, 1)), v[2], 1e-6);
}
