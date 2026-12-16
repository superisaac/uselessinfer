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
