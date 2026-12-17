//! The rotary frequencies of a rope op. The kernel needs the inverse frequency of every pair with more precision than an
//! f32 has (the angle is position times frequency), so the host computes them in f64 and hands them over as two f32:
//! `hi` is the f64 rounded to f32 and `lo` is what that rounding left over.
const std = @import("std");
const backend = @import("../../backend.zig");
const params = @import("../params.zig");

/// The frequencies of the last parameters seen: the ops of all layers of a step share them, so they are made once.
pub const Table = struct {
    n_pairs: u32 = 0,
    base: f32 = 0,
    scale: f32 = 0,
    has_factors: bool = false,
    factors: [params.max_rope_pairs]f32 = undefined,
    hi: [params.max_rope_pairs]f32 = undefined,
    lo: [params.max_rope_pairs]f32 = undefined,

    /// Bring the table up to date for `p`; `factors` points at `n_dims / 2` divisors when the model has them.
    pub fn update(t: *Table, p: backend.RopeParams, factors: ?[*]const f32) void {
        const n_pairs = p.n_dims / 2;
        var stale = t.n_pairs != n_pairs or t.base != p.freq_base or t.scale != p.freq_scale or t.has_factors != (factors != null);
        if (!stale) {
            if (factors) |f| stale = !std.mem.eql(f32, t.factors[0..n_pairs], f[0..n_pairs]);
        }
        if (!stale) return;
        t.n_pairs = n_pairs;
        t.base = p.freq_base;
        t.scale = p.freq_scale;
        t.has_factors = factors != null;
        for (0..n_pairs) |i| {
            const exponent = -2.0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(p.n_dims));
            var freq = std.math.pow(f64, p.freq_base, exponent);
            if (factors) |f| {
                t.factors[i] = f[i];
                freq /= f[i];
            }
            freq *= p.freq_scale;
            const hi: f32 = @floatCast(freq);
            t.hi[i] = hi;
            t.lo[i] = @floatCast(freq - hi);
        }
    }
};

test "the two parts add up to the f64 frequency, far more exactly than an f32 does" {
    var t: Table = .{};
    const p: backend.RopeParams = .{ .n_dims = 64, .style = .neox, .freq_base = 10000, .freq_scale = 0.25 };
    t.update(p, null);
    var worst_split: f64 = 0;
    var worst_single: f64 = 0;
    for (0..32) |i| {
        const want = std.math.pow(f64, 10000, -2.0 * @as(f64, @floatFromInt(i)) / 64) * 0.25;
        const got = @as(f64, t.hi[i]) + t.lo[i];
        worst_split = @max(worst_split, @abs(got - want) / want);
        worst_single = @max(worst_single, @abs(@as(f64, t.hi[i]) - want) / want);
    }
    try std.testing.expect(worst_split < 1e-14);
    try std.testing.expect(worst_single > 1e-9); // the f32 alone is not enough
}

test "the table follows its parameters and the factors" {
    var t: Table = .{};
    var p: backend.RopeParams = .{ .n_dims = 8, .style = .norm, .freq_base = 500000 };
    const factors = [_]f32{ 1, 2, 4, 8 };
    t.update(p, null);
    const plain = t.hi[3];
    t.update(p, &factors);
    try std.testing.expectApproxEqRel(plain / 8, t.hi[3], 1e-6);
    // The same call again keeps the table; other factors change it.
    const same = t.hi[3];
    t.update(p, &factors);
    try std.testing.expectEqual(same, t.hi[3]);
    const other = [_]f32{ 1, 2, 4, 16 };
    t.update(p, &other);
    try std.testing.expectApproxEqRel(plain / 16, t.hi[3], 1e-6);
    p.freq_scale = 0.5;
    t.update(p, &other);
    try std.testing.expectApproxEqRel(plain / 32, t.hi[3], 1e-6);
}
