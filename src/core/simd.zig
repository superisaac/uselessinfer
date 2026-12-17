//! SIMD building blocks shared by the quantization kernels and the CPU backend: what the build target
//! offers, the int8 dot-product primitive and a vectorized `exp`.
//!
//! Kernels are written once and instantiated twice, with `simd = false` (plain loops, the reference) and
//! `simd = true`. `-Dsimd=false` makes both the same code.
const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");

/// SIMD kernels are compiled in (`-Dsimd`, on by default).
pub const enabled = build_options.simd;

/// Lanes of an f32 vector in the SIMD instantiation (4 on NEON).
pub const f32_lanes: comptime_int = std.simd.suggestVectorLength(f32) orelse 4;

/// The CPU has the aarch64 dot-product instructions (`sdot`).
pub const has_dotprod = enabled and builtin.cpu.arch == .aarch64 and builtin.cpu.has(.aarch64, .dotprod);

pub const V16i8 = @Vector(16, i8);
pub const V16u8 = @Vector(16, u8);
pub const V4i32 = @Vector(4, i32);

/// Four lanes, each: the sum of the four products of consecutive i8 pairs, added to `acc` (the semantics of
/// aarch64 `sdot`). The products cannot overflow i32 for any inputs.
pub inline fn sdot(acc: V4i32, a: V16i8, b: V16i8) V4i32 {
    if (comptime has_dotprod) {
        // LLVM does not form `sdot` from the widening multiply of the fallback (Appendix A of the plan).
        var r = acc;
        asm ("sdot %[r].4s, %[a].16b, %[b].16b"
            : [r] "+w" (r),
            : [a] "w" (a),
              [b] "w" (b),
        );
        return r;
    }
    return sdotPortable(acc, a, b);
}

/// What `sdot` computes, in plain vector arithmetic (the fallback on every target without the instruction,
/// and the oracle of its test).
pub inline fn sdotPortable(acc: V4i32, a: V16i8, b: V16i8) V4i32 {
    const wa: @Vector(16, i16) = @intCast(a);
    const wb: @Vector(16, i16) = @intCast(b);
    const p = wa * wb; // |p| <= 16384 fits i16
    const even: @Vector(8, i16) = @shuffle(i16, p, undefined, [8]i32{ 0, 2, 4, 6, 8, 10, 12, 14 });
    const odd: @Vector(8, i16) = @shuffle(i16, p, undefined, [8]i32{ 1, 3, 5, 7, 9, 11, 13, 15 });
    const pairs = @as(@Vector(8, i32), @intCast(even)) + @as(@Vector(8, i32), @intCast(odd));
    const lo: V4i32 = @shuffle(i32, pairs, undefined, [4]i32{ 0, 2, 4, 6 });
    const hi: V4i32 = @shuffle(i32, pairs, undefined, [4]i32{ 1, 3, 5, 7 });
    return acc + lo + hi;
}

/// Sum of the 16 products `a[i] * b[i]` of two blocks of int8 values.
pub inline fn dot16(comptime simd: bool, a: *const [16]i8, b: *const [16]i8) i32 {
    if (comptime !simd) {
        var s: i32 = 0;
        for (a, b) |x, y| s += @as(i32, x) * y;
        return s;
    }
    return @reduce(.Add, sdot(@splat(0), a.*, b.*));
}

/// Sum of the 32 products `a[i] * b[i]` of two blocks of int8 values.
pub inline fn dot32(comptime simd: bool, a: *const [32]i8, b: *const [32]i8) i32 {
    if (comptime !simd) {
        var s: i32 = 0;
        for (a, b) |x, y| s += @as(i32, x) * y;
        return s;
    }
    return @reduce(.Add, sdot(sdot(@splat(0), a[0..16].*, b[0..16].*), a[16..32].*, b[16..32].*));
}

/// exp(x) for a vector, relative error below 3e-7 for |x| < 87; saturates to 0 and +inf outside the f32 range.
/// (`@exp` on a vector lowers to a loop of libm calls.)
pub inline fn expV(comptime n: comptime_int, x: @Vector(n, f32)) @Vector(n, f32) {
    const V = @Vector(n, f32);
    const VI = @Vector(n, i32);
    // exp(x) = 2^k * exp(r), k = round(x / ln 2), |r| <= ln2 / 2; ln 2 is split so that k * ln2_hi is exact.
    const log2e: V = @splat(1.4426950408889634);
    const ln2_hi: V = @splat(0.693359375);
    const ln2_lo: V = @splat(-2.12194440e-4);
    const lo: V = @splat(-87.33654);
    const hi: V = @splat(88.72284);
    const xc = @min(@max(x, lo), hi);
    const k = @round(xc * log2e);
    const r = (xc - k * ln2_hi) - k * ln2_lo;
    // Degree-6 polynomial for exp(r) on [-ln2/2, ln2/2] (Cephes coefficients).
    var p: V = @splat(1.9875691500e-4);
    p = p * r + @as(V, @splat(1.3981999507e-3));
    p = p * r + @as(V, @splat(8.3334519073e-3));
    p = p * r + @as(V, @splat(4.1665795894e-2));
    p = p * r + @as(V, @splat(1.6666665459e-1));
    p = p * r + @as(V, @splat(5.0000001201e-1));
    const e = p * (r * r) + r + @as(V, @splat(1));
    // 2^k by adding k to the exponent field; k is in [-126, 128], so split it in two to reach 2^128.
    const ki: VI = @intFromFloat(k);
    const k1 = ki >> @as(@Vector(n, u5), @splat(1));
    const k2 = ki - k1;
    const bias: VI = @splat(127);
    const s1: V = @bitCast((k1 + bias) << @as(@Vector(n, u5), @splat(23)));
    const s2: V = @bitCast((k2 + bias) << @as(@Vector(n, u5), @splat(23)));
    const y = e * s1 * s2;
    // Inputs below the clamp underflow to (almost) zero; make that exactly zero, keep the infinity above and
    // let NaN through (the clamp above would have turned it into a number).
    const zero: V = @splat(0);
    const inf: V = @splat(std.math.inf(f32));
    var result = @select(f32, x < lo, zero, y);
    result = @select(f32, x > hi, inf, result);
    return @select(f32, x != x, x, result);
}

/// exp(x) of one value: the same arithmetic as `expV` on a one-lane vector, so the scalar kernels and the vector kernels
/// give the same bits, and every build (an executable, a test, another libc) gives the same bits as well. `@exp` calls
/// the libm of the build, and the libraries disagree in the last bit on some inputs.
pub fn expf(x: f32) f32 {
    return expV(1, @Vector(1, f32){x})[0];
}

const testing = std.testing;

test "expf is expV's single-lane result, over the whole range" {
    var worst: f64 = 0;
    var x: f32 = -100;
    while (x <= 100) : (x += 0.0137) {
        const got = expf(x);
        try testing.expectEqual(expV(1, @Vector(1, f32){x})[0], got);
        if (x > -87.3 and x < 88.7) worst = @max(worst, @abs(got - @exp(@as(f64, x))) / @exp(@as(f64, x)));
    }
    try testing.expect(worst < 3e-7);
    try testing.expectEqual(@as(f32, 1), expf(0));
    try testing.expectEqual(@as(f32, 0), expf(-std.math.inf(f32)));
    try testing.expect(std.math.isPositiveInf(expf(std.math.inf(f32))));
    try testing.expect(std.math.isNan(expf(std.math.nan(f32))));
}

test "sdot matches its definition" {
    var prng = std.Random.DefaultPrng.init(7);
    const r = prng.random();
    for (0..2000) |round| {
        var a: [16]i8 = undefined;
        var b: [16]i8 = undefined;
        for (&a, &b) |*x, *y| {
            // Mix random values with the extremes, where the widening matters.
            x.* = if (round % 5 == 0) -128 else r.int(i8);
            y.* = if (round % 7 == 0) -128 else r.int(i8);
        }
        const acc: V4i32 = .{ @as(i32, r.int(i16)), -@as(i32, r.int(i16)), 0, 1 << 20 };
        var want: [4]i32 = acc;
        for (0..4) |lane| for (0..4) |j| {
            want[lane] += @as(i32, a[4 * lane + j]) * b[4 * lane + j];
        };
        const want_v: V4i32 = want;
        try testing.expectEqual(want_v, sdot(acc, a, b));
        try testing.expectEqual(want_v, sdotPortable(acc, a, b));
        const ah: [16]i8 = a;
        const bh: [16]i8 = b;
        try testing.expectEqual(want[0] + want[1] + want[2] + want[3] - (acc[0] + acc[1] + acc[2] + acc[3]), dot16(true, &ah, &bh));
        try testing.expectEqual(dot16(false, &ah, &bh), dot16(true, &ah, &bh));
    }
}

test "dot32 agrees between the scalar and the SIMD instantiation" {
    var prng = std.Random.DefaultPrng.init(8);
    const r = prng.random();
    for (0..500) |_| {
        var a: [32]i8 = undefined;
        var b: [32]i8 = undefined;
        for (&a, &b) |*x, *y| {
            x.* = r.int(i8);
            y.* = r.int(i8);
        }
        var want: i32 = 0;
        for (a, b) |x, y| want += @as(i32, x) * y;
        try testing.expectEqual(want, dot32(false, &a, &b));
        try testing.expectEqual(want, dot32(true, &a, &b));
    }
    const worst: [32]i8 = @splat(-128);
    try testing.expectEqual(@as(i32, 32 * 16384), dot32(true, &worst, &worst));
}

test "expV is accurate over the whole f32 range" {
    var worst: f64 = 0;
    var x: f32 = -100;
    while (x <= 100) : (x += 0.0137) {
        const got = expV(1, @Vector(1, f32){x})[0];
        const want = @exp(@as(f64, x));
        if (x < -87.33654) {
            try testing.expectEqual(@as(f32, 0), got); // the clamp: results below the normal range are flushed
        } else if (x > 88.72284) {
            try testing.expect(std.math.isInf(got));
        } else if (x > 88.7) {
            try testing.expect(got > 3e38); // within a rounding error of the overflow threshold: huge or infinite
        } else {
            worst = @max(worst, @abs(got - want) / want);
        }
    }
    try testing.expect(worst < 3e-7);
    // All lanes of a vector are independent, and the special values behave.
    const v = expV(4, .{ 0, 1, -1, 10 });
    try testing.expectEqual(@as(f32, 1), v[0]);
    try testing.expectApproxEqRel(@as(f32, std.math.e), v[1], 3e-7);
    try testing.expectApproxEqRel(@as(f32, 1.0 / std.math.e), v[2], 3e-7);
    try testing.expectApproxEqRel(@as(f32, 22026.465794806718), v[3], 3e-7);
}
