//! Q8_0: 32 values per block, one f16 scale, signed 8-bit quants: x = d * q. It is also the activation
//! format of the Q8_0 and Q4_0 weights, so it carries the integer dot product and the activation quantizer.
const std = @import("std");
const formats = @import("formats.zig");
const simd = @import("../core/simd.zig");

pub const block_elems = 32;

pub const Block = extern struct {
    d: f16,
    qs: [block_elems]i8,
};

comptime {
    std.debug.assert(@sizeOf(Block) == 34);
}

pub const format: formats.Format = .{
    .dequantRow = dequantRow,
    .dotF32 = dotF32,
    .quantizeRow = Kernels(false).quantizeRow,
    .dot_type = .q8_0,
    .vecDot = .{ .scalar = Kernels(false).vecDot, .simd = Kernels(simd.enabled).vecDot },
    .vecDot4 = .{ .scalar = Kernels(false).vecDot4, .simd = Kernels(simd.enabled).vecDot4 },
    .quantizeAct = .{ .scalar = Kernels(false).quantizeRow, .simd = Kernels(simd.enabled).quantizeRow },
};

pub fn dequantRow(src: [*]const u8, dst: [*]f32, n: usize) void {
    const blocks: [*]const Block = @ptrCast(@alignCast(src));
    for (0..n / block_elems) |b| {
        const d: f32 = blocks[b].d;
        for (0..block_elems) |i| dst[b * block_elems + i] = @as(f32, @floatFromInt(blocks[b].qs[i])) * d;
    }
}

pub fn dotF32(row: [*]const u8, x: [*]const f32, n: usize) f32 {
    const blocks: [*]const Block = @ptrCast(@alignCast(row));
    var sum: f32 = 0;
    for (0..n / block_elems) |b| {
        var acc: f32 = 0;
        for (0..block_elems) |i| acc += @as(f32, @floatFromInt(blocks[b].qs[i])) * x[b * block_elems + i];
        sum += acc * @as(f32, blocks[b].d);
    }
    return sum;
}

/// The integer kernels, with plain loops (`use_simd = false`, the reference) or vectors. The two give
/// the same results bit for bit: the integer block sums are exact, and the float side performs the same
/// operations in the same order.
pub fn Kernels(comptime use_simd: bool) type {
    return struct {
        inline fn addBlock(w: *const Block, a: *const Block, acc: *f32) void {
            const isum = simd.dot32(use_simd, &w.qs, &a.qs);
            acc.* += @as(f32, @floatFromInt(isum)) * (@as(f32, w.d) * @as(f32, a.d));
        }

        /// Dot product of a Q8_0 row with a Q8_0 activation row of `n` elements.
        pub fn vecDot(row: [*]const u8, act: [*]const u8, n: usize) f32 {
            const w: [*]const Block = @ptrCast(@alignCast(row));
            const a: [*]const Block = @ptrCast(@alignCast(act));
            var sum: f32 = 0;
            for (0..n / block_elems) |b| addBlock(&w[b], &a[b], &sum);
            return sum;
        }

        /// Four consecutive weight rows against one activation row, in the same arithmetic order as `vecDot`.
        pub fn vecDot4(rows: [*]const u8, stride: usize, act: [*]const u8, n: usize, out: *[4]f32) void {
            var sums: [4]f32 = @splat(0);
            const a: [*]const Block = @ptrCast(@alignCast(act));
            for (0..n / block_elems) |b| {
                const ab = &a[b];
                inline for (0..4) |r| {
                    const w: [*]const Block = @ptrCast(@alignCast(rows + r * stride));
                    addBlock(&w[b], ab, &sums[r]);
                }
            }
            out.* = sums;
        }

        /// Quantize `n` f32 values: scale = max|x| / 127, round half away from zero. Values that are not
        /// finite cannot be represented; they are clamped instead of invoking undefined behavior.
        pub fn quantizeRow(src: [*]const f32, dst: [*]u8, n: usize) void {
            const blocks: [*]Block = @ptrCast(@alignCast(dst));
            for (0..n / block_elems) |b| quantizeBlock(src + b * block_elems, &blocks[b]);
        }

        fn quantizeBlock(x: [*]const f32, out: *Block) void {
            const V = @Vector(8, f32);
            var amax: f32 = 0;
            if (use_simd) {
                var m: V = @splat(0);
                inline for (0..4) |j| {
                    const v: V = x[8 * j ..][0..8].*;
                    m = @max(m, @abs(v));
                }
                amax = @reduce(.Max, m);
            } else {
                for (0..block_elems) |i| amax = @max(amax, @abs(x[i]));
            }
            const d = amax / 127;
            const id: f32 = if (d != 0) 1 / d else 0;
            out.d = @floatCast(d);
            if (use_simd) {
                const scale: V = @splat(id);
                const lim: V = @splat(127);
                inline for (0..4) |j| {
                    const v: V = x[8 * j ..][0..8].*;
                    const q = @min(@max(@round(v * scale), -lim), lim);
                    const qi: @Vector(8, i32) = @intFromFloat(q);
                    out.qs[8 * j ..][0..8].* = @as(@Vector(8, i8), @intCast(qi));
                }
            } else {
                for (0..block_elems) |i| out.qs[i] = @intFromFloat(@min(@max(@round(x[i] * id), -127), 127));
            }
        }
    };
}

const testing = std.testing;

test "q8_0 quantize/dequantize error stays within a step" {
    var prng = std.Random.DefaultPrng.init(1);
    const r = prng.random();
    var x: [96]f32 = undefined;
    for (&x) |*v| v.* = (r.float(f32) - 0.5) * 8;
    var enc: [3 * 34]u8 align(8) = undefined;
    var y: [96]f32 = undefined;
    format.quantizeRow.?(&x, &enc, 96);
    dequantRow(&enc, &y, 96);
    for (0..3) |b| {
        var amax: f32 = 0;
        for (x[b * 32 ..][0..32]) |v| amax = @max(amax, @abs(v));
        for (0..32) |i| try testing.expect(@abs(x[b * 32 + i] - y[b * 32 + i]) <= amax / 127 * 0.6 + 1e-6); // half a step + the f16 rounding of the scale
    }
}

test "q8_0 dot equals dot of the decoded row" {
    var prng = std.Random.DefaultPrng.init(2);
    const r = prng.random();
    var w: [128]f32 = undefined;
    var x: [128]f32 = undefined;
    for (&w) |*v| v.* = r.floatNorm(f32);
    for (&x) |*v| v.* = r.floatNorm(f32);
    var enc: [4 * 34]u8 align(8) = undefined;
    var dec: [128]f32 = undefined;
    format.quantizeRow.?(&w, &enc, 128);
    dequantRow(&enc, &dec, 128);
    var want: f64 = 0;
    for (dec, x) |a, b| want += @as(f64, a) * b;
    try testing.expectApproxEqAbs(@as(f32, @floatCast(want)), dotF32(&enc, &x, 128), 1e-3);
}

test "q8_0 all-zero block" {
    const x = [_]f32{0} ** 32;
    var enc: [34]u8 align(8) = undefined;
    var y: [32]f32 = undefined;
    format.quantizeRow.?(&x, &enc, 32);
    dequantRow(&enc, &y, 32);
    for (y) |v| try testing.expectEqual(@as(f32, 0), v);
}

test "q8_0 activations that are not finite do not crash the quantizer" {
    var x = [_]f32{1} ** 64;
    x[3] = std.math.nan(f32);
    x[40] = std.math.inf(f32);
    var enc: [2 * 34]u8 align(8) = undefined;
    inline for (.{ false, true }) |use_simd| Kernels(use_simd).quantizeRow(&x, &enc, 64);
}

test "q8_0 integer dot equals the dot of the two decoded rows, and SIMD equals scalar bit for bit" {
    var prng = std.Random.DefaultPrng.init(31);
    const r = prng.random();
    for (0..200) |round| {
        const n: usize = 32 * (1 + round % 40);
        var w: [32 * 40]f32 = undefined;
        var x: [32 * 40]f32 = undefined;
        // Mix scales over several orders of magnitude, and include blocks of zeros.
        for (0..40) |b| {
            const sw: f32 = std.math.pow(f32, 10, r.float(f32) * 6 - 3);
            const sx: f32 = std.math.pow(f32, 10, r.float(f32) * 6 - 3);
            for (0..32) |i| {
                w[b * 32 + i] = if (round % 9 == 0 and b % 3 == 0) 0 else r.floatNorm(f32) * sw;
                x[b * 32 + i] = r.floatNorm(f32) * sx;
            }
        }
        var wq: [40 * 34]u8 align(8) = undefined;
        var xq: [40 * 34]u8 align(8) = undefined;
        format.quantizeRow.?(&w, &wq, n);
        Kernels(true).quantizeRow(&x, &xq, n);
        var wd: [32 * 40]f32 = undefined;
        var xd: [32 * 40]f32 = undefined;
        dequantRow(&wq, &wd, n);
        dequantRow(&xq, &xd, n);
        var want: f64 = 0;
        for (0..n) |i| want += @as(f64, wd[i]) * xd[i];
        const scalar = Kernels(false).vecDot(&wq, &xq, n);
        const fast = Kernels(true).vecDot(&wq, &xq, n);
        try testing.expectEqual(@as(u32, @bitCast(scalar)), @as(u32, @bitCast(fast)));
        const tol = 1e-5 * @max(1.0, @abs(want)) + 1e-30;
        try testing.expect(@abs(@as(f64, scalar) - want) <= tol);
    }
}

test "the SIMD activation quantizer produces the bytes of the scalar one" {
    var prng = std.Random.DefaultPrng.init(32);
    const r = prng.random();
    for (0..300) |_| {
        var x: [32 * 8]f32 = undefined;
        const scale: f32 = std.math.pow(f32, 10, r.float(f32) * 8 - 4);
        for (&x) |*v| v.* = r.floatNorm(f32) * scale;
        // Exact ties and exact multiples of the step, where rounding modes would differ.
        x[5] = 0.5 * scale;
        x[6] = -1.5 * scale;
        var a: [8 * 34]u8 align(8) = undefined;
        var b: [8 * 34]u8 align(8) = undefined;
        Kernels(false).quantizeRow(&x, &a, x.len);
        Kernels(true).quantizeRow(&x, &b, x.len);
        try testing.expectEqualSlices(u8, &a, &b);
    }
}
