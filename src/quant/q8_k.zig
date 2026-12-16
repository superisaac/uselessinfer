//! Q8_K: an activation-only format for the K-quant weights. 256 values per block in 16 groups of 16, an f32
//! scale and the partial sums of every group (`bsums`); the K-quant dot products use those sums for the
//! `min`-offset terms of the 4-bit and 5-bit weights.
//!
//! The scaling follows llama.cpp's `quantize_row_q8_K_ref`: the signed element with the largest magnitude
//! (`max`) is mapped to -128 and the scale is `d = -max / 128` (so `d` may be negative), which keeps one
//! extreme exactly representable. An all-zero block has `d = 0` and zero quants.
const std = @import("std");
const formats = @import("formats.zig");
const simd = @import("../core/simd.zig");

pub const block_elems = 256;

pub const Block = extern struct {
    d: f32,
    qs: [block_elems]i8,
    bsums: [block_elems / 16]i16,
};

comptime {
    std.debug.assert(@sizeOf(Block) == 292);
    std.debug.assert(@alignOf(Block) == 4);
}

pub const format: formats.Format = .{
    .dequantRow = dequantRow,
    .dotF32 = dotF32,
    .quantizeRow = Kernels(false).quantizeRow,
    .quantizeAct = .{ .scalar = Kernels(false).quantizeRow, .simd = Kernels(simd.enabled).quantizeRow },
};

pub fn dequantRow(src: [*]const u8, dst: [*]f32, n: usize) void {
    const blocks: [*]const Block = @ptrCast(@alignCast(src));
    for (0..n / block_elems) |b| {
        const d = blocks[b].d;
        for (0..block_elems) |i| dst[b * block_elems + i] = d * @as(f32, @floatFromInt(blocks[b].qs[i]));
    }
}

pub fn dotF32(row: [*]const u8, x: [*]const f32, n: usize) f32 {
    const blocks: [*]const Block = @ptrCast(@alignCast(row));
    var sum: f32 = 0;
    for (0..n / block_elems) |b| {
        var acc: f32 = 0;
        for (0..block_elems) |i| acc += @as(f32, @floatFromInt(blocks[b].qs[i])) * x[b * block_elems + i];
        sum += acc * blocks[b].d;
    }
    return sum;
}

pub fn Kernels(comptime use_simd: bool) type {
    return struct {
        /// Quantize `n` f32 values into Q8_K blocks. Both instantiations produce the same bytes: the maximum is
        /// found with the same tie rule on the signed value, and every quant is rounded and clamped independently.
        pub fn quantizeRow(src: [*]const f32, dst: [*]u8, n: usize) void {
            const blocks: [*]Block = @ptrCast(@alignCast(dst));
            for (0..n / block_elems) |b| quantizeBlock(src + b * block_elems, &blocks[b]);
        }

        fn quantizeBlock(x: [*]const f32, out: *Block) void {
            var amax: f32 = 0;
            var max: f32 = 0;
            for (0..block_elems) |i| {
                const v = x[i];
                const a = @abs(v);
                if (amax < a) {
                    amax = a;
                    max = v;
                }
            }
            const iscale: f32 = if (max != 0) -128 / max else 0;
            out.d = if (iscale != 0) 1 / iscale else 0;
            if (use_simd) {
                const V = @Vector(8, f32);
                const VI = @Vector(8, i32);
                const sc: V = @splat(iscale);
                const lo: V = @splat(-128);
                const hi: V = @splat(127);
                for (0..block_elems / 8) |k| {
                    const v: V = x[k * 8 ..][0..8].*;
                    const q = @min(@max(@round(v * sc), lo), hi);
                    const qi: VI = @intFromFloat(q);
                    out.qs[k * 8 ..][0..8].* = @as(@Vector(8, i8), @intCast(qi));
                }
            } else {
                for (0..block_elems) |i| {
                    const q = @min(@max(@round(x[i] * iscale), -128), 127);
                    out.qs[i] = @intFromFloat(q);
                }
            }
            for (0..block_elems / 16) |g| {
                var s: i32 = 0;
                for (0..16) |i| s += out.qs[g * 16 + i];
                out.bsums[g] = @intCast(s);
            }
        }
    };
}

const testing = std.testing;

test "q8_k quantize/dequantize error and bsums" {
    var prng = std.Random.DefaultPrng.init(41);
    const r = prng.random();
    var x: [512]f32 = undefined;
    for (&x) |*v| v.* = r.floatNorm(f32) * 3;
    var enc: [2 * 292]u8 align(8) = undefined;
    const blocks: [*]Block = @ptrCast(&enc);
    format.quantizeRow.?(&x, &enc, 512);
    var y: [512]f32 = undefined;
    dequantRow(&enc, &y, 512);
    for (0..2) |b| {
        var amax: f32 = 0;
        var max: f32 = 0;
        for (x[b * 256 ..][0..256]) |v| {
            if (amax < @abs(v)) {
                amax = @abs(v);
                max = v;
            }
        }
        // The largest-magnitude value is mapped to -128 (or 127 if its sign lands on the other side).
        const qmax = blocks[b].qs[
            (for (x[b * 256 ..][0..256], 0..) |v, i| {
                if (v == max) break i;
            } else 0)
        ];
        try testing.expect(qmax == -128 or qmax == 127);
        const step = amax / 128;
        for (0..256) |i| try testing.expect(@abs(x[b * 256 + i] - y[b * 256 + i]) <= step * 0.6 + 1e-5 * amax);
        for (0..16) |g| {
            var sum: i32 = 0;
            for (blocks[b].qs[g * 16 ..][0..16]) |q| sum += q;
            try testing.expectEqual(@as(i16, @intCast(sum)), blocks[b].bsums[g]);
        }
    }
}

test "q8_k all-zero block and SIMD/scalar identical bytes" {
    var zeros: [256]f32 = @splat(0);
    var enc: [292]u8 align(8) = undefined;
    format.quantizeRow.?(&zeros, &enc, 256);
    const b: *const Block = @ptrCast(&enc);
    try testing.expectEqual(@as(f32, 0), b.d);
    for (b.qs) |q| try testing.expectEqual(@as(i8, 0), q);
    for (b.bsums) |s| try testing.expectEqual(@as(i16, 0), s);

    var prng = std.Random.DefaultPrng.init(42);
    const r = prng.random();
    for (0..100) |_| {
        var x: [512]f32 = undefined;
        for (&x) |*v| v.* = r.floatNorm(f32) * std.math.pow(f32, 10, r.float(f32) * 6 - 3);
        // A pair of values with equal magnitude and opposite signs exercises the tie rule.
        x[7] = 2.5;
        x[8] = -2.5;
        var a: [2 * 292]u8 align(8) = undefined;
        var c: [2 * 292]u8 align(8) = undefined;
        Kernels(false).quantizeRow(&x, &a, 512);
        Kernels(true).quantizeRow(&x, &c, 512);
        try testing.expectEqualSlices(u8, &a, &c);
    }
}
