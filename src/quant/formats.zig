//! Quantization formats (the `Quant` seam). Each format provides row dequantization and a dot
//! product against an f32 vector; formats that can be produced from f32 also provide an encoder, and the
//! quantized weight formats provide integer dot products against activations quantized to their `dot_type`.
//! Adding a format = one file with its block layout + one arm in `get`.
const std = @import("std");
const DType = @import("../core/dtype.zig").DType;
const simd = @import("../core/simd.zig");

pub const q8_0 = @import("q8_0.zig");
pub const q4_0 = @import("q4_0.zig");
pub const q4_k = @import("q4_k.zig");
pub const q5_k = @import("q5_k.zig");
pub const q6_k = @import("q6_k.zig");
pub const q8_k = @import("q8_k.zig");

pub const DotF32Fn = *const fn (row: [*]const u8, x: [*]const f32, n: usize) f32;
pub const VecDotFn = *const fn (row: [*]const u8, act: [*]const u8, n: usize) f32;
/// Four consecutive weight rows (`stride` bytes apart) against one activation row.
pub const VecDot4Fn = *const fn (rows: [*]const u8, stride: usize, act: [*]const u8, n: usize, out: *[4]f32) void;
pub const EncodeFn = *const fn (src: [*]const f32, dst: [*]u8, n: usize) void;

/// A kernel in its scalar (reference) and its SIMD instantiation. With `-Dsimd=false` both are the same function.
pub fn Pair(comptime F: type) type {
    return struct {
        scalar: F,
        simd: F,

        pub fn pick(p: @This(), use_simd: bool) F {
            return if (use_simd) p.simd else p.scalar;
        }
    };
}

pub const Format = struct {
    /// Decode `n` elements of one row (`n` is a multiple of the block size).
    dequantRow: *const fn (src: [*]const u8, dst: [*]f32, n: usize) void,
    /// Dot product of one encoded row with an f32 vector of `n` elements (the scalar reference).
    dotF32: DotF32Fn,
    /// Encode `n` f32 values into a row (the scalar reference); null for formats we only read.
    quantizeRow: ?EncodeFn,

    /// A faster `dotF32` for the formats that have one.
    dotF32Simd: ?DotF32Fn = null,
    /// The format the activations are quantized to for an integer dot product with this one (llama.cpp's
    /// `vec_dot_type`); null when the activations stay f32.
    dot_type: ?DType = null,
    /// Dot product of one row of this format with one row of `dot_type`, in integers per block.
    vecDot: ?Pair(VecDotFn) = null,
    /// Four rows at once; null for formats without an integer kernel.
    vecDot4: ?Pair(VecDot4Fn) = null,
    /// Activation quantizer; set on the formats that serve as a `dot_type`.
    quantizeAct: ?Pair(EncodeFn) = null,

    /// `dotF32` for the chosen instantiation.
    pub fn dotF32Fn(f: Format, use_simd: bool) DotF32Fn {
        return if (use_simd) f.dotF32Simd orelse f.dotF32 else f.dotF32;
    }
};

/// The format of a numeric tensor type. `i32` holds indices and has no format.
pub fn get(dtype: DType) Format {
    return switch (dtype) {
        .f32 => Plain(f32).format,
        .f16 => Plain(f16).format,
        .bf16 => Plain(BF16).format,
        .q8_0 => q8_0.format,
        .q4_0 => q4_0.format,
        .q4_k => q4_k.format,
        .q5_k => q5_k.format,
        .q6_k => q6_k.format,
        .q8_k => q8_k.format,
        .i32 => unreachable,
    };
}

/// bfloat16 stored as the top half of an f32.
pub const BF16 = enum(u16) {
    _,

    pub fn toF32(b: BF16) f32 {
        return @bitCast(@as(u32, @intFromEnum(b)) << 16);
    }

    /// Round to nearest even.
    pub fn fromF32(x: f32) BF16 {
        if (std.math.isNan(x)) return @enumFromInt(0x7FC0);
        const bits: u32 = @bitCast(x);
        const rounded = bits +% (0x7FFF + ((bits >> 16) & 1));
        return @enumFromInt(@as(u16, @truncate(rounded >> 16)));
    }
};

fn Plain(comptime T: type) type {
    return struct {
        const format: Format = .{
            .dequantRow = dequantRow,
            .dotF32 = Dot(false).dotF32,
            .quantizeRow = quantizeRow,
            .dotF32Simd = Dot(simd.enabled).dotF32,
        };

        fn load(p: [*]const T, i: usize) f32 {
            return if (T == BF16) p[i].toF32() else p[i];
        }

        fn dequantRow(src: [*]const u8, dst: [*]f32, n: usize) void {
            const p: [*]const T = @ptrCast(@alignCast(src));
            for (0..n) |i| dst[i] = load(p, i);
        }

        fn Dot(comptime use_simd: bool) type {
            return struct {
                const L = if (use_simd) simd.f32_lanes else 1;
                const V = @Vector(L, f32);

                /// `L` consecutive elements starting at `i`, as f32.
                inline fn loadV(p: [*]const T, i: usize) V {
                    return switch (T) {
                        f32 => p[i..][0..L].*,
                        f16 => @floatCast(@as(@Vector(L, f16), p[i..][0..L].*)),
                        BF16 => blk: {
                            const raw: *const [L]u16 = @ptrCast(p + i);
                            const wide: @Vector(L, u32) = @as(@Vector(L, u16), raw.*);
                            break :blk @bitCast(wide << @as(@Vector(L, u5), @splat(16)));
                        },
                        else => unreachable,
                    };
                }

                fn dotF32(row: [*]const u8, x: [*]const f32, n: usize) f32 {
                    const p: [*]const T = @ptrCast(@alignCast(row));
                    var acc: f32 = 0;
                    var i: usize = 0;
                    if (use_simd) {
                        // Four accumulators hide the latency of the fused multiply-add.
                        var a: [4]V = .{ @splat(0), @splat(0), @splat(0), @splat(0) };
                        while (i + 4 * L <= n) : (i += 4 * L) {
                            inline for (0..4) |u| {
                                const xv: V = x[i + u * L ..][0..L].*;
                                a[u] = @mulAdd(V, loadV(p, i + u * L), xv, a[u]);
                            }
                        }
                        var tail: V = (a[0] + a[1]) + (a[2] + a[3]);
                        while (i + L <= n) : (i += L) {
                            const xv: V = x[i..][0..L].*;
                            tail = @mulAdd(V, loadV(p, i), xv, tail);
                        }
                        acc = @reduce(.Add, tail);
                    }
                    while (i < n) : (i += 1) acc += load(p, i) * x[i];
                    return acc;
                }
            };
        }

        fn quantizeRow(src: [*]const f32, dst: [*]u8, n: usize) void {
            const p: [*]T = @ptrCast(@alignCast(dst));
            for (0..n) |i| p[i] = if (T == BF16) BF16.fromF32(src[i]) else @floatCast(src[i]);
        }
    };
}

test {
    _ = q8_0;
    _ = q4_0;
    _ = q4_k;
    _ = q5_k;
    _ = q6_k;
    _ = q8_k;
}

test "bf16 rounds to nearest even" {
    try std.testing.expectEqual(@as(f32, 1.0), BF16.fromF32(1.0).toF32());
    try std.testing.expectEqual(@as(f32, 1.0), BF16.fromF32(1.0 + 1.0 / 256.0).toF32()); // tie rounds to even (down)
    try std.testing.expectEqual(@as(f32, 1.015625), BF16.fromF32(1.0 + 3.0 / 256.0).toF32()); // tie rounds to even (up)
    try std.testing.expectEqual(@as(f32, 1.0078125), BF16.fromF32(1.0 + 1.2 / 128.0).toF32()); // not a tie
    try std.testing.expect(std.math.isNan(BF16.fromF32(std.math.nan(f32)).toF32()));
}

test "plain formats round trip" {
    var src: [40]f32 = undefined;
    for (&src, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.25 - 3;
    inline for (.{ DType.f32, DType.f16, DType.bf16 }) |dt| {
        const fmt = get(dt);
        var enc: [40 * 4]u8 align(8) = undefined;
        var out: [40]f32 = undefined;
        fmt.quantizeRow.?(&src, &enc, 40);
        fmt.dequantRow(&enc, &out, 40);
        for (src, out) |a, b| try std.testing.expectApproxEqAbs(a, b, 0.02);
        var expect: f32 = 0;
        for (out, src) |a, b| expect += a * b;
        try std.testing.expectApproxEqAbs(expect, fmt.dotF32(&enc, &src, 40), 1e-3);
        try std.testing.expectApproxEqAbs(expect, fmt.dotF32Fn(true)(&enc, &src, 40), 1e-3);
    }
}

test "the SIMD float dot agrees with the scalar one for every length" {
    var prng = std.Random.DefaultPrng.init(21);
    const r = prng.random();
    var src: [300]f32 = undefined;
    var x: [300]f32 = undefined;
    for (&src) |*v| v.* = r.floatNorm(f32);
    for (&x) |*v| v.* = r.floatNorm(f32);
    inline for (.{ DType.f32, DType.f16, DType.bf16 }) |dt| {
        const fmt = get(dt);
        var enc: [300 * 4]u8 align(8) = undefined;
        fmt.quantizeRow.?(&src, &enc, 300);
        for (0..300) |n| {
            var want: f64 = 0;
            var dec: [300]f32 = undefined;
            fmt.dequantRow(&enc, &dec, n);
            for (0..n) |i| want += @as(f64, dec[i]) * x[i];
            const got = fmt.dotF32Fn(true)(&enc, &x, n);
            try std.testing.expectApproxEqAbs(@as(f32, @floatCast(want)), got, 1e-4);
        }
    }
}
