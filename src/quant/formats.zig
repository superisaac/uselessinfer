//! Quantization formats (the `Quant` seam). Each format provides row dequantization and a dot
//! product against an f32 vector; formats that can be produced from f32 also provide an encoder.
//! Adding a format = one file with its block layout + one arm in `get`.
const std = @import("std");
const DType = @import("../core/dtype.zig").DType;

pub const q8_0 = @import("q8_0.zig");
pub const q4_0 = @import("q4_0.zig");
pub const q6_k = @import("q6_k.zig");

pub const Format = struct {
    /// Decode `n` elements of one row (`n` is a multiple of the block size).
    dequantRow: *const fn (src: [*]const u8, dst: [*]f32, n: usize) void,
    /// Dot product of one encoded row with an f32 vector of `n` elements.
    dotF32: *const fn (row: [*]const u8, x: [*]const f32, n: usize) f32,
    /// Encode `n` f32 values into a row; null for formats we only read.
    quantizeRow: ?*const fn (src: [*]const f32, dst: [*]u8, n: usize) void,
};

/// The format of a numeric tensor type. `i32` holds indices and has no format.
pub fn get(dtype: DType) Format {
    return switch (dtype) {
        .f32 => Plain(f32).format,
        .f16 => Plain(f16).format,
        .bf16 => Plain(BF16).format,
        .q8_0 => q8_0.format,
        .q4_0 => q4_0.format,
        .q6_k => q6_k.format,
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
        const format: Format = .{ .dequantRow = dequantRow, .dotF32 = dotF32, .quantizeRow = quantizeRow };

        fn load(p: [*]const T, i: usize) f32 {
            return if (T == BF16) p[i].toF32() else p[i];
        }

        fn dequantRow(src: [*]const u8, dst: [*]f32, n: usize) void {
            const p: [*]const T = @ptrCast(@alignCast(src));
            for (0..n) |i| dst[i] = load(p, i);
        }

        fn dotF32(row: [*]const u8, x: [*]const f32, n: usize) f32 {
            const p: [*]const T = @ptrCast(@alignCast(row));
            var acc: f32 = 0;
            for (0..n) |i| acc += load(p, i) * x[i];
            return acc;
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
    _ = q6_k;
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
    }
}
