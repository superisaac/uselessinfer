//! Q8_0: 32 values per block, one f16 scale, signed 8-bit quants: x = d * q.
const std = @import("std");
const formats = @import("formats.zig");

pub const block_elems = 32;

pub const Block = extern struct {
    d: f16,
    qs: [block_elems]i8,
};

comptime {
    std.debug.assert(@sizeOf(Block) == 34);
}

pub const format: formats.Format = .{ .dequantRow = dequantRow, .dotF32 = dotF32, .quantizeRow = quantizeRow };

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

/// Reference quantizer: scale = max|x| / 127, round half away from zero.
pub fn quantizeRow(src: [*]const f32, dst: [*]u8, n: usize) void {
    const blocks: [*]Block = @ptrCast(@alignCast(dst));
    for (0..n / block_elems) |b| {
        const x = src + b * block_elems;
        var amax: f32 = 0;
        for (0..block_elems) |i| amax = @max(amax, @abs(x[i]));
        const d = amax / 127;
        const id: f32 = if (d != 0) 1 / d else 0;
        blocks[b].d = @floatCast(d);
        for (0..block_elems) |i| blocks[b].qs[i] = @intFromFloat(@round(x[i] * id));
    }
}

test "q8_0 quantize/dequantize error stays within a step" {
    var prng = std.Random.DefaultPrng.init(1);
    const r = prng.random();
    var x: [96]f32 = undefined;
    for (&x) |*v| v.* = (r.float(f32) - 0.5) * 8;
    var enc: [3 * 34]u8 align(8) = undefined;
    var y: [96]f32 = undefined;
    quantizeRow(&x, &enc, 96);
    dequantRow(&enc, &y, 96);
    for (0..3) |b| {
        var amax: f32 = 0;
        for (x[b * 32 ..][0..32]) |v| amax = @max(amax, @abs(v));
        for (0..32) |i| try std.testing.expect(@abs(x[b * 32 + i] - y[b * 32 + i]) <= amax / 127 * 0.6 + 1e-6); // half a step + the f16 rounding of the scale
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
    quantizeRow(&w, &enc, 128);
    dequantRow(&enc, &dec, 128);
    var want: f64 = 0;
    for (dec, x) |a, b| want += @as(f64, a) * b;
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(want)), dotF32(&enc, &x, 128), 1e-3);
}

test "q8_0 all-zero block" {
    const x = [_]f32{0} ** 32;
    var enc: [34]u8 align(8) = undefined;
    var y: [32]f32 = undefined;
    quantizeRow(&x, &enc, 32);
    dequantRow(&enc, &y, 32);
    for (y) |v| try std.testing.expectEqual(@as(f32, 0), v);
}
