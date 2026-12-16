//! Q4_0: 32 values per block, one f16 scale, 4-bit quants: x = d * (q - 8).
//! Byte j of `qs` holds element j in its low nibble and element j + 16 in its high nibble.
const std = @import("std");
const formats = @import("formats.zig");

pub const block_elems = 32;

pub const Block = extern struct {
    d: f16,
    qs: [block_elems / 2]u8,
};

comptime {
    std.debug.assert(@sizeOf(Block) == 18);
}

pub const format: formats.Format = .{ .dequantRow = dequantRow, .dotF32 = dotF32, .quantizeRow = null };

pub fn dequantRow(src: [*]const u8, dst: [*]f32, n: usize) void {
    const blocks: [*]const Block = @ptrCast(@alignCast(src));
    for (0..n / block_elems) |b| {
        const d: f32 = blocks[b].d;
        const y = dst + b * block_elems;
        for (0..block_elems / 2) |j| {
            const byte = blocks[b].qs[j];
            y[j] = @as(f32, @floatFromInt(@as(i32, byte & 0x0F) - 8)) * d;
            y[j + block_elems / 2] = @as(f32, @floatFromInt(@as(i32, byte >> 4) - 8)) * d;
        }
    }
}

pub fn dotF32(row: [*]const u8, x: [*]const f32, n: usize) f32 {
    const blocks: [*]const Block = @ptrCast(@alignCast(row));
    var sum: f32 = 0;
    for (0..n / block_elems) |b| {
        const xs = x + b * block_elems;
        var acc: f32 = 0;
        for (0..block_elems / 2) |j| {
            const byte = blocks[b].qs[j];
            acc += @as(f32, @floatFromInt(@as(i32, byte & 0x0F) - 8)) * xs[j];
            acc += @as(f32, @floatFromInt(@as(i32, byte >> 4) - 8)) * xs[j + block_elems / 2];
        }
        sum += acc * @as(f32, blocks[b].d);
    }
    return sum;
}

test "q4_0 decodes a hand-made block" {
    var blk: Block = .{ .d = 0.5, .qs = undefined };
    for (&blk.qs, 0..) |*q, j| q.* = @intCast((j & 0x0F) | (((15 - j) & 0x0F) << 4));
    var y: [32]f32 = undefined;
    dequantRow(@ptrCast(&blk), &y, 32);
    for (0..16) |j| {
        try std.testing.expectEqual((@as(f32, @floatFromInt(j)) - 8) * 0.5, y[j]);
        try std.testing.expectEqual((@as(f32, @floatFromInt(15 - j)) - 8) * 0.5, y[j + 16]);
    }
}

test "q4_0 dot equals dot of the decoded row" {
    var prng = std.Random.DefaultPrng.init(3);
    const r = prng.random();
    var enc: [2 * 18]u8 align(8) = undefined;
    r.bytes(&enc);
    const blocks: [*]Block = @ptrCast(&enc);
    blocks[0].d = 0.03;
    blocks[1].d = -0.07;
    var x: [64]f32 = undefined;
    for (&x) |*v| v.* = r.floatNorm(f32);
    var dec: [64]f32 = undefined;
    dequantRow(&enc, &dec, 64);
    var want: f64 = 0;
    for (dec, x) |a, b| want += @as(f64, a) * b;
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(want)), dotF32(&enc, &x, 64), 1e-3);
}
