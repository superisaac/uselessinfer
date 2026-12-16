//! Q6_K: 256 values per block in 16 groups of 16, 6-bit quants with int8 group scales and one
//! f16 super-scale: x = d * scale[g] * (q - 32). The low 4 bits of each quant live in `ql`, the
//! high 2 bits in `qh`; the block is processed as two halves of 128 values.
const std = @import("std");
const formats = @import("formats.zig");

pub const block_elems = 256;

pub const Block = extern struct {
    ql: [128]u8,
    qh: [64]u8,
    scales: [16]i8,
    d: f16,
};

comptime {
    std.debug.assert(@sizeOf(Block) == 210);
}

pub const format: formats.Format = .{ .dequantRow = dequantRow, .dotF32 = dotF32, .quantizeRow = null };

fn dequantBlock(b: *const Block, y: *[block_elems]f32) void {
    const d: f32 = b.d;
    for (0..2) |half| {
        const ql = b.ql[half * 64 ..];
        const qh = b.qh[half * 32 ..];
        const sc = b.scales[half * 8 ..];
        const out = y[half * 128 ..];
        for (0..32) |l| {
            const g = l / 16;
            const q1 = @as(i32, (ql[l] & 0x0F) | ((qh[l] & 3) << 4)) - 32;
            const q2 = @as(i32, (ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const q3 = @as(i32, (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const q4 = @as(i32, (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            out[l] = d * @as(f32, @floatFromInt(sc[g])) * @as(f32, @floatFromInt(q1));
            out[l + 32] = d * @as(f32, @floatFromInt(sc[g + 2])) * @as(f32, @floatFromInt(q2));
            out[l + 64] = d * @as(f32, @floatFromInt(sc[g + 4])) * @as(f32, @floatFromInt(q3));
            out[l + 96] = d * @as(f32, @floatFromInt(sc[g + 6])) * @as(f32, @floatFromInt(q4));
        }
    }
}

pub fn dequantRow(src: [*]const u8, dst: [*]f32, n: usize) void {
    const blocks: [*]const Block = @ptrCast(@alignCast(src));
    for (0..n / block_elems) |b| dequantBlock(&blocks[b], dst[b * block_elems ..][0..block_elems]);
}

pub fn dotF32(row: [*]const u8, x: [*]const f32, n: usize) f32 {
    const blocks: [*]const Block = @ptrCast(@alignCast(row));
    var tmp: [block_elems]f32 = undefined;
    var sum: f32 = 0;
    for (0..n / block_elems) |b| {
        dequantBlock(&blocks[b], &tmp);
        var acc: f32 = 0;
        for (0..block_elems) |i| acc += tmp[i] * x[b * block_elems + i];
        sum += acc;
    }
    return sum;
}

/// Element `e` of a block, written as a direct formula instead of the loop above (test oracle).
fn element(b: *const Block, e: usize) f32 {
    const half = e / 128;
    const quad = (e % 128) / 32;
    const l = e % 32;
    const byte = b.ql[half * 64 + (quad & 1) * 32 + l];
    const low: u8 = if (quad < 2) byte & 0x0F else byte >> 4;
    const high: u8 = (b.qh[half * 32 + l] >> @intCast(quad * 2)) & 3;
    const q = @as(i32, low | (high << 4)) - 32;
    const scale = b.scales[half * 8 + l / 16 + quad * 2];
    return @as(f32, b.d) * @as(f32, @floatFromInt(scale)) * @as(f32, @floatFromInt(q));
}

test "q6_k decoding matches the closed-form layout" {
    var prng = std.Random.DefaultPrng.init(4);
    const r = prng.random();
    var enc: [2 * 210]u8 align(8) = undefined;
    r.bytes(&enc);
    const blocks: [*]Block = @ptrCast(&enc);
    blocks[0].d = 0.01;
    blocks[1].d = 0.002;
    var y: [512]f32 = undefined;
    dequantRow(&enc, &y, 512);
    for (0..2) |b| for (0..256) |e| try std.testing.expectEqual(element(&blocks[b], e), y[b * 256 + e]);
}

test "q6_k dot equals dot of the decoded row" {
    var prng = std.Random.DefaultPrng.init(5);
    const r = prng.random();
    var enc: [210]u8 align(8) = undefined;
    r.bytes(&enc);
    @as(*Block, @ptrCast(&enc)).d = 0.004;
    var x: [256]f32 = undefined;
    for (&x) |*v| v.* = r.floatNorm(f32);
    var dec: [256]f32 = undefined;
    dequantRow(&enc, &dec, 256);
    var want: f64 = 0;
    for (dec, x) |a, b| want += @as(f64, a) * b;
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(want)), dotF32(&enc, &x, 256), 1e-2);
}
