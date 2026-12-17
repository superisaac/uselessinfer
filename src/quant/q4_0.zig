//! Q4_0: 32 values per block, one f16 scale, 4-bit quants: x = d * (q - 8).
//! Byte j of `qs` holds element j in its low nibble and element j + 16 in its high nibble.
const std = @import("std");
const formats = @import("formats.zig");
const simd = @import("../core/simd.zig");

pub const block_elems = 32;

pub const Block = extern struct {
    d: f16,
    qs: [block_elems / 2]u8,
};

comptime {
    std.debug.assert(@sizeOf(Block) == 18);
}

pub const format: formats.Format = .{
    .dequantRow = dequantRow,
    .dotF32 = dotF32,
    .quantizeRow = quantizeRow,
    .dot_type = .q8_0,
    .vecDot = .{ .scalar = Kernels(false).vecDot, .simd = Kernels(simd.enabled).vecDot },
    .vecDot4 = .{ .scalar = Kernels(false).vecDot4, .simd = Kernels(simd.enabled).vecDot4 },
};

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

/// Encode `n` f32 values (a multiple of 32), the format of a quantized KV cache. The scale is `max / -8` where
/// `max` is the element of largest magnitude *with its sign*, so that element lands exactly on the quant 0 (-8) and
/// the 16 quants cover the range; the opposite end saturates at 15 (error up to one step, as in llama.cpp). Values
/// that are not finite are clamped instead of invoking undefined behavior.
pub fn quantizeRow(src: [*]const f32, dst: [*]u8, n: usize) void {
    const blocks: [*]Block = @ptrCast(@alignCast(dst));
    for (0..n / block_elems) |b| {
        const x = src + b * block_elems;
        var amax: f32 = 0;
        var max: f32 = 0;
        for (0..block_elems) |i| {
            if (amax < @abs(x[i])) {
                amax = @abs(x[i]);
                max = x[i];
            }
        }
        const d = max / -8;
        const id: f32 = if (d != 0) 1 / d else 0;
        blocks[b].d = @floatCast(d);
        for (0..block_elems / 2) |j| {
            blocks[b].qs[j] = quant(x[j] * id) | (quant(x[j + block_elems / 2] * id) << 4);
        }
    }
}

/// The quant of a scaled value: `trunc(v + 8.5)` limited to 0 ..= 15.
fn quant(v: f32) u8 {
    return @intFromFloat(@min(@max(v + 8.5, 0), 15));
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

test "q4_0 encodes values on the grid exactly" {
    // x = d * (q - 8) with d = 0.5; the element -4 (quant 0) has the largest magnitude, so the encoder picks d = 0.5.
    var x: [32]f32 = undefined;
    for (0..16) |j| {
        x[j] = (@as(f32, @floatFromInt(j)) - 8) * 0.5;
        x[j + 16] = (@as(f32, @floatFromInt(15 - j)) - 8) * 0.5;
    }
    var enc: [18]u8 align(8) = undefined;
    quantizeRow(&x, &enc, 32);
    const blk: *const Block = @ptrCast(&enc);
    try std.testing.expectEqual(@as(f16, 0.5), blk.d);
    for (0..16) |j| try std.testing.expectEqual(@as(u8, @intCast(j | ((15 - j) << 4))), blk.qs[j]);
    var y: [32]f32 = undefined;
    dequantRow(&enc, &y, 32);
    try std.testing.expectEqualSlices(f32, &x, &y);
}

test "q4_0 encoder error is at most one step, zeros and non-finite values are safe" {
    var prng = std.Random.DefaultPrng.init(8);
    const r = prng.random();
    var x: [96]f32 = undefined;
    var enc: [3 * 18]u8 align(8) = undefined;
    var y: [96]f32 = undefined;
    for (0..50) |_| {
        const scale = std.math.pow(f32, 10, r.float(f32) * 4 - 2);
        for (&x) |*v| v.* = r.floatNorm(f32) * scale;
        quantizeRow(&x, &enc, 96);
        dequantRow(&enc, &y, 96);
        const blocks: [*]const Block = @ptrCast(&enc);
        for (0..3) |b| {
            const d = @abs(@as(f32, blocks[b].d));
            // The largest element lands on the grid; the opposite end saturates one step short.
            for (x[b * 32 ..][0..32], y[b * 32 ..][0..32]) |a, c| try std.testing.expect(@abs(a - c) <= 1.01 * d);
        }
    }
    @memset(&x, 0);
    quantizeRow(&x, &enc, 96);
    dequantRow(&enc, &y, 96);
    for (y) |v| try std.testing.expectEqual(@as(f32, 0), v);
    x[3] = std.math.nan(f32);
    x[40] = std.math.inf(f32);
    quantizeRow(&x, &enc, 96); // must not trap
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

/// Integer kernels against Q8_0 activations: `x = d * (q - 8)`.
pub fn Kernels(comptime use_simd: bool) type {
    return struct {
        inline fn isumBlock(w: *const Block, a_qs: *const [32]i8) i32 {
            if (!use_simd) {
                var s: i32 = 0;
                for (0..16) |j| {
                    const b = w.qs[j];
                    s += (@as(i32, b & 0x0F) - 8) * a_qs[j];
                    s += (@as(i32, b >> 4) - 8) * a_qs[j + 16];
                }
                return s;
            }
            const VB = @Vector(16, u8);
            const VBits: VB = w.qs;
            const lo: @Vector(16, i8) = @bitCast((VBits & @as(VB, @splat(0x0F))) -% @as(VB, @splat(8)));
            const hi: @Vector(16, i8) = @bitCast((VBits >> @as(@Vector(16, u3), @splat(4))) -% @as(VB, @splat(8)));
            const acc = simd.sdot(simd.sdot(@splat(0), lo, a_qs[0..16].*), hi, a_qs[16..32].*);
            return @reduce(.Add, acc);
        }

        inline fn addBlock(w: *const Block, a: *const @import("q8_0.zig").Block, acc: *f32) void {
            const isum = isumBlock(w, &a.qs);
            acc.* += @as(f32, @floatFromInt(isum)) * (@as(f32, w.d) * @as(f32, a.d));
        }

        pub fn vecDot(row: [*]const u8, act: [*]const u8, n: usize) f32 {
            const Q8 = @import("q8_0.zig").Block;
            const w: [*]const Block = @ptrCast(@alignCast(row));
            const a: [*]const Q8 = @ptrCast(@alignCast(act));
            var sum: f32 = 0;
            for (0..n / block_elems) |b| addBlock(&w[b], &a[b], &sum);
            return sum;
        }

        pub fn vecDot4(rows: [*]const u8, stride: usize, act: [*]const u8, n: usize, out: *[4]f32) void {
            const Q8 = @import("q8_0.zig").Block;
            var sums: [4]f32 = @splat(0);
            const a: [*]const Q8 = @ptrCast(@alignCast(act));
            for (0..n / block_elems) |b| {
                const ab = &a[b];
                inline for (0..4) |r| {
                    const w: [*]const Block = @ptrCast(@alignCast(rows + r * stride));
                    addBlock(&w[b], ab, &sums[r]);
                }
            }
            out.* = sums;
        }
    };
}

test "q4_0 integer dot and vecDot4" {
    var prng = std.Random.DefaultPrng.init(43);
    const r = prng.random();
    const n = 128;
    var wbytes: [4 * (n / 32) * 18]u8 align(8) = undefined;
    const rows: [*]Block = @ptrCast(&wbytes);
    for (0..4) |row| for (0..n / 32) |b| {
        const blk = &rows[row * (n / 32) + b];
        blk.d = @floatCast(0.01 + r.float(f32) * 0.03);
        r.bytes(&blk.qs);
    };
    var x: [n]f32 = undefined;
    for (&x) |*v| v.* = r.floatNorm(f32) * 2;
    var xq: [4 * 34]u8 align(8) = undefined;
    const q8 = @import("q8_0.zig");
    q8.format.quantizeRow.?(&x, &xq, n);
    var out: [4]f32 = undefined;
    Kernels(true).vecDot4(&wbytes, (n / 32) * 18, &xq, n, &out);
    for (0..4) |row| {
        const single = Kernels(true).vecDot(@ptrCast(&wbytes[row * (n / 32) * 18]), &xq, n);
        try std.testing.expectEqual(@as(u32, @bitCast(single)), @as(u32, @bitCast(out[row])));
        try std.testing.expectEqual(@as(u32, @bitCast(single)), @as(u32, @bitCast(Kernels(false).vecDot(@ptrCast(&wbytes[row * (n / 32) * 18]), &xq, n))));
        // Oracle: decode both sides and dot in f64.
        var dec: [n]f32 = undefined;
        dequantRow(@ptrCast(&wbytes[row * (n / 32) * 18]), &dec, n);
        var xd: [n]f32 = undefined;
        q8.dequantRow(&xq, &xd, n);
        var want: f64 = 0;
        for (0..n) |i| want += @as(f64, dec[i]) * xd[i];
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(want)), single, 1e-3);
    }
}
