//! Q4_K: 256 values per super-block in eight 32-value sub-blocks. Each sub-block has a 6-bit scale and a
//! 6-bit minimum (packed into 12 bytes), applied as `x = d * sc * q - dmin * m` with 4-bit quants.
//!
//! The quants are stored in four groups of 64 values: 32 bytes of nibbles per group, where the low nibble
//! of byte `l` is element `l` of the group's first sub-block and the high nibble is element `l` of the
//! second sub-block. The activations of its integer kernel are Q8_K.
const std = @import("std");
const formats = @import("formats.zig");
const simd = @import("../core/simd.zig");
const q8_k = @import("q8_k.zig");

pub const block_elems = 256;

pub const Block = extern struct {
    d: f16,
    dmin: f16,
    scales: [12]u8,
    qs: [block_elems / 2]u8,
};

comptime {
    std.debug.assert(@sizeOf(Block) == 144);
}

pub const ScaleMin = struct { sc: u32, m: u32 };

/// The 6-bit scale and minimum of sub-block `j`; the packing is shared with Q5_K.
pub inline fn scaleMin(q: [*]const u8, j: usize) ScaleMin {
    if (j < 4) return .{ .sc = q[j] & 63, .m = q[j + 4] & 63 };
    return .{
        .sc = @as(u32, q[j + 4] & 0x0F) | (@as(u32, q[j - 4] >> 6) << 4),
        .m = @as(u32, q[j + 4] >> 4) | (@as(u32, q[j] >> 6) << 4),
    };
}

pub const format: formats.Format = .{
    .dequantRow = dequantRow,
    .dotF32 = dotF32,
    .quantizeRow = null,
    .dot_type = .q8_k,
    .vecDot = .{ .scalar = Kernels(false).vecDot, .simd = Kernels(simd.enabled).vecDot },
    .vecDot4 = .{ .scalar = Kernels(false).vecDot4, .simd = Kernels(simd.enabled).vecDot4 },
};

fn dequantBlock(b: *const Block, y: *[block_elems]f32) void {
    const d: f32 = b.d;
    const dmin: f32 = b.dmin;
    for (0..4) |g| {
        const sm0 = scaleMin(&b.scales, 2 * g);
        const sm1 = scaleMin(&b.scales, 2 * g + 1);
        const d1 = d * @as(f32, @floatFromInt(sm0.sc));
        const m1 = dmin * @as(f32, @floatFromInt(sm0.m));
        const d2 = d * @as(f32, @floatFromInt(sm1.sc));
        const m2 = dmin * @as(f32, @floatFromInt(sm1.m));
        const q = b.qs[g * 32 ..][0..32];
        const out = y[g * 64 ..][0..64];
        for (0..32) |l| {
            out[l] = d1 * @as(f32, @floatFromInt(q[l] & 0x0F)) - m1;
            out[l + 32] = d2 * @as(f32, @floatFromInt(q[l] >> 4)) - m2;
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

pub fn Kernels(comptime use_simd: bool) type {
    return struct {
        fn addBlock(w: *const Block, x: *const q8_k.Block, acc: *f32) void {
            const d = @as(f32, w.d) * x.d;
            const dmin = @as(f32, w.dmin) * x.d;
            for (0..4) |g| {
                const q = w.qs[g * 32 ..][0..32];
                var lo: [32]i8 = undefined;
                var hi: [32]i8 = undefined;
                for (0..32) |l| {
                    lo[l] = @intCast(q[l] & 0x0F);
                    hi[l] = @intCast(q[l] >> 4);
                }
                inline for (0..2) |half| {
                    const j = 2 * g + half;
                    const sm = scaleMin(&w.scales, j);
                    const qv: *const [32]i8 = if (half == 0) &lo else &hi;
                    const xg: *const [32]i8 = @ptrCast(x.qs[j * 32 ..].ptr);
                    const isum = simd.dot32(use_simd, qv, xg);
                    const sx = @as(i32, x.bsums[2 * j]) + @as(i32, x.bsums[2 * j + 1]);
                    acc.* += d * @as(f32, @floatFromInt(sm.sc)) * @as(f32, @floatFromInt(isum)) -
                        dmin * @as(f32, @floatFromInt(sm.m)) * @as(f32, @floatFromInt(sx));
                }
            }
        }

        pub fn vecDot(row: [*]const u8, act: [*]const u8, n: usize) f32 {
            const w: [*]const Block = @ptrCast(@alignCast(row));
            const x: [*]const q8_k.Block = @ptrCast(@alignCast(act));
            var sum: f32 = 0;
            for (0..n / block_elems) |b| addBlock(&w[b], &x[b], &sum);
            return sum;
        }

        pub fn vecDot4(rows: [*]const u8, stride: usize, act: [*]const u8, n: usize, out: *[4]f32) void {
            var sums: [4]f32 = @splat(0);
            const x: [*]const q8_k.Block = @ptrCast(@alignCast(act));
            for (0..n / block_elems) |b| {
                const xb = &x[b];
                inline for (0..4) |r| {
                    const w: [*]const Block = @ptrCast(@alignCast(rows + r * stride));
                    addBlock(&w[b], xb, &sums[r]);
                }
            }
            out.* = sums;
        }
    };
}

test "q4_k decodes the closed-form layout" {
    var prng = std.Random.DefaultPrng.init(51);
    const r = prng.random();
    var enc: [144]u8 align(8) = undefined;
    r.bytes(&enc);
    const b: *Block = @ptrCast(&enc);
    b.d = 0.02;
    b.dmin = 0.01;
    var y: [256]f32 = undefined;
    dequantRow(&enc, &y, 256);
    for (0..4) |g| {
        const sm0 = scaleMin(&b.scales, 2 * g);
        const sm1 = scaleMin(&b.scales, 2 * g + 1);
        for (0..32) |l| {
            const q = b.qs[g * 32 + l];
            const want0 = @as(f32, b.d) * @as(f32, @floatFromInt(sm0.sc)) * @as(f32, @floatFromInt(q & 0x0F)) -
                @as(f32, b.dmin) * @as(f32, @floatFromInt(sm0.m));
            const want1 = @as(f32, b.d) * @as(f32, @floatFromInt(sm1.sc)) * @as(f32, @floatFromInt(q >> 4)) -
                @as(f32, b.dmin) * @as(f32, @floatFromInt(sm1.m));
            try std.testing.expectEqual(want0, y[g * 64 + l]);
            try std.testing.expectEqual(want1, y[g * 64 + 32 + l]);
        }
    }
}

test "q4_k integer dot, vecDot4 and SIMD equal the decoded oracle" {
    var prng = std.Random.DefaultPrng.init(52);
    const r = prng.random();
    const n = 512;
    var wbytes: [4 * (n / 256) * 144]u8 align(8) = undefined;
    const blocks: [*]Block = @ptrCast(&wbytes);
    for (blocks[0 .. wbytes.len / 144]) |*blk| {
        blk.d = @floatCast(0.005 + r.float(f32) * 0.01);
        blk.dmin = @floatCast(0.005 + r.float(f32) * 0.01);
        r.bytes(&blk.scales);
        r.bytes(&blk.qs);
    }
    var x: [n]f32 = undefined;
    for (&x) |*v| v.* = r.floatNorm(f32) * 2;
    var xq: [n / 256 * 292]u8 align(8) = undefined;
    q8_k.format.quantizeRow.?(&x, &xq, n);
    var out: [4]f32 = undefined;
    Kernels(true).vecDot4(&wbytes, (n / 256) * 144, &xq, n, &out);
    for (0..4) |row| {
        const rowp: [*]const u8 = @ptrCast(&wbytes[row * (n / 256) * 144]);
        const single = Kernels(true).vecDot(rowp, &xq, n);
        try std.testing.expectEqual(@as(u32, @bitCast(single)), @as(u32, @bitCast(out[row])));
        try std.testing.expectEqual(@as(u32, @bitCast(single)), @as(u32, @bitCast(Kernels(false).vecDot(rowp, &xq, n))));
        var dec: [n]f32 = undefined;
        dequantRow(rowp, &dec, n);
        var xd: [n]f32 = undefined;
        q8_k.dequantRow(&xq, &xd, n);
        var want: f64 = 0;
        var mag: f64 = 0;
        for (0..n) |i| {
            want += @as(f64, dec[i]) * xd[i];
            mag += @abs(@as(f64, dec[i]) * xd[i]);
        }
        try std.testing.expect(@abs(@as(f64, single) - want) <= 1e-5 * mag + 1e-6);
    }
}
