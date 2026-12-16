//! Q5_K: the Q4_K super-block plus one high bit per value. The low 4 bits have the same 64-value layout as
//! Q4_K: 32 bytes of nibbles cover a group of 64 values (`qs` low nibbles then `qs` high nibbles), scaled
//! by two consecutive sub-blocks. `qh` has 32 bytes indexed by the position `l` within a 32-value sub-block;
//! bit `j` of `qh[l]` is the fifth bit of element `l` of sub-block `j`.
//! `x = d * sc * q - dmin * m` with `q` in 0..31.
const std = @import("std");
const formats = @import("formats.zig");
const simd = @import("../core/simd.zig");
const q4_k = @import("q4_k.zig");
const q8_k = @import("q8_k.zig");

pub const block_elems = 256;

pub const Block = extern struct {
    d: f16,
    dmin: f16,
    scales: [12]u8,
    qh: [block_elems / 8]u8,
    qs: [block_elems / 2]u8,
};

comptime {
    std.debug.assert(@sizeOf(Block) == 176);
}

pub const format: formats.Format = .{
    .dequantRow = dequantRow,
    .dotF32 = dotF32,
    .quantizeRow = null,
    .dot_type = .q8_k,
    .vecDot = .{ .scalar = Kernels(false).vecDot, .simd = Kernels(simd.enabled).vecDot },
    .vecDot4 = .{ .scalar = Kernels(false).vecDot4, .simd = Kernels(simd.enabled).vecDot4 },
};

inline fn highBit(qh: *const [32]u8, l: usize, j: usize) u32 {
    return (qh[l] >> @intCast(j)) & 1;
}

fn dequantBlock(b: *const Block, y: *[block_elems]f32) void {
    const d: f32 = b.d;
    const dmin: f32 = b.dmin;
    for (0..4) |g| {
        const j0 = 2 * g;
        const j1 = j0 + 1;
        const sm0 = q4_k.scaleMin(&b.scales, j0);
        const sm1 = q4_k.scaleMin(&b.scales, j1);
        const d1 = d * @as(f32, @floatFromInt(sm0.sc));
        const m1 = dmin * @as(f32, @floatFromInt(sm0.m));
        const d2 = d * @as(f32, @floatFromInt(sm1.sc));
        const m2 = dmin * @as(f32, @floatFromInt(sm1.m));
        const ql = b.qs[g * 32 ..][0..32];
        const qh: *const [32]u8 = &b.qh;
        const out = y[g * 64 ..][0..64];
        for (0..32) |l| {
            const qlo = (ql[l] & 0x0F) + (highBit(qh, l, j0) << 4);
            const qhi = (ql[l] >> 4) + (highBit(qh, l, j1) << 4);
            out[l] = d1 * @as(f32, @floatFromInt(qlo)) - m1;
            out[l + 32] = d2 * @as(f32, @floatFromInt(qhi)) - m2;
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
            const qh: *const [32]u8 = &w.qh;
            for (0..4) |g| {
                const ql = w.qs[g * 32 ..][0..32];
                const j0 = 2 * g;
                const j1 = j0 + 1;
                var lo: [32]i8 = undefined;
                var hi: [32]i8 = undefined;
                for (0..32) |l| {
                    lo[l] = @intCast((ql[l] & 0x0F) + (highBit(qh, l, j0) << 4));
                    hi[l] = @intCast((ql[l] >> 4) + (highBit(qh, l, j1) << 4));
                }
                inline for (0..2) |half| {
                    const j = 2 * g + half;
                    const sm = q4_k.scaleMin(&w.scales, j);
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

test "q5_k decodes the closed-form layout" {
    var prng = std.Random.DefaultPrng.init(53);
    const r = prng.random();
    var enc: [176]u8 align(8) = undefined;
    r.bytes(&enc);
    const b: *Block = @ptrCast(&enc);
    b.d = 0.02;
    b.dmin = 0.01;
    var y: [256]f32 = undefined;
    dequantRow(&enc, &y, 256);
    for (0..4) |g| {
        const j0 = 2 * g;
        const j1 = j0 + 1;
        const sm0 = q4_k.scaleMin(&b.scales, j0);
        const sm1 = q4_k.scaleMin(&b.scales, j1);
        const ql = b.qs[g * 32 ..][0..32];
        const qh: *const [32]u8 = &b.qh;
        for (0..32) |l| {
            const qlo = (ql[l] & 0x0F) + (highBit(qh, l, j0) << 4);
            const qhi = (ql[l] >> 4) + (highBit(qh, l, j1) << 4);
            const want0 = @as(f32, b.d) * @as(f32, @floatFromInt(sm0.sc)) * @as(f32, @floatFromInt(qlo)) -
                @as(f32, b.dmin) * @as(f32, @floatFromInt(sm0.m));
            const want1 = @as(f32, b.d) * @as(f32, @floatFromInt(sm1.sc)) * @as(f32, @floatFromInt(qhi)) -
                @as(f32, b.dmin) * @as(f32, @floatFromInt(sm1.m));
            try std.testing.expectEqual(want0, y[g * 64 + l]);
            try std.testing.expectEqual(want1, y[g * 64 + 32 + l]);
        }
    }
}

test "q5_k integer dot, vecDot4 and SIMD equal the decoded oracle" {
    var prng = std.Random.DefaultPrng.init(54);
    const r = prng.random();
    const n = 512;
    var wbytes: [4 * (n / 256) * 176]u8 align(8) = undefined;
    const blocks: [*]Block = @ptrCast(&wbytes);
    for (blocks[0 .. wbytes.len / 176]) |*blk| {
        blk.d = @floatCast(0.005 + r.float(f32) * 0.008);
        blk.dmin = @floatCast(0.005 + r.float(f32) * 0.008);
        r.bytes(&blk.scales);
        r.bytes(&blk.qh);
        r.bytes(&blk.qs);
    }
    var x: [n]f32 = undefined;
    for (&x) |*v| v.* = r.floatNorm(f32) * 2;
    var xq: [n / 256 * 292]u8 align(8) = undefined;
    q8_k.format.quantizeRow.?(&x, &xq, n);
    var out: [4]f32 = undefined;
    Kernels(true).vecDot4(&wbytes, (n / 256) * 176, &xq, n, &out);
    for (0..4) |row| {
        const rowp: [*]const u8 = @ptrCast(&wbytes[row * (n / 256) * 176]);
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
