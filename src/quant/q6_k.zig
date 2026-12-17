//! Q6_K: 256 values per block in 16 groups of 16, 6-bit quants with int8 group scales and one
//! f16 super-scale: x = d * scale[g] * (q - 32). The low 4 bits of each quant live in `ql`, the
//! high 2 bits in `qh`; the block is processed as two halves of 128 values.
const std = @import("std");
const formats = @import("formats.zig");
const simd = @import("../core/simd.zig");
const q8_k = @import("q8_k.zig");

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

/// Integer kernels against Q8_K activations. The block is processed in its 16 groups of 16 values so that
/// each group's exact integer sum is scaled once, and the `-32` offset of the 6-bit quants is corrected with
/// the activation's precomputed group sum (`bsums`).
pub fn Kernels(comptime use_simd: bool) type {
    return struct {
        const V16u = @Vector(16, u8);
        const V16i = @Vector(16, i8);

        fn load16(p: [*]const u8) V16u {
            return @as(*align(1) const V16u, @ptrCast(p)).*;
        }

        /// The vector form of `addBlockScalar`: the 6-bit quants of 16 positions in each of the four quarters of a half are
        /// unpacked with a few byte operations, the group sums are the same integers, and they meet the float accumulator in the
        /// same order, so the result is bit for bit the scalar one.
        fn addBlockVector(w: *const Block, x: *const q8_k.Block, acc: *f32) void {
            const d = @as(f32, w.d) * x.d;
            const low: V16u = @splat(0x0F);
            const two: V16u = @splat(3);
            const s2: @Vector(16, u3) = @splat(2);
            const s4: @Vector(16, u3) = @splat(4);
            const s6: @Vector(16, u3) = @splat(6);
            inline for (0..2) |half| {
                const ql = w.ql[half * 64 ..].ptr;
                const qh = w.qh[half * 32 ..].ptr;
                var isums: [8]i32 = undefined;
                inline for (0..2) |part| {
                    const a = load16(ql + part * 16); // quarters 0 and 2 (low and high nibbles)
                    const b = load16(ql + 32 + part * 16); // quarters 1 and 3
                    const h = load16(qh + part * 16);
                    const quarters = [4]V16u{
                        (a & low) | ((h & two) << s4),
                        (b & low) | (((h >> s2) & two) << s4),
                        (a >> s4) | (((h >> s4) & two) << s4),
                        (b >> s4) | ((h >> s6) << s4),
                    };
                    inline for (0..4) |quad| {
                        const g = quad * 2 + part;
                        const xg: V16i = @as(*align(1) const V16i, @ptrCast(x.qs[(half * 8 + g) * 16 ..].ptr)).*;
                        const dot = @reduce(.Add, simd.sdot(@splat(0), @as(V16i, @bitCast(quarters[quad])), xg));
                        isums[g] = dot - 32 * @as(i32, x.bsums[half * 8 + g]);
                    }
                }
                const sc = w.scales[half * 8 ..];
                inline for (0..8) |g| acc.* += d * @as(f32, @floatFromInt(sc[g])) * @as(f32, @floatFromInt(isums[g]));
            }
        }

        fn addBlock(w: *const Block, x: *const q8_k.Block, acc: *f32) void {
            if (comptime use_simd) return addBlockVector(w, x, acc);
            addBlockScalar(w, x, acc);
        }

        fn addBlockScalar(w: *const Block, x: *const q8_k.Block, acc: *f32) void {
            const d = @as(f32, w.d) * x.d;
            for (0..2) |half| {
                const ql = w.ql[half * 64 ..];
                const qh = w.qh[half * 32 ..];
                const sc = w.scales[half * 8 ..];
                for (0..8) |g| {
                    const quad = g / 2;
                    const l0 = (g % 2) * 16;
                    var qv: [16]i8 = undefined;
                    for (0..16) |i| {
                        const l = l0 + i;
                        const byte = ql[(quad & 1) * 32 + l];
                        const low: u8 = if (quad < 2) byte & 0x0F else byte >> 4;
                        const high: u8 = (qh[l] >> @intCast(quad * 2)) & 3;
                        qv[i] = @intCast(low | (high << 4));
                    }
                    const xg: *const [16]i8 = @ptrCast(x.qs[(half * 8 + g) * 16 ..].ptr);
                    const isum = simd.dot16(use_simd, &qv, xg) - 32 * @as(i32, x.bsums[half * 8 + g]);
                    acc.* += d * @as(f32, @floatFromInt(sc[g])) * @as(f32, @floatFromInt(isum));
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

test "q6_k integer dot, vecDot4 and SIMD equal the decoded oracle" {
    var prng = std.Random.DefaultPrng.init(55);
    const r = prng.random();
    const n = 512;
    var wbytes: [4 * (n / 256) * 210]u8 align(8) = undefined;
    const blocks: [*]Block = @ptrCast(&wbytes);
    for (blocks[0 .. wbytes.len / 210]) |*blk| {
        r.bytes(&blk.ql);
        r.bytes(&blk.qh);
        for (&blk.scales) |*s| s.* = r.intRangeAtMost(i8, -8, 8);
        blk.d = @floatCast(0.005 + r.float(f32) * 0.01);
    }
    var x: [n]f32 = undefined;
    for (&x) |*v| v.* = r.floatNorm(f32) * 2;
    var xq: [n / 256 * 292]u8 align(8) = undefined;
    q8_k.format.quantizeRow.?(&x, &xq, n);
    var out: [4]f32 = undefined;
    Kernels(true).vecDot4(&wbytes, (n / 256) * 210, &xq, n, &out);
    for (0..4) |row| {
        const rowp: [*]const u8 = @ptrCast(&wbytes[row * (n / 256) * 210]);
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
