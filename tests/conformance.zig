//! Backend conformance suite: every op against the naive oracles in ref_ops.zig. `runAll` takes
//! any `Backend`; a new backend is done when it passes. This file runs it for the CPU backend.
const std = @import("std");
const ui = @import("uselessinfer");
const ref = @import("ref_ops.zig");

const Allocator = std.mem.Allocator;
const backend = ui.backend;
const Backend = backend.Backend;
const Tensor = ui.tensor.Tensor;
const DType = ui.dtype.DType;
const quant = ui.quant;

const Harness = struct {
    gpa: Allocator,
    be: Backend,
    ws: *ui.tensor.Workspace,
    prng: std.Random.DefaultPrng,

    fn init(gpa: Allocator, be: Backend, bytes: usize) !Harness {
        const ws = try gpa.create(ui.tensor.Workspace);
        errdefer gpa.destroy(ws);
        ws.* = .{ .buf = try be.alloc(bytes, .activations) };
        return .{ .gpa = gpa, .be = be, .ws = ws, .prng = .init(12345) };
    }

    fn deinit(h: *Harness) void {
        h.be.free(h.ws.buf);
        h.gpa.destroy(h.ws);
    }

    fn rand(h: *Harness) std.Random {
        return h.prng.random();
    }

    fn randVec(h: *Harness, n: usize, scale: f32) ![]f32 {
        const v = try h.gpa.alloc(f32, n);
        for (v) |*x| x.* = h.rand().floatNorm(f32) * scale;
        return v;
    }

    fn upload(h: *Harness, dtype: DType, ne: []const u32, bytes: []const u8) !Tensor {
        const t = try h.ws.alloc(dtype, ne);
        try h.be.uploadTensor(t, bytes);
        return t;
    }

    fn f32Tensor(h: *Harness, ne: []const u32, data: []const f32) !Tensor {
        return h.upload(.f32, ne, std.mem.sliceAsBytes(data));
    }

    fn i32Tensor(h: *Harness, ne: []const u32, data: []const i32) !Tensor {
        return h.upload(.i32, ne, std.mem.sliceAsBytes(data));
    }

    fn read(h: *Harness, t: Tensor) ![]f32 {
        const v = try h.gpa.alloc(f32, t.nelements());
        try h.be.downloadTensor(t, std.mem.sliceAsBytes(v));
        return v;
    }

    fn run(h: *Harness, op: backend.Op) !void {
        try h.be.submit(&.{op});
        try h.be.sync();
    }
};

fn expectClose(want: []const f32, got: []const f32, rel: f32, what: []const u8) !void {
    try std.testing.expectEqual(want.len, got.len);
    for (want, got, 0..) |w, g, i| {
        if (!(@abs(w - g) <= rel * (@abs(w) + 1))) {
            std.debug.print("{s}: element {d}: want {d}, got {d}\n", .{ what, i, w, g });
            return error.TestExpectedApproxEq;
        }
    }
}

/// |want - got| <= rel * magnitude + 1e-6, where `magnitude` is the sum of the absolute values of the products of a
/// dot product: the rounding error of a sum is relative to what was added up, not to the result (which may cancel).
fn expectCloseTo(want: []const f32, got: []const f32, magnitude: []const f32, rel: f32, what: []const u8) !void {
    try std.testing.expectEqual(want.len, got.len);
    for (want, got, magnitude, 0..) |w, g, m, i| {
        if (!(@abs(w - g) <= rel * m + 1e-6)) {
            std.debug.print("{s}: element {d}: want {d}, got {d} (magnitude {d})\n", .{ what, i, w, g, m });
            return error.TestExpectedApproxEq;
        }
    }
}

const weight_dtypes = [_]DType{ .f32, .f16, .bf16, .q8_0, .q4_0, .q4_k, .q5_k, .q6_k };

/// Encoded weight rows plus their decoded f32 values (the oracle's input).
const Weights = struct {
    bytes: []align(8) u8,
    decoded: []f32,

    fn deinit(w: Weights, gpa: Allocator) void {
        gpa.free(w.bytes);
        gpa.free(w.decoded);
    }
};

fn makeWeights(h: *Harness, dtype: DType, n_in: usize, n_rows: usize) !Weights {
    const row_bytes = dtype.rowBytes(n_in);
    const bytes = try h.gpa.alignedAlloc(u8, .@"8", row_bytes * n_rows);
    errdefer h.gpa.free(bytes);
    const fmt = quant.get(dtype);
    if (fmt.quantizeRow) |encode| {
        const vals = try h.randVec(n_in * n_rows, 1);
        defer h.gpa.free(vals);
        for (0..n_rows) |r| encode(vals[r * n_in ..].ptr, bytes[r * row_bytes ..].ptr, n_in);
    } else {
        h.rand().bytes(bytes);
        // Random bytes make random f16 scales, some of them NaN: overwrite the scale of each block.
        const block = dtype.blockBytes();
        const scale_at: usize = if (dtype == .q6_k) 208 else 0;
        var b: usize = 0;
        while (b < bytes.len) : (b += block) {
            const d: f16 = @floatCast(0.01 + h.rand().float(f32) * 0.04);
            std.mem.writeInt(u16, bytes[b + scale_at ..][0..2], @bitCast(d), .little);
            if (dtype == .q4_k or dtype == .q5_k) {
                // The second super-block scale of the K-quant minimum term.
                const dmin: f16 = @floatCast(0.005 + h.rand().float(f32) * 0.02);
                std.mem.writeInt(u16, bytes[b + 2 ..][0..2], @bitCast(dmin), .little);
            }
        }
    }
    const decoded = try h.gpa.alloc(f32, n_in * n_rows);
    for (0..n_rows) |r| fmt.dequantRow(bytes[r * row_bytes ..].ptr, decoded[r * n_in ..].ptr, n_in);
    return .{ .bytes = bytes, .decoded = decoded };
}

/// What the oracle multiplies with the decoded weights: the activations as the weight format's integer kernel sees
/// them (quantized to its `dot_type` and decoded again), or unchanged for the formats that keep f32 activations.
fn oracleActivations(dtype: DType, x: []f32) void {
    const act_type = quant.get(dtype).dot_type orelse return;
    switch (act_type) {
        .q8_0 => ref.roundTripQ8_0(x),
        .q8_k => ref.roundTripQ8_K(x),
        else => unreachable, // every integer format must have an oracle here
    }
}

/// Output sizes that are not multiples of four and many chunks, token counts around the tile sizes.
const matmul_shapes = [_]struct { n_out: u32, n_tok: u32 }{
    .{ .n_out = 7, .n_tok = 1 },
    .{ .n_out = 7, .n_tok = 5 },
    .{ .n_out = 37, .n_tok = 3 },
    .{ .n_out = 37, .n_tok = 4 },
    .{ .n_out = 37, .n_tok = 17 },
    .{ .n_out = 64, .n_tok = 64 },
};

fn testMatmul(h: *Harness) !void {
    for (weight_dtypes) |dtype| for (matmul_shapes) |shape| {
        h.ws.reset();
        const n_in = 512; // a multiple of every block size
        const n_out = shape.n_out;
        const n_tok = shape.n_tok;
        const w = try makeWeights(h, dtype, n_in, n_out);
        defer w.deinit(h.gpa);
        const x = try h.randVec(n_in * n_tok, 1);
        defer h.gpa.free(x);
        const want = try h.gpa.alloc(f32, n_out * n_tok);
        defer h.gpa.free(want);
        const x_seen = try h.gpa.dupe(f32, x);
        defer h.gpa.free(x_seen);
        oracleActivations(dtype, x_seen);
        ref.matmul(want, x_seen, w.decoded, n_in, n_out, n_tok);

        const w_t = try h.upload(dtype, &.{ n_in, n_out }, w.bytes);
        const x_t = try h.f32Tensor(&.{ n_in, n_tok }, x);
        const out_t = try h.ws.alloc(.f32, &.{ n_out, n_tok });
        try h.run(.{ .matmul = .{ .out = out_t, .x = x_t, .w = w_t } });
        const got = try h.read(out_t);
        defer h.gpa.free(got);
        const magnitude = try h.gpa.alloc(f32, n_out * n_tok);
        defer h.gpa.free(magnitude);
        for (0..n_tok) |t| for (0..n_out) |o| {
            var sum: f64 = 0;
            for (0..n_in) |i| sum += @abs(@as(f64, x_seen[t * n_in + i]) * w.decoded[o * n_in + i]);
            magnitude[t * n_out + o] = @floatCast(sum);
        };
        try expectCloseTo(want, got, magnitude, 1e-5, @tagName(dtype));
        // The input is not modified.
        const x_after = try h.read(x_t);
        defer h.gpa.free(x_after);
        try std.testing.expectEqualSlices(f32, x, x_after);
    };
    // Mismatched inner dimensions are rejected, not computed.
    h.ws.reset();
    const a = try h.ws.alloc(.f32, &.{ 32, 2 });
    const b = try h.ws.alloc(.f32, &.{ 64, 3 });
    const o = try h.ws.alloc(.f32, &.{ 3, 2 });
    try std.testing.expectError(error.InvalidArgument, h.run(.{ .matmul = .{ .out = o, .x = a, .w = b } }));
}

/// Adjacent matmuls that read the same x (q / k / v, gate / up) are fused by the backend: they must give the
/// same bits as running them one by one, including when the output size is not a multiple of four.
fn testMatmulSharedInput(h: *Harness) !void {
    for ([_]DType{ .f32, .q8_0, .q4_0, .q4_k, .q6_k }) |dtype| {
        h.ws.reset();
        const n_in = 512;
        const n_tok = 5;
        const n_out = [_]u32{ 19, 37 };
        const w0 = try makeWeights(h, dtype, n_in, n_out[0]);
        defer w0.deinit(h.gpa);
        const w1 = try makeWeights(h, dtype, n_in, n_out[1]);
        defer w1.deinit(h.gpa);
        const x = try h.randVec(n_in * n_tok, 1);
        defer h.gpa.free(x);
        const w_t = [2]Tensor{ try h.upload(dtype, &.{ n_in, n_out[0] }, w0.bytes), try h.upload(dtype, &.{ n_in, n_out[1] }, w1.bytes) };
        const x_t = try h.f32Tensor(&.{ n_in, n_tok }, x);
        const out_t = [2]Tensor{
            try h.ws.alloc(.f32, &.{ n_out[0], n_tok }),
            try h.ws.alloc(.f32, &.{ n_out[1], n_tok }),
        };
        const ops = [_]backend.Op{
            .{ .matmul = .{ .out = out_t[0], .x = x_t, .w = w_t[0] } },
            .{ .matmul = .{ .out = out_t[1], .x = x_t, .w = w_t[1] } },
        };
        try h.be.submit(&ops);
        try h.be.sync();
        const fused0 = try h.read(out_t[0]);
        defer h.gpa.free(fused0);
        const fused1 = try h.read(out_t[1]);
        defer h.gpa.free(fused1);
        try h.run(ops[0]);
        try h.run(ops[1]);
        const single0 = try h.read(out_t[0]);
        defer h.gpa.free(single0);
        const single1 = try h.read(out_t[1]);
        defer h.gpa.free(single1);
        try std.testing.expectEqualSlices(u32, @ptrCast(fused0), @ptrCast(single0));
        try std.testing.expectEqualSlices(u32, @ptrCast(fused1), @ptrCast(single1));
    }
}

fn testGetRows(h: *Harness) !void {
    for (weight_dtypes) |dtype| {
        h.ws.reset();
        const w = try makeWeights(h, dtype, 256, 10);
        defer w.deinit(h.gpa);
        const table = try h.upload(dtype, &.{ 256, 10 }, w.bytes);
        const ids = [_]i32{ 9, 0, 3, 3 };
        const ids_t = try h.i32Tensor(&.{4}, &ids);
        const out = try h.ws.alloc(.f32, &.{ 256, 4 });
        try h.run(.{ .get_rows = .{ .out = out, .table = table, .ids = ids_t } });
        const got = try h.read(out);
        defer h.gpa.free(got);
        for (ids, 0..) |id, i| try expectClose(w.decoded[@as(usize, @intCast(id)) * 256 ..][0..256], got[i * 256 ..][0..256], 0, @tagName(dtype));
    }
    h.ws.reset();
    const table = try h.ws.alloc(.f32, &.{ 4, 3 });
    const out = try h.ws.alloc(.f32, &.{ 4, 1 });
    for ([_]i32{ 3, -1 }) |bad| {
        const ids_t = try h.i32Tensor(&.{1}, &.{bad});
        try std.testing.expectError(error.InvalidArgument, h.run(.{ .get_rows = .{ .out = out, .table = table, .ids = ids_t } }));
    }
}

fn testRmsnorm(h: *Harness) !void {
    h.ws.reset();
    const n = 96;
    const rows = 4;
    const x = try h.randVec(n * rows, 3);
    defer h.gpa.free(x);
    const wt = try h.randVec(n, 1);
    defer h.gpa.free(wt);
    const want = try h.gpa.alloc(f32, n * rows);
    defer h.gpa.free(want);
    const x_t = try h.f32Tensor(&.{ n, rows }, x);
    const w_t = try h.f32Tensor(&.{n}, wt);
    const out = try h.ws.alloc(.f32, &.{ n, rows });

    // A large eps makes the epsilon term matter; with eps = 1e-5 alone it is below the tolerance.
    for ([_]f32{ 1e-5, 0.5 }) |eps| {
        ref.rmsnorm(want, x, wt, n, rows, eps);
        try h.run(.{ .rmsnorm = .{ .out = out, .x = x_t, .w = w_t, .eps = eps } });
        const got = try h.read(out);
        defer h.gpa.free(got);
        try expectClose(want, got, 1e-5, "rmsnorm");
    }

    ref.rmsnorm(want, x, null, n, rows, 0.5);
    try h.run(.{ .rmsnorm = .{ .out = x_t, .x = x_t, .w = null, .eps = 0.5 } }); // in place, no weight
    const in_place = try h.read(x_t);
    defer h.gpa.free(in_place);
    try expectClose(want, in_place, 1e-5, "rmsnorm in place");
}

fn testRope(h: *Harness) !void {
    const cases = [_]struct { style: backend.RopeStyle, n_dims: u32, factors: bool, scale: f32 }{
        .{ .style = .norm, .n_dims = 16, .factors = false, .scale = 1 },
        .{ .style = .neox, .n_dims = 16, .factors = false, .scale = 1 },
        .{ .style = .neox, .n_dims = 8, .factors = false, .scale = 1 }, // partial rotation
        .{ .style = .norm, .n_dims = 16, .factors = true, .scale = 0.5 },
    };
    for (cases) |c| {
        h.ws.reset();
        const hd = 16;
        const n_head = 3;
        const n_kv = 1;
        const n_tok = 4;
        const q = try h.randVec(hd * n_head * n_tok, 1);
        defer h.gpa.free(q);
        const k = try h.randVec(hd * n_kv * n_tok, 1);
        defer h.gpa.free(k);
        const ff = try h.randVec(c.n_dims / 2, 0.1);
        defer h.gpa.free(ff);
        for (ff) |*f| f.* += 1.5;
        const pos = [_]i32{ 0, 5, 6, 1000 };

        const want_q = try h.gpa.dupe(f32, q);
        defer h.gpa.free(want_q);
        const want_k = try h.gpa.dupe(f32, k);
        defer h.gpa.free(want_k);
        const factors: ?[]const f32 = if (c.factors) ff else null;
        for (0..n_tok) |t| {
            for (0..n_head) |hh| ref.rope(want_q[(t * n_head + hh) * hd ..][0..hd], @floatFromInt(pos[t]), c.n_dims, c.style == .neox, 10000, c.scale, factors);
            ref.rope(want_k[t * hd ..][0..hd], @floatFromInt(pos[t]), c.n_dims, c.style == .neox, 10000, c.scale, factors);
        }

        const q_t = try h.f32Tensor(&.{ hd, n_head, n_tok }, q);
        const k_t = try h.f32Tensor(&.{ hd, n_kv, n_tok }, k);
        const pos_t = try h.i32Tensor(&.{n_tok}, &pos);
        const ff_t: ?Tensor = if (c.factors) try h.f32Tensor(&.{c.n_dims / 2}, ff) else null;
        try h.run(.{ .rope = .{ .q = q_t, .k = k_t, .pos = pos_t, .p = .{
            .n_dims = c.n_dims,
            .style = c.style,
            .freq_base = 10000,
            .freq_scale = c.scale,
            .freq_factors = ff_t,
        } } });
        const got_q = try h.read(q_t);
        defer h.gpa.free(got_q);
        const got_k = try h.read(k_t);
        defer h.gpa.free(got_k);
        try expectClose(want_q, got_q, 1e-5, "rope q");
        try expectClose(want_k, got_k, 1e-5, "rope k");
    }
}

fn testElementwise(h: *Harness) !void {
    h.ws.reset();
    const n = 37;
    const gate = try h.randVec(n, 2);
    defer h.gpa.free(gate);
    const up = try h.randVec(n, 1);
    defer h.gpa.free(up);
    const g_t = try h.f32Tensor(&.{n}, gate);
    const u_t = try h.f32Tensor(&.{n}, up);
    const out = try h.ws.alloc(.f32, &.{n});
    const want = try h.gpa.alloc(f32, n);
    defer h.gpa.free(want);
    for ([_]backend.Act{ .silu, .gelu }) |act| {
        for (0..n) |i| want[i] = @floatCast((if (act == .silu) ref.silu(gate[i]) else ref.gelu(gate[i])) * up[i]);
        try h.run(.{ .act_mul = .{ .out = out, .gate = g_t, .up = u_t, .act = act } });
        const got = try h.read(out);
        defer h.gpa.free(got);
        try expectClose(want, got, 1e-5, @tagName(act));
    }
    for (0..n) |i| want[i] = gate[i] + up[i];
    try h.run(.{ .add = .{ .out = out, .a = g_t, .b = u_t } });
    const sum = try h.read(out);
    defer h.gpa.free(sum);
    try expectClose(want, sum, 1e-6, "add");
    try h.run(.{ .add = .{ .out = g_t, .a = g_t, .b = u_t } }); // aliasing the output with an input
    const aliased = try h.read(g_t);
    defer h.gpa.free(aliased);
    try expectClose(want, aliased, 1e-6, "add aliased");
}

fn cacheType(dtype: DType) ref.CacheType {
    return std.meta.stringToEnum(ref.CacheType, @tagName(dtype)).?;
}

fn testAttention(h: *Harness, kv_dtype: DType, window: u32, softcap: f32) !void {
    h.ws.reset();
    const n_head = 6;
    const n_kv = 2;
    // The quantized formats need rows of whole blocks of 32 values.
    const quantized = kv_dtype.blockElems() > 1;
    const dk: u32 = if (quantized) 32 else 16;
    const dv: u32 = if (quantized) 64 else 8;
    const bs = 4;
    const n_slots = 16 * bs;
    const max_blocks = 4;
    const ctx = [2]usize{ 11, 7 };
    const n_new = [2]usize{ 5, 3 };
    // Physical blocks of each sequence, deliberately out of order and interleaved.
    const tables = [2][max_blocks]i32{ .{ 5, 2, 9, 12 }, .{ 7, 0, 14, 3 } };
    const total_new = n_new[0] + n_new[1];

    const kv: backend.KVLayer = .{
        .k = try h.ws.alloc(kv_dtype, &.{ dk, n_kv, n_slots }),
        .v = try h.ws.alloc(kv_dtype, &.{ dv, n_kv, n_slots }),
        .block_size = bs,
    };
    // Fill the whole cache with garbage so reads of slots that are not mapped would show up.
    const garbage_k = try h.gpa.alloc(f32, dk * n_kv * n_slots);
    defer h.gpa.free(garbage_k);
    const garbage_v = try h.gpa.alloc(f32, dv * n_kv * n_slots);
    defer h.gpa.free(garbage_v);
    @memset(garbage_k, 1000);
    @memset(garbage_v, -1000);
    const fmt = quant.get(kv_dtype);
    const enc_k = try h.gpa.alloc(u8, kv.k.nbytes());
    defer h.gpa.free(enc_k);
    const enc_v = try h.gpa.alloc(u8, kv.v.nbytes());
    defer h.gpa.free(enc_v);
    for (0..n_kv * n_slots) |r| fmt.quantizeRow.?(garbage_k[r * dk ..].ptr, enc_k[r * kv_dtype.rowBytes(dk) ..].ptr, dk);
    for (0..n_kv * n_slots) |r| fmt.quantizeRow.?(garbage_v[r * dv ..].ptr, enc_v[r * kv_dtype.rowBytes(dv) ..].ptr, dv);
    try h.be.uploadTensor(kv.k, enc_k);
    try h.be.uploadTensor(kv.v, enc_v);

    // Dense per-sequence K/V in oracle layout [pos][kvh][d], plus the queries of the new tokens.
    var dense_k: [2][]f32 = undefined;
    var dense_v: [2][]f32 = undefined;
    for (0..2) |s| {
        dense_k[s] = try h.randVec(ctx[s] * n_kv * dk, 1);
        dense_v[s] = try h.randVec(ctx[s] * n_kv * dv, 1);
    }
    defer for (0..2) |s| {
        h.gpa.free(dense_k[s]);
        h.gpa.free(dense_v[s]);
    };
    const q = try h.randVec(total_new * n_head * dk, 1);
    defer h.gpa.free(q);

    // Write the cache in two steps per sequence: the old tokens, then this step's tokens.
    for (0..2) |s| {
        const n_old = ctx[s] - n_new[s];
        for ([2][2]usize{ .{ 0, n_old }, .{ n_old, ctx[s] } }) |range| {
            const n = range[1] - range[0];
            if (n == 0) continue;
            const k_new = dense_k[s][range[0] * n_kv * dk ..][0 .. n * n_kv * dk];
            const v_new = dense_v[s][range[0] * n_kv * dv ..][0 .. n * n_kv * dv];
            const slots = try h.gpa.alloc(i32, n);
            defer h.gpa.free(slots);
            for (slots, range[0]..) |*slot, p| slot.* = tables[s][p / bs] * bs + @as(i32, @intCast(p % bs));
            const k_t = try h.f32Tensor(&.{ dk, n_kv, @intCast(n) }, k_new);
            const v_t = try h.f32Tensor(&.{ dv, n_kv, @intCast(n) }, v_new);
            const slots_t = try h.i32Tensor(&.{@intCast(n)}, slots);
            try h.run(.{ .kv_write = .{ .kv = kv, .k = k_t, .v = v_t, .slots = slots_t } });
        }
        ref.roundToCache(cacheType(kv_dtype), dense_k[s], dk);
        ref.roundToCache(cacheType(kv_dtype), dense_v[s], dv);
    }

    const q_start = [_]i32{ 0, @intCast(n_new[0]), @intCast(total_new) };
    const ctx_len = [_]i32{ @intCast(ctx[0]), @intCast(ctx[1]) };
    // Entries of blocks that lie wholly before the window of the first new token are never read: the manager writes 0
    // for them (or the block was released); poison them to prove that the kernel does not touch them.
    var seen = tables;
    if (window > 0) for (0..2) |s| {
        const first_pos = ctx[s] - n_new[s];
        const lo = if (first_pos + 1 > window) first_pos + 1 - window else 0;
        for (0..lo / bs) |b| seen[s][b] = -1;
    };
    const meta: backend.AttnMeta = .{
        .n_seqs = 2,
        .q_start = try h.i32Tensor(&.{3}, &q_start),
        .ctx_len = try h.i32Tensor(&.{2}, &ctx_len),
        .block_table = try h.i32Tensor(&.{ max_blocks, 2 }, &(seen[0] ++ seen[1])),
        .window = window,
    };
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(dk)));
    const q_t = try h.f32Tensor(&.{ dk, n_head, @intCast(total_new) }, q);
    const out = try h.ws.alloc(.f32, &.{ dv * n_head, @intCast(total_new) });
    try h.run(.{ .attention = .{ .out = out, .q = q_t, .kv = kv, .meta = meta, .scale = scale, .softcap = softcap } });
    const got = try h.read(out);
    defer h.gpa.free(got);

    const want = try h.gpa.alloc(f32, got.len);
    defer h.gpa.free(want);
    var token: usize = 0;
    for (0..2) |s| for (0..n_new[s]) |i| {
        try ref.attention(h.gpa, want[token * dv * n_head ..][0 .. dv * n_head], q[token * n_head * dk ..][0 .. n_head * dk], dense_k[s], dense_v[s], ctx[s] - n_new[s] + i, .{
            .n_head = n_head,
            .n_kv = n_kv,
            .dk = dk,
            .dv = dv,
            .scale = scale,
            .softcap = softcap,
            .window = window,
        });
        token += 1;
    };
    try expectClose(want, got, 2e-5, "attention");
}

fn testAttentionRejectsBadMeta(h: *Harness) !void {
    h.ws.reset();
    const kv: backend.KVLayer = .{ .k = try h.ws.alloc(.f32, &.{ 4, 1, 8 }), .v = try h.ws.alloc(.f32, &.{ 4, 1, 8 }), .block_size = 4 };
    const q = try h.ws.alloc(.f32, &.{ 4, 1, 1 });
    const out = try h.ws.alloc(.f32, &.{ 4, 1 });
    const q_start = try h.i32Tensor(&.{2}, &.{ 0, 1 });
    const cases = [_]struct { ctx: i32, block: i32 }{
        .{ .ctx = 9, .block = 0 }, // longer than the table can address (2 blocks of 4)
        .{ .ctx = 3, .block = 2 }, // block id outside the cache
        .{ .ctx = 3, .block = -1 },
    };
    for (cases) |c| {
        const meta: backend.AttnMeta = .{
            .n_seqs = 1,
            .q_start = q_start,
            .ctx_len = try h.i32Tensor(&.{1}, &.{c.ctx}),
            .block_table = try h.i32Tensor(&.{ 2, 1 }, &.{ c.block, 1 }),
        };
        try std.testing.expectError(error.InvalidArgument, h.run(.{ .attention = .{ .out = out, .q = q, .kv = kv, .meta = meta, .scale = 1 } }));
    }
}

/// Run the whole suite against `be`.
pub fn runAll(gpa: Allocator, be: Backend) !void {
    var h = try Harness.init(gpa, be, 1 << 21);
    defer h.deinit();
    try testMatmul(&h);
    try testMatmulSharedInput(&h);
    try testGetRows(&h);
    try testRmsnorm(&h);
    try testRope(&h);
    try testElementwise(&h);
    for ([_]DType{ .f32, .f16, .bf16, .q8_0, .q4_0 }) |dtype| {
        for ([_]u32{ 0, 3, 5 }) |window| for ([_]f32{ 0, 20 }) |softcap| try testAttention(&h, dtype, window, softcap);
    }
    try testAttentionRejectsBadMeta(&h);
}

test "cpu backend conformance" {
    const be = try ui.cpu.create(std.testing.allocator);
    defer be.deinit();
    try runAll(std.testing.allocator, be);
}

test "cpu backend conformance, threaded" {
    const be = try ui.cpu.createWith(std.testing.allocator, std.testing.io, .{ .threads = 4 });
    defer be.deinit();
    try runAll(std.testing.allocator, be);
}

test "cpu backend conformance, scalar kernels" {
    const be = try ui.cpu.createWith(std.testing.allocator, std.testing.io, .{ .threads = 1, .simd = false });
    defer be.deinit();
    try runAll(std.testing.allocator, be);
}

/// One matmul on seeded random data, as the f32 result.
fn matmulOn(gpa: Allocator, be: Backend, dtype: DType, n_out: u32, n_tok: u32) ![]f32 {
    var h = try Harness.init(gpa, be, 1 << 21);
    defer h.deinit();
    const n_in = 512;
    const w = try makeWeights(&h, dtype, n_in, n_out);
    defer w.deinit(gpa);
    const x = try h.randVec(n_in * n_tok, 1);
    defer gpa.free(x);
    const w_t = try h.upload(dtype, &.{ n_in, n_out }, w.bytes);
    const x_t = try h.f32Tensor(&.{ n_in, n_tok }, x);
    const out_t = try h.ws.alloc(.f32, &.{ n_out, n_tok });
    try h.run(.{ .matmul = .{ .out = out_t, .x = x_t, .w = w_t } });
    return h.read(out_t);
}

test "matmul results do not depend on the thread count or the instruction set" {
    const gpa = std.testing.allocator;
    const configs = [_]ui.cpu.Options{
        .{ .threads = 1, .simd = false },
        .{ .threads = 1, .simd = true },
        .{ .threads = 3, .simd = true },
        .{ .threads = 4, .simd = false },
        .{ .threads = 8, .simd = true },
    };
    for (weight_dtypes) |dtype| for (matmul_shapes) |shape| {
        var results: [configs.len][]f32 = undefined;
        var made: usize = 0;
        defer for (results[0..made]) |r| gpa.free(r);
        for (configs) |cfg| {
            const be = try ui.cpu.createWith(gpa, std.testing.io, cfg);
            defer be.deinit();
            results[made] = try matmulOn(gpa, be, dtype, shape.n_out, shape.n_tok);
            made += 1;
        }
        // The integer kernels give the same bits whatever the split and the instruction set. The float formats
        // sum in a different order with and without SIMD, but not with a different number of threads.
        const integer = quant.get(dtype).dot_type != null;
        const scalar_group = [_]usize{ 0, 3 };
        const simd_group = [_]usize{ 1, 2, 4 };
        for (scalar_group[1..]) |i| try std.testing.expectEqualSlices(u32, @ptrCast(results[scalar_group[0]]), @ptrCast(results[i]));
        for (simd_group[1..]) |i| try std.testing.expectEqualSlices(u32, @ptrCast(results[simd_group[0]]), @ptrCast(results[i]));
        if (integer) try std.testing.expectEqualSlices(u32, @ptrCast(results[0]), @ptrCast(results[1]));
    };
}
