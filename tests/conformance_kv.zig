//! The KV-cache part of the backend conformance suite: `kv_write` into every cache type, and attention over the paged
//! cache with its window and softcap. `conformance.zig` runs it for each backend.
const std = @import("std");
const ui = @import("uselessinfer");
const ref = @import("ref_ops.zig");
const conformance = @import("conformance.zig");

const backend = ui.backend;
const Tensor = ui.tensor.Tensor;
const DType = ui.dtype.DType;
const quant = ui.quant;
const Harness = conformance.Harness;
const expectClose = conformance.expectClose;

fn cacheType(dtype: DType) ref.CacheType {
    return std.meta.stringToEnum(ref.CacheType, @tagName(dtype)).?;
}

/// The geometry of one attention case: two sequences of `ctx` tokens each, the last `n_new` of which are being computed.
const Shape = struct {
    ctx: [2]usize,
    n_new: [2]usize,
    block_size: u32,
    /// Entries of a sequence's block table.
    max_blocks: usize,
    /// Blocks of the cache; the ones that no sequence owns keep their garbage.
    n_blocks: usize,
    /// Coprime to `n_blocks`: the tables are `i * stride + 3` modulo `n_blocks`, scattered and interleaved.
    stride: usize,
    /// Head sizes of K and V; 0 for the small ones of the dtype (whole blocks for a quantized cache).
    dk: u32 = 0,
    dv: u32 = 0,
};

/// Every context fits one tile of keys: the cheapest case, with the window cutting into the first block.
const short_shape: Shape = .{ .ctx = .{ 11, 7 }, .n_new = .{ 5, 3 }, .block_size = 4, .max_blocks = 4, .n_blocks = 16, .stride = 5 };

/// Contexts of 197 and 83 tokens: a backend that processes the keys in tiles or splits them among workers has to
/// combine partial softmaxes, here with several tiles per worker, a worker without any, and a ragged last tile.
const long_shape: Shape = .{ .ctx = .{ 197, 83 }, .n_new = .{ 4, 2 }, .block_size = 16, .max_blocks = 16, .n_blocks = 40, .stride = 7 };

/// Runs of new tokens as long as a prefill chunk, which the matrix-unit kernel of a GPU backend takes (32 or more per
/// sequence): the groups of 32 tokens are partly filled (40 = 32 + 8, 33 = 32 + 1), the keys span several tiles, and the
/// windows start inside tiles.
const prefill_shape: Shape = .{ .ctx = .{ 70, 45 }, .n_new = .{ 40, 33 }, .block_size = 16, .max_blocks = 8, .n_blocks = 17, .stride = 5 };

/// A prefill chunk and a run of three tokens in one step, as the engine makes when decoding runs next to a prefill: a
/// backend with two kernels has to give every sequence to exactly one of them.
const mixed_shape: Shape = .{ .ctx = .{ 70, 45 }, .n_new = .{ 40, 3 }, .block_size = 16, .max_blocks = 8, .n_blocks = 17, .stride = 5 };

/// The edges of the matrix-unit kernel: one group that is exactly full and is the whole context of its sequence, next to
/// a sequence one token short of a group; then two full groups next to 32 + 1.
const edge_shape: Shape = .{ .ctx = .{ 32, 80 }, .n_new = .{ 32, 31 }, .block_size = 16, .max_blocks = 8, .n_blocks = 17, .stride = 5 };
const groups_shape: Shape = .{ .ctx = .{ 64, 96 }, .n_new = .{ 64, 33 }, .block_size = 16, .max_blocks = 8, .n_blocks = 17, .stride = 5 };

/// The same with the longer run second: the number of groups of a step is that of its longest run, wherever it is.
const mixed_swapped: Shape = .{ .ctx = .{ 45, 70 }, .n_new = .{ 3, 40 }, .block_size = 16, .max_blocks = 8, .n_blocks = 17, .stride = 5 };
const groups_swapped: Shape = .{ .ctx = .{ 80, 64 }, .n_new = .{ 32, 64 }, .block_size = 16, .max_blocks = 8, .n_blocks = 17, .stride = 5 };

fn withHeads(shape: Shape, dk: u32, dv: u32) Shape {
    var wide = shape;
    wide.dk = dk;
    wide.dv = dv;
    return wide;
}

fn testAttention(h: *Harness, kv_dtype: DType, shape: Shape, window: u32, softcap: f32) !void {
    try h.fresh();
    const n_head = 6;
    const n_kv = 2;
    // The quantized formats need rows of whole blocks of 32 values.
    const quantized = kv_dtype.blockElems() > 1;
    const dk: u32 = if (shape.dk > 0) shape.dk else if (quantized) 32 else 16;
    const dv: u32 = if (shape.dv > 0) shape.dv else if (quantized) 64 else 8;
    const bs: usize = shape.block_size;
    const n_slots: u32 = @intCast(shape.n_blocks * bs);
    const max_blocks = shape.max_blocks;
    const ctx = shape.ctx;
    const n_new = shape.n_new;
    errdefer std.debug.print("attention case: cache {s}, ctx {any}, new {any}, dk {d}, dv {d}, window {d}, softcap {d}\n", .{
        @tagName(kv_dtype), ctx, n_new, dk, dv, window, softcap,
    });
    const total_new = n_new[0] + n_new[1];
    // Physical blocks of each sequence (`max_blocks` entries each, one sequence after the other).
    const tables = try h.gpa.alloc(i32, 2 * max_blocks);
    defer h.gpa.free(tables);
    for (tables, 0..) |*block, i| block.* = @intCast((i * shape.stride + 3) % shape.n_blocks);

    const kv: backend.KVLayer = .{
        .k = try h.ws.alloc(kv_dtype, &.{ dk, n_kv, n_slots }),
        .v = try h.ws.alloc(kv_dtype, &.{ dv, n_kv, n_slots }),
        .block_size = shape.block_size,
    };
    // Fill the whole cache with garbage so reads of slots that are not mapped would show up: a stray key dominates the
    // softmax; a stray value that has weight zero still poisons the sum when it is NaN (the quantizers cannot hold one).
    const garbage_k = try h.gpa.alloc(f32, dk * n_kv * n_slots);
    defer h.gpa.free(garbage_k);
    const garbage_v = try h.gpa.alloc(f32, dv * n_kv * n_slots);
    defer h.gpa.free(garbage_v);
    @memset(garbage_k, 1000);
    @memset(garbage_v, if (quantized) -1000 else std.math.nan(f32));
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
    // Large queries make the softmax peaked, so that a wrongly combined partial result cannot hide in the noise.
    const q = try h.randVec(total_new * n_head * dk, 2);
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
            for (slots, range[0]..) |*slot, p| slot.* = tables[s * max_blocks + p / bs] * @as(i32, @intCast(bs)) + @as(i32, @intCast(p % bs));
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
    const seen = try h.gpa.dupe(i32, tables);
    defer h.gpa.free(seen);
    if (window > 0) for (0..2) |s| {
        const first_pos = ctx[s] - n_new[s];
        const lo = if (first_pos + 1 > window) first_pos + 1 - window else 0;
        for (0..lo / bs) |b| seen[s * max_blocks + b] = -1;
    };
    const meta: backend.AttnMeta = .{
        .n_seqs = 2,
        .q_start = try h.i32Tensor(&.{3}, &q_start),
        .ctx_len = try h.i32Tensor(&.{2}, &ctx_len),
        .block_table = try h.i32Tensor(&.{ @intCast(max_blocks), 2 }, seen),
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
    try h.fresh();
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

/// Attention over every cache type, short and long contexts, prefill-sized runs, with and without a window and a softcap,
/// other head sizes, and the rejection of bad metadata. The long windows end inside a block (40, 100 of 197) and span one
/// to four tiles of keys; the prefill ones (20, 50 of 70) cut into the tiles.
pub fn testAttentionAll(h: *Harness) !void {
    for ([_]DType{ .f32, .f16, .bf16, .q8_0, .q4_0 }) |dtype| {
        for ([_]u32{ 0, 3, 5 }) |window| for ([_]f32{ 0, 20 }) |softcap| try testAttention(h, dtype, short_shape, window, softcap);
        for ([_]u32{ 0, 40, 100 }) |window| for ([_]f32{ 0, 20 }) |softcap| try testAttention(h, dtype, long_shape, window, softcap);
        if (!h.cfg.prefill_attention) continue;
        for ([_]Shape{ prefill_shape, mixed_shape, edge_shape, groups_shape, mixed_swapped, groups_swapped }) |shape| {
            for ([_]u32{ 0, 20, 50 }) |window| for ([_]f32{ 0, 20 }) |softcap| try testAttention(h, dtype, shape, window, softcap);
        }
        // Heads that make the matrix-unit kernel pick another tile of keys (32, 16 or 8), and different sizes of K and V;
        // a plain and a quantized cache are enough (the types are covered above).
        if (dtype != .f32 and dtype != .q8_0) continue;
        const heads = [_][2]u32{ .{ 64, 64 }, .{ 128, 128 }, .{ 192, 128 }, .{ 256, 192 }, .{ 96, 32 } };
        for (heads) |hd| for ([_]Shape{ prefill_shape, mixed_shape }) |shape| {
            for ([_]u32{ 0, 20 }) |window| for ([_]f32{ 0, 20 }) |softcap| try testAttention(h, dtype, withHeads(shape, hd[0], hd[1]), window, softcap);
        };
    }
    try testAttentionRejectsBadMeta(h);
}

/// The scale of a quantized block: values may differ from the oracle by this much at most (one step), which happens
/// only when a value sits on the edge between two quants and the two implementations round their scales differently.
fn stepOf(dtype: DType, block: []const f32) f32 {
    var amax: f32 = 0;
    for (block) |x| amax = @max(amax, @abs(x));
    return switch (dtype) {
        .q8_0 => amax / 127,
        .q4_0 => amax / 8,
        else => 0,
    };
}

/// `kv_write` alone: every token lands in the slot it names, in every cache type; the slots that are not named keep
/// their bytes; what was written decodes to what an independent oracle says the cache holds (or, where a value sits on
/// the edge between two quants, to the next quant).
pub fn testKvWrite(h: *Harness) !void {
    const types = [_][2]DType{
        .{ .f32, .f32 },   .{ .f16, .f16 },  .{ .bf16, .bf16 }, .{ .q8_0, .q8_0 },
        .{ .q4_0, .q4_0 }, .{ .f16, .q4_0 }, .{ .q8_0, .f32 },
    };
    const dk = 64;
    const dv = 32;
    const n_kv = 3;
    const n_slots = 16;
    const slots = [_]i32{ 7, 0, 12, 3, 9 };
    const n_tok = slots.len;
    for (types) |pair| {
        try h.fresh();
        const kv: backend.KVLayer = .{
            .k = try h.ws.alloc(pair[0], &.{ dk, n_kv, n_slots }),
            .v = try h.ws.alloc(pair[1], &.{ dv, n_kv, n_slots }),
            .block_size = 4,
        };
        const dims = [2]u32{ dk, dv };
        const caches = [2]Tensor{ kv.k, kv.v };
        // A sentinel everywhere, so that a write outside the named slots shows up.
        for (caches) |c| {
            const sentinel = try h.gpa.alloc(u8, c.nbytes());
            defer h.gpa.free(sentinel);
            @memset(sentinel, 0xA5);
            try h.be.uploadTensor(c, sentinel);
        }
        const k = try h.randVec(dk * n_kv * n_tok, 3);
        defer h.gpa.free(k);
        const v = try h.randVec(dv * n_kv * n_tok, 3);
        defer h.gpa.free(v);
        const inputs = [2][]f32{ k, v };
        const k_t = try h.f32Tensor(&.{ dk, n_kv, n_tok }, k);
        const v_t = try h.f32Tensor(&.{ dv, n_kv, n_tok }, v);
        const slots_t = try h.i32Tensor(&.{n_tok}, &slots);
        try h.run(.{ .kv_write = .{ .kv = kv, .k = k_t, .v = v_t, .slots = slots_t } });

        for (0..2) |side| {
            const c = caches[side];
            const dtype = c.dtype;
            const d = dims[side];
            const bytes = try h.gpa.alloc(u8, c.nbytes());
            defer h.gpa.free(bytes);
            try h.be.downloadTensor(c, bytes);
            const fmt = quant.get(dtype);
            const row_bytes = c.nb[1];
            var differing: usize = 0;
            var total: usize = 0;
            for (0..n_slots) |slot| for (0..n_kv) |head| {
                const row = bytes[slot * c.nb[2] + head * row_bytes ..][0..row_bytes];
                const named = std.mem.indexOfScalar(i32, &slots, @intCast(slot));
                if (named == null) {
                    for (row) |b| try std.testing.expectEqual(@as(u8, 0xA5), b);
                    continue;
                }
                const t = named.?;
                const src = inputs[side][(t * n_kv + head) * d ..][0..d];
                const want = try h.gpa.dupe(f32, src);
                defer h.gpa.free(want);
                ref.roundToCache(cacheType(dtype), want, d);
                const got = try h.gpa.alloc(f32, d);
                defer h.gpa.free(got);
                fmt.dequantRow(row.ptr, got.ptr, d);
                for (0..d) |i| {
                    const block = src[i / 32 * 32 ..][0..32];
                    const slack = if (dtype.isQuantized()) stepOf(dtype, block) * 1.01 else 0;
                    const diff = @abs(got[i] - want[i]);
                    total += 1;
                    if (diff > 1e-6 * (@abs(want[i]) + 1)) differing += 1;
                    if (diff > slack + 1e-6 * (@abs(want[i]) + 1)) {
                        std.debug.print("kv_write {t}: slot {d} head {d} element {d}: want {d}, got {d}\n", .{ dtype, slot, head, i, want[i], got[i] });
                        return error.TestExpectedApproxEq;
                    }
                }
            };
            // Edge cases are rare: nearly everything must be exactly what the oracle says.
            try std.testing.expect(differing * 100 <= total);
        }
    }

    // A slot outside the cache is rejected, and nothing is written.
    try h.fresh();
    const kv: backend.KVLayer = .{ .k = try h.ws.alloc(.f16, &.{ 32, 1, 4 }), .v = try h.ws.alloc(.f16, &.{ 32, 1, 4 }), .block_size = 4 };
    const x = try h.f32Tensor(&.{ 32, 1, 1 }, &([_]f32{1} ** 32));
    for ([_]i32{ 4, -1 }) |bad| {
        const slot_t = try h.i32Tensor(&.{1}, &.{bad});
        try std.testing.expectError(error.InvalidArgument, h.run(.{ .kv_write = .{ .kv = kv, .k = x, .v = x, .slots = slot_t } }));
    }
}
