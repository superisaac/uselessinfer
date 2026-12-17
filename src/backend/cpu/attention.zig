//! KV-cache writes and causal attention over a block-table addressed cache.
//!
//! Attention is computed per (token, head) item with an online softmax. With vectors on, the keys of an item are
//! visited in tiles: the scores of a tile come first, the tile maximum rescales the running sums when it raises the
//! maximum, the weights of the whole tile come from one vector `exp`, and the values are accumulated with the
//! partial sums held in registers across the tile. With vectors off (`--simd off`), or for cache types other than
//! f16 and f32, one key at a time is processed with the scalar kernels of the cache's formats: the reference.
//!
//! Items are independent of each other, so they are spread over the threads when there is enough work, and the
//! result does not depend on the thread count.
const std = @import("std");
const backend = @import("../backend.zig");
const quant = @import("../../quant/formats.zig");
const simd = @import("../../core/simd.zig");
const common = @import("common.zig");

const require = common.require;
const Context = common.Context;
const Tensor = backend.Tensor;

const L = simd.f32_lanes;
const Vec = @Vector(L, f32);

/// Keys per tile of the vector kernel.
const tile = 128;
comptime {
    std.debug.assert(tile % L == 0);
}
/// Below this many multiply-adds an attention op runs on the calling thread: waking the pool costs about as much.
const parallel_min_macs = 1 << 18;
/// Chunks per thread; several, because the items of later tokens see longer contexts and cost more.
const chunks_per_thread = 8;

pub fn kvWrite(o: common.Payload("kv_write")) common.Error!void {
    const kv = o.kv;
    const k = o.k;
    const v = o.v;
    try require(k.dtype == .f32 and v.dtype == .f32 and k.nb[0] == 4 and v.nb[0] == 4);
    try require(o.slots.dtype == .i32 and o.slots.nb[0] == 4);
    const n_tok = o.slots.ne[0];
    try require(k.ne[0] == kv.k.ne[0] and k.ne[1] == kv.k.ne[1] and k.ne[2] == n_tok);
    try require(v.ne[0] == kv.v.ne[0] and v.ne[1] == kv.v.ne[1] and v.ne[2] == n_tok);
    try require(kv.k.ne[1] == kv.v.ne[1] and kv.k.ne[2] == kv.v.ne[2]);
    const encodeK = quant.get(kv.k.dtype).quantizeRow orelse return error.Unsupported;
    const encodeV = quant.get(kv.v.dtype).quantizeRow orelse return error.Unsupported;
    const slots = o.slots.i32s();
    for (0..n_tok) |t| {
        const slot = slots[t];
        try require(slot >= 0 and slot < kv.k.ne[2]);
        for (0..kv.k.ne[1]) |h| {
            encodeK(k.rowF32(h, t, 0), kv.k.row(h, @intCast(slot), 0), k.ne[0]);
            encodeV(v.rowF32(h, t, 0), kv.v.row(h, @intCast(slot), 0), v.ne[0]);
        }
    }
}

/// Everything the chunk functions need, validated before the first chunk runs.
const Job = struct {
    q: Tensor,
    out: Tensor,
    k_data: [*]const u8,
    v_data: [*]const u8,
    /// Bytes between the rows of two kv heads, and between two cache slots, in K and in V.
    k_head: usize,
    k_slot: usize,
    v_head: usize,
    v_slot: usize,
    /// The scalar kernels of the cache formats (the reference path).
    dot_k: quant.DotF32Fn,
    dequant_v: *const fn (src: [*]const u8, dst: [*]f32, n: usize) void,
    q_start: [*]const i32,
    ctx_len: [*]const i32,
    table: [*]const i32,
    max_blocks: usize,
    n_seqs: usize,
    n_head: usize,
    n_tok: usize,
    dk: usize,
    dv: usize,
    /// Query heads per kv head.
    group: usize,
    block_size: usize,
    window: usize,
    scale: f32,
    softcap: f32,
    items_per_chunk: usize,
    n_chunks: usize,

    /// Where token `t` sits in its sequence; null for a token that no sequence covers (its output is not written).
    fn span(j: *const Job, t: usize) ?Span {
        for (0..j.n_seqs) |s| {
            const first: usize = @intCast(j.q_start[s]);
            const end: usize = @intCast(j.q_start[s + 1]);
            if (t >= first and t < end) {
                const pos = @as(usize, @intCast(j.ctx_len[s])) - (end - first) + (t - first);
                return .{ .blocks = j.table + s * j.max_blocks, .pos = pos, .lo = windowStart(pos, j.window) };
            }
        }
        return null;
    }
};

/// The keys `lo ..= pos` of one token, and the cache blocks of its sequence.
const Span = struct { blocks: [*]const i32, pos: usize, lo: usize };

/// The oldest key a token at `pos` attends to (`window == 0`: all of them).
fn windowStart(pos: usize, window: usize) usize {
    return if (window > 0 and pos + 1 > window) pos + 1 - window else 0;
}

pub fn attention(cx: *const Context, o: common.Payload("attention")) common.Error!void {
    const q = o.q;
    const out = o.out;
    const kv = o.kv;
    const meta = o.meta;
    try require(q.dtype == .f32 and out.dtype == .f32 and q.nb[0] == 4 and out.nb[0] == 4);
    const dk = q.ne[0];
    const n_head = q.ne[1];
    const n_tok = q.ne[2];
    const n_kv = kv.k.ne[1];
    const dv = kv.v.ne[0];
    const n_slots = kv.k.ne[2];
    try require(kv.k.ne[0] == dk and kv.v.ne[1] == n_kv and kv.v.ne[2] == n_slots and q.ne[3] == 1);
    try require(n_kv > 0 and n_head % n_kv == 0 and dv <= common.max_head_dim and kv.block_size > 0);
    try require(out.ne[0] == dv * n_head and out.ne[1] == n_tok and out.ne[2] == 1 and out.ne[3] == 1);
    try require(meta.q_start.dtype == .i32 and meta.ctx_len.dtype == .i32 and meta.block_table.dtype == .i32);
    try require(meta.q_start.ne[0] == meta.n_seqs + 1 and meta.ctx_len.ne[0] == meta.n_seqs and meta.block_table.ne[1] == meta.n_seqs);
    try require(meta.block_table.isContiguous());

    const q_start = meta.q_start.i32s();
    const ctx_len = meta.ctx_len.i32s();
    const table = meta.block_table.i32s();
    const max_blocks = meta.block_table.ne[0];
    const bs: usize = kv.block_size;
    const window: usize = meta.window;

    // Validate every sequence before any chunk runs (a chunk cannot report an error), and count the work.
    var keys: usize = 0;
    for (0..meta.n_seqs) |s| {
        try require(q_start[s] >= 0 and q_start[s] <= q_start[s + 1] and q_start[s + 1] <= n_tok and ctx_len[s] >= 0);
        const n_new: usize = @intCast(q_start[s + 1] - q_start[s]);
        const ctx: usize = @intCast(ctx_len[s]);
        try require(n_new <= ctx and ctx <= max_blocks * bs);
        if (n_new == 0) continue;
        // Only the blocks that are read have to be valid: a sliding window may have released the old ones.
        const pos0 = ctx - n_new;
        const blocks = table + s * max_blocks;
        for (windowStart(pos0, window) / bs..(ctx - 1) / bs + 1) |b| {
            try require(blocks[b] >= 0 and (@as(usize, @intCast(blocks[b])) + 1) * bs <= n_slots);
        }
        for (pos0..ctx) |pos| keys += pos + 1 - windowStart(pos, window);
    }
    const n_items = n_tok * n_head;
    if (n_items == 0) return;

    const kfmt = quant.get(kv.k.dtype);
    const vfmt = quant.get(kv.v.dtype);
    var job: Job = .{
        .q = q,
        .out = out,
        .k_data = kv.k.data(),
        .v_data = kv.v.data(),
        .k_head = kv.k.nb[1],
        .k_slot = kv.k.nb[2],
        .v_head = kv.v.nb[1],
        .v_slot = kv.v.nb[2],
        .dot_k = kfmt.dotF32,
        .dequant_v = vfmt.dequantRow,
        .q_start = q_start,
        .ctx_len = ctx_len,
        .table = table,
        .max_blocks = max_blocks,
        .n_seqs = meta.n_seqs,
        .n_head = n_head,
        .n_tok = n_tok,
        .dk = dk,
        .dv = dv,
        .group = n_head / n_kv,
        .block_size = bs,
        .window = window,
        .scale = o.scale,
        .softcap = o.softcap,
        .items_per_chunk = n_items,
        .n_chunks = 1,
    };
    if (cx.nThreads() > 1 and keys * n_head * (dk + dv) >= parallel_min_macs) {
        job.n_chunks = @min(n_items, chunks_per_thread * cx.nThreads());
        job.items_per_chunk = common.ceilDiv(n_items, job.n_chunks);
        job.n_chunks = common.ceilDiv(n_items, job.items_per_chunk);
    }

    if (cx.simd) {
        switch (kv.k.dtype) {
            .f16 => switch (kv.v.dtype) {
                .f16 => return cx.parallelFor(job.n_chunks, job, Chunk(f16, f16).run),
                .f32 => return cx.parallelFor(job.n_chunks, job, Chunk(f16, f32).run),
                else => {},
            },
            .f32 => switch (kv.v.dtype) {
                .f16 => return cx.parallelFor(job.n_chunks, job, Chunk(f32, f16).run),
                .f32 => return cx.parallelFor(job.n_chunks, job, Chunk(f32, f32).run),
                else => {},
            },
            else => {},
        }
    }
    cx.parallelFor(job.n_chunks, job, Chunk(null, null).run);
}

/// The chunk function for caches of element types `K` and `V`; `null` is the scalar reference for any cache format.
fn Chunk(comptime K: ?type, comptime V: ?type) type {
    return struct {
        fn run(j: Job, chunk: usize) void {
            // Later tokens see longer contexts and cost more: hand them out first.
            const first = (j.n_chunks - 1 - chunk) * j.items_per_chunk;
            const last = @min(first + j.items_per_chunk, j.n_tok * j.n_head);
            var t = first / j.n_head;
            var h = first % j.n_head;
            var sp = j.span(t);
            for (first..last) |_| {
                if (sp) |s| {
                    const qv = j.q.rowF32(h, t, 0);
                    const dst = j.out.rowF32(t, 0, 0) + h * j.dv;
                    const kvh = h / j.group;
                    if (K) |k_type| {
                        itemVector(k_type, V.?, &j, qv, kvh, s, dst);
                    } else {
                        itemScalar(&j, qv, kvh, s, dst);
                    }
                }
                h += 1;
                if (h == j.n_head) {
                    h = 0;
                    t += 1;
                    sp = j.span(t);
                }
            }
        }
    };
}

/// One key at a time, with the scalar kernels of the cache formats.
fn itemScalar(j: *const Job, qv: [*]const f32, kvh: usize, s: Span, dst: [*]f32) void {
    var acc: [common.max_head_dim]f32 = undefined;
    var vtmp: [common.max_head_dim]f32 = undefined;
    @memset(acc[0..j.dv], 0);
    var m: f32 = -std.math.inf(f32);
    var l: f32 = 0;
    for (s.lo..s.pos + 1) |key| {
        const slot = @as(usize, @intCast(s.blocks[key / j.block_size])) * j.block_size + key % j.block_size;
        var score = j.dot_k(j.k_data + kvh * j.k_head + slot * j.k_slot, qv, j.dk) * j.scale;
        if (j.softcap > 0) score = j.softcap * std.math.tanh(score / j.softcap);
        if (score > m) {
            const correction = simd.expf(m - score);
            for (acc[0..j.dv]) |*a| a.* *= correction;
            l *= correction;
            m = score;
        }
        const weight = simd.expf(score - m);
        l += weight;
        j.dequant_v(j.v_data + kvh * j.v_head + slot * j.v_slot, &vtmp, j.dv);
        for (0..j.dv) |d| acc[d] += weight * vtmp[d];
    }
    for (0..j.dv) |d| dst[d] = acc[d] / l;
}

/// Tiles of keys with vector kernels; `K` and `V` are the element types of the cache (f16 or f32).
fn itemVector(comptime K: type, comptime V: type, j: *const Job, qv: [*]const f32, kvh: usize, s: Span, dst: [*]f32) void {
    var acc: [common.max_head_dim]f32 = undefined;
    var scores: [tile]f32 = undefined;
    var slots: [tile]usize = undefined;
    @memset(acc[0..j.dv], 0);
    const k_base = j.k_data + kvh * j.k_head;
    const v_base = j.v_data + kvh * j.v_head;
    var m: f32 = -std.math.inf(f32);
    var l: f32 = 0;
    var start = s.lo;
    while (start <= s.pos) {
        const n = @min(tile, s.pos + 1 - start);
        gatherSlots(j, s.blocks, start, n, &slots);
        var tile_max: f32 = -std.math.inf(f32);
        for (slots[0..n], 0..) |slot, u| {
            var score = dot(K, k_base + slot * j.k_slot, qv, j.dk) * j.scale;
            if (j.softcap > 0) score = j.softcap * std.math.tanh(score / j.softcap);
            scores[u] = score;
            tile_max = @max(tile_max, score);
        }
        if (tile_max > m) {
            const correction = simd.expf(m - tile_max);
            scaleInto(acc[0..j.dv], acc[0..j.dv], correction);
            l *= correction;
            m = tile_max;
        }
        // The weights of the whole tile; the unused lanes of the last vector get weight zero.
        const n_vec = common.ceilDiv(n, L);
        @memset(scores[n .. n_vec * L], -std.math.inf(f32));
        const mv: Vec = @splat(m);
        var sum: Vec = @splat(0);
        for (0..n_vec) |v| {
            const x: Vec = scores[v * L ..][0..L].*;
            const w = simd.expV(L, x - mv);
            scores[v * L ..][0..L].* = w;
            sum += w;
        }
        l += @reduce(.Add, sum);
        accumulate(V, j, &acc, scores[0..n], slots[0..n], v_base);
        start += n;
    }
    scaleInto(dst[0..j.dv], acc[0..j.dv], 1 / l);
}

/// The cache slots of the keys `start .. start + n`, found block run by block run.
fn gatherSlots(j: *const Job, blocks: [*]const i32, start: usize, n: usize, slots: *[tile]usize) void {
    var u: usize = 0;
    while (u < n) {
        const key = start + u;
        const in_block = key % j.block_size;
        const run = @min(j.block_size - in_block, n - u);
        const base = @as(usize, @intCast(blocks[key / j.block_size])) * j.block_size + in_block;
        for (0..run) |r| slots[u + r] = base + r;
        u += run;
    }
}

inline fn loadVec(comptime T: type, p: [*]const T) Vec {
    if (T == f32) return p[0..L].*;
    return @floatCast(@as(@Vector(L, T), p[0..L].*));
}

/// Dot product of one cache row of `n` elements with an f32 vector.
fn dot(comptime T: type, row: [*]const u8, q: [*]const f32, n: usize) f32 {
    const p: [*]const T = @ptrCast(@alignCast(row));
    var a: [4]Vec = .{ @splat(0), @splat(0), @splat(0), @splat(0) };
    var i: usize = 0;
    while (i + 4 * L <= n) : (i += 4 * L) {
        inline for (0..4) |u| {
            const qq: Vec = q[i + u * L ..][0..L].*;
            a[u] = @mulAdd(Vec, loadVec(T, p + i + u * L), qq, a[u]);
        }
    }
    var v = (a[0] + a[1]) + (a[2] + a[3]);
    while (i + L <= n) : (i += L) {
        const qq: Vec = q[i..][0..L].*;
        v = @mulAdd(Vec, loadVec(T, p + i), qq, v);
    }
    var sum = @reduce(.Add, v);
    while (i < n) : (i += 1) sum += @as(f32, p[i]) * q[i];
    return sum;
}

/// `acc += sum_k w[k] * V[slots[k]]`, one group of dimensions at a time so that the partial sums stay in registers
/// while the loop runs over the keys.
fn accumulate(comptime V: type, j: *const Job, acc: *[common.max_head_dim]f32, w: []const f32, slots: []const usize, v_base: [*]const u8) void {
    var d: usize = 0;
    while (d + 4 * L <= j.dv) : (d += 4 * L) axpyGroup(V, 4, acc, d, w, slots, v_base, j.v_slot);
    while (d + L <= j.dv) : (d += L) axpyGroup(V, 1, acc, d, w, slots, v_base, j.v_slot);
    while (d < j.dv) : (d += 1) {
        var sum = acc[d];
        for (w, slots) |wk, slot| {
            const row: [*]const V = @ptrCast(@alignCast(v_base + slot * j.v_slot));
            sum += wk * @as(f32, row[d]);
        }
        acc[d] = sum;
    }
}

fn axpyGroup(comptime V: type, comptime nv: usize, acc: [*]f32, d0: usize, w: []const f32, slots: []const usize, v_base: [*]const u8, slot_bytes: usize) void {
    var a: [nv]Vec = undefined;
    inline for (0..nv) |u| a[u] = acc[d0 + u * L ..][0..L].*;
    for (w, slots) |wk, slot| {
        const row: [*]const V = @ptrCast(@alignCast(v_base + slot * slot_bytes));
        const wv: Vec = @splat(wk);
        inline for (0..nv) |u| a[u] = @mulAdd(Vec, wv, loadVec(V, row + d0 + u * L), a[u]);
    }
    inline for (0..nv) |u| acc[d0 + u * L ..][0..L].* = a[u];
}

/// `dst = src * c`; the two may be the same slice.
fn scaleInto(dst: []f32, src: []const f32, c: f32) void {
    const cv: Vec = @splat(c);
    var i: usize = 0;
    while (i + L <= dst.len) : (i += L) {
        const x: Vec = src[i..][0..L].*;
        dst[i..][0..L].* = x * cv;
    }
    while (i < dst.len) : (i += 1) dst[i] = src[i] * c;
}
