//! kv_write and attention on the GPU.
const std = @import("std");
const backend = @import("../../backend.zig");
const params = @import("../params.zig");
const encode = @import("../encode.zig");

const Encoder = encode.Encoder;
const Error = backend.Error;
const DType = @import("../../../core/dtype.zig").DType;
const Payload = encode.Payload;
const Tensor = backend.Tensor;
const require = encode.require;

/// The element types a cache may have.
fn cacheType(d: DType) bool {
    return switch (d) {
        .f32, .f16, .bf16, .q8_0, .q4_0 => true,
        else => false,
    };
}

pub fn supportsKvWrite(o: Payload(.kv_write)) bool {
    return o.k.dtype == .f32 and o.v.dtype == .f32 and o.k.nb[0] == 4 and o.v.nb[0] == 4 and o.slots.dtype == .i32 and
        cacheType(o.kv.k.dtype) and cacheType(o.kv.v.dtype);
}

pub fn kvWrite(e: *Encoder, o: Payload(.kv_write)) Error!void {
    const kv = o.kv;
    const k = o.k;
    const v = o.v;
    try require(k.dtype == .f32 and v.dtype == .f32 and k.nb[0] == 4 and v.nb[0] == 4);
    try require(o.slots.dtype == .i32 and o.slots.nb[0] == 4);
    const n_tok = o.slots.ne[0];
    try require(k.ne[0] == kv.k.ne[0] and k.ne[1] == kv.k.ne[1] and k.ne[2] == n_tok);
    try require(v.ne[0] == kv.v.ne[0] and v.ne[1] == kv.v.ne[1] and v.ne[2] == n_tok);
    try require(kv.k.ne[1] == kv.v.ne[1] and kv.k.ne[2] == kv.v.ne[2]);
    try require(cacheType(kv.k.dtype) and cacheType(kv.v.dtype));
    const slots = o.slots.i32s();
    for (0..n_tok) |t| try require(slots[t] >= 0 and slots[t] < kv.k.ne[2]);
    if (n_tok == 0) return;
    try writeOne(e, k, kv.k, o.slots);
    try writeOne(e, v, kv.v, o.slots);
}

/// One of K and V: every token's heads into the cache.
fn writeOne(e: *Encoder, src: Tensor, cache: Tensor, slots: Tensor) Error!void {
    const n_tok = slots.ne[0];
    const pipe = try e.use("kv_write", &.{params.fc(.dtype, @intFromEnum(cache.dtype))});
    e.bind(0, src);
    e.bind(1, slots);
    e.bind(2, cache);
    e.args(3, params.KvWrite{
        .hd = src.ne[0],
        .n_kv = src.ne[1],
        .src_nb1 = if (src.ne[1] > 1) @intCast(src.nb[1]) else 0,
        .src_nb2 = if (n_tok > 1) @intCast(src.nb[2]) else 0,
        .dst_nb1 = if (cache.ne[1] > 1) @intCast(cache.nb[1]) else 0,
        .dst_nb2 = @intCast(cache.nb[2]),
    });
    const units: u32 = src.ne[0] / cache.dtype.blockElems() * src.ne[1];
    const tx = @min(units, @min(pipe.max_threads, 256));
    e.dispatch(.{ .x = encode.ceilDiv(units, tx), .y = n_tok }, .{ .x = tx });
}

/// Simdgroups per threadgroup of the attention kernel (the shader's ASG).
const attn_simdgroups = 4;
/// The largest head size the kernel handles (its accumulators and tiles are sized for it).
const max_head_dim = 512;

/// A sequence with at least this many new tokens in a step is handled by `attention_mm` (on the matrix units, a group of
/// tokens at a time); the others, like the one token of a decode step, by the per-token kernel. Below a full group the
/// matrix kernel has too few threadgroups to fill the GPU over a long context (a prefill of 2048 in chunks of 16 tokens runs
/// 12% slower on it, in chunks of 32 as fast, of 64 27% faster, of 128 66% faster).
const mm_min_new = 32;
/// Tokens of a threadgroup of `attention_mm`: a simdgroup takes 8.
const mm_rows = attn_simdgroups * 8;
/// The widest heads `attention_mm` takes (its fragments live in registers).
const mm_max_head_dim = 256;
/// The threadgroup memory it should use: the less a threadgroup takes, the more of them a core runs at once, and the
/// better they hide each other's waits (tiles of 16 keys with 64-wide heads, 11 KB, are 13% faster in a prefill than tiles
/// of 32, 21 KB), and the most it may use (the limit is 32 KB), which very wide heads need even for the smallest tile.
const mm_memory_wanted = 12 * 1024;
const mm_memory_max = 30 * 1024;

/// Threadgroup memory of `attention_mm` with tiles of `kt` keys: the K and V tiles, and per simdgroup the scores
/// (8 x kt) and an 8 x 8 matrix.
fn mmMemory(kt: u32, dk: u32, dv: u32) usize {
    return (kt * (dk + dv) + attn_simdgroups * (8 * kt + 64)) * @sizeOf(f32);
}

/// The keys per tile of `attention_mm`: the largest of 32, 16 and 8 whose memory is within what is wanted, else 8 if that
/// fits at all; null for heads the kernel does not take.
fn mmTile(dk: u32, dv: u32, k_type: DType, v_type: DType) ?u32 {
    if (dk % 8 != 0 or dv % 8 != 0 or dk > mm_max_head_dim or dv > mm_max_head_dim) return null;
    if (dk % k_type.blockElems() != 0 or dv % v_type.blockElems() != 0) return null;
    var kt: u32 = 32;
    while (kt > 8) : (kt /= 2) {
        if (mmMemory(kt, dk, dv) <= mm_memory_wanted) return kt;
    }
    return if (mmMemory(8, dk, dv) <= mm_memory_max) 8 else null;
}

pub fn supportsAttention(o: Payload(.attention)) bool {
    const dk = o.q.ne[0];
    const dv = o.kv.v.ne[0];
    return o.q.dtype == .f32 and o.out.dtype == .f32 and o.q.nb[0] == 4 and o.out.nb[0] == 4 and
        cacheType(o.kv.k.dtype) and cacheType(o.kv.v.dtype) and dk % 4 == 0 and dk <= max_head_dim and dv <= max_head_dim and
        o.meta.q_start.dtype == .i32 and o.meta.ctx_len.dtype == .i32 and o.meta.block_table.dtype == .i32;
}

/// What a check of the attention metadata covered, to skip the same check in the next layer.
pub const Checked = struct {
    meta: backend.AttnMeta,
    n_tok: u32,
    n_slots: u32,
    block_size: u32,
    /// The most new tokens of one sequence, and whether some sequence has some but too few for `attention_mm`.
    max_new: u32 = 0,
    has_small: bool = false,

    fn sameTensor(a: Tensor, b: Tensor) bool {
        return a.buf == b.buf and a.off == b.off and a.dtype == b.dtype and std.mem.eql(u32, &a.ne, &b.ne) and std.mem.eql(usize, &a.nb, &b.nb);
    }

    fn same(a: Checked, b: Checked) bool {
        return a.n_tok == b.n_tok and a.n_slots == b.n_slots and a.block_size == b.block_size and a.meta.n_seqs == b.meta.n_seqs and
            a.meta.window == b.meta.window and sameTensor(a.meta.q_start, b.meta.q_start) and
            sameTensor(a.meta.ctx_len, b.meta.ctx_len) and sameTensor(a.meta.block_table, b.meta.block_table);
    }
};

pub fn attention(e: *Encoder, o: Payload(.attention)) Error!void {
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
    try require(n_kv > 0 and n_head % n_kv == 0 and kv.block_size > 0);
    try require(dk <= max_head_dim and dv <= max_head_dim and dk % 4 == 0);
    try require(out.ne[0] == dv * n_head and out.ne[1] == n_tok and out.ne[2] == 1 and out.ne[3] == 1);
    try require(cacheType(kv.k.dtype) and cacheType(kv.v.dtype));
    const info = try checkMeta(e, meta, n_tok, n_slots, kv.block_size);
    if (n_tok == 0 or n_head == 0) return;

    var a: params.Attention = .{
        .n_head = n_head,
        .n_kv = n_kv,
        .n_seqs = meta.n_seqs,
        .max_blocks = meta.block_table.ne[0],
        .block_size = kv.block_size,
        .window = meta.window,
        .q_nb1 = if (n_head > 1) @intCast(q.nb[1]) else 0,
        .q_nb2 = if (n_tok > 1) @intCast(q.nb[2]) else 0,
        .out_nb1 = if (n_tok > 1) @intCast(out.nb[1]) else 0,
        .k_nb1 = if (n_kv > 1) @intCast(kv.k.nb[1]) else 0,
        .k_nb2 = @intCast(kv.k.nb[2]),
        .v_nb1 = if (n_kv > 1) @intCast(kv.v.nb[1]) else 0,
        .v_nb2 = @intCast(kv.v.nb[2]),
        .scale = o.scale,
        .softcap = o.softcap,
        .min_new = 0,
    };
    const consts = [_]params.Const{
        params.fc(.kdt, @intFromEnum(kv.k.dtype)),
        params.fc(.vdt, @intFromEnum(kv.v.dtype)),
        params.fc(.dk, dk),
        params.fc(.dv, dv),
    };

    // Long runs of new tokens go to the matrix units; whatever else is in the step (decode tokens next to a prefill
    // chunk) to the per-token kernel, which is told which sequences to leave alone.
    const tile = if (e.cx.simdgroup_matrix and info.max_new >= mm_min_new and q.nb[1] % 4 == 0 and q.nb[2] % 4 == 0 and
        out.nb[1] % 4 == 0) mmTile(dk, dv, kv.k.dtype, kv.v.dtype) else null;
    if (tile) |kt| {
        const pipe = try e.use("attention_mm", &(consts ++ [_]params.Const{params.fc(.kt, kt)}));
        if (pipe.max_threads >= 32 * attn_simdgroups) {
            a.min_new = mm_min_new;
            bindAll(e, o, a);
            e.threadgroupMemory(0, mmMemory(kt, dk, dv));
            e.dispatch(.{ .x = n_head, .y = encode.ceilDiv(info.max_new, mm_rows), .z = meta.n_seqs }, .{ .x = 32 * attn_simdgroups });
            if (!info.has_small) return;
        } else {
            a.min_new = 0;
        }
    }
    _ = try e.use("attention", &consts);
    bindAll(e, o, a);
    e.threadgroupMemory(0, (dk + attn_simdgroups * dv + 2 * attn_simdgroups) * @sizeOf(f32));
    e.dispatch(.{ .x = n_head, .y = n_tok }, .{ .x = 32 * attn_simdgroups });
}

/// The arguments both kernels take.
fn bindAll(e: *Encoder, o: Payload(.attention), a: params.Attention) void {
    e.bind(0, o.q);
    e.bind(1, o.kv.k);
    e.bind(2, o.kv.v);
    e.bind(3, o.out);
    e.bind(4, o.meta.q_start);
    e.bind(5, o.meta.ctx_len);
    e.bind(6, o.meta.block_table);
    e.args(7, a);
}

/// The oldest key a token at `pos` attends to (`window == 0`: all of them).
fn windowStart(pos: usize, window: usize) usize {
    return if (window > 0 and pos + 1 > window) pos + 1 - window else 0;
}

/// The checks that keep the kernel inside the cache: the metadata is written by the host before the step, so it is
/// read here, once per step (every layer has the same).
fn checkMeta(e: *Encoder, meta: backend.AttnMeta, n_tok: u32, n_slots: u32, bs_u32: u32) Error!Checked {
    var key: Checked = .{ .meta = meta, .n_tok = n_tok, .n_slots = n_slots, .block_size = bs_u32 };
    if (e.attn_checked) |c| if (c.same(key)) return c;
    try require(meta.q_start.dtype == .i32 and meta.ctx_len.dtype == .i32 and meta.block_table.dtype == .i32);
    try require(meta.q_start.nb[0] == 4 and meta.ctx_len.nb[0] == 4);
    try require(meta.q_start.ne[0] == meta.n_seqs + 1 and meta.ctx_len.ne[0] == meta.n_seqs and meta.block_table.ne[1] == meta.n_seqs);
    try require(meta.block_table.isContiguous());
    const q_start = meta.q_start.i32s();
    const ctx_len = meta.ctx_len.i32s();
    const table = meta.block_table.i32s();
    const max_blocks = meta.block_table.ne[0];
    const bs: usize = bs_u32;
    const window: usize = meta.window;
    for (0..meta.n_seqs) |s| {
        try require(q_start[s] >= 0 and q_start[s] <= q_start[s + 1] and q_start[s + 1] <= n_tok and ctx_len[s] >= 0);
        const n_new: usize = @intCast(q_start[s + 1] - q_start[s]);
        const ctx: usize = @intCast(ctx_len[s]);
        try require(n_new <= ctx and ctx <= max_blocks * bs);
        if (n_new == 0) continue;
        key.max_new = @max(key.max_new, @as(u32, @intCast(n_new)));
        if (n_new < mm_min_new) key.has_small = true;
        // Only the blocks that are read have to be valid: a sliding window may have released the old ones.
        const pos0 = ctx - n_new;
        const blocks = table + s * max_blocks;
        for (windowStart(pos0, window) / bs..(ctx - 1) / bs + 1) |b| {
            try require(blocks[b] >= 0 and (@as(usize, @intCast(blocks[b])) + 1) * bs <= n_slots);
        }
    }
    e.attn_checked = key;
    return key;
}
