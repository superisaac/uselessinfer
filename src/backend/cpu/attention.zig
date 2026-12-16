//! KV-cache writes and causal attention over a block-table addressed cache (online softmax).
const std = @import("std");
const quant = @import("../../quant/formats.zig");
const common = @import("common.zig");

const require = common.require;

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

pub fn attention(o: common.Payload("attention")) common.Error!void {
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

    const kfmt = quant.get(kv.k.dtype);
    const vfmt = quant.get(kv.v.dtype);
    const q_start = meta.q_start.i32s();
    const ctx_len = meta.ctx_len.i32s();
    const table = meta.block_table.i32s();
    const max_blocks = meta.block_table.ne[0];
    const bs: usize = kv.block_size;
    const group = n_head / n_kv;

    for (0..meta.n_seqs) |s| {
        try require(q_start[s] >= 0 and q_start[s] <= q_start[s + 1] and q_start[s + 1] <= n_tok and ctx_len[s] >= 0);
        const first: usize = @intCast(q_start[s]);
        const n_new: usize = @intCast(q_start[s + 1] - q_start[s]);
        const ctx: usize = @intCast(ctx_len[s]);
        try require(n_new <= ctx and ctx <= max_blocks * bs);
        const blocks = table + s * max_blocks;
        for (0..n_new) |i| {
            const pos = ctx - n_new + i;
            const lo = if (meta.window > 0 and pos + 1 > meta.window) pos + 1 - meta.window else 0;
            for (0..n_head) |h| {
                const kvh = h / group;
                const qv = q.rowF32(h, first + i, 0);
                var acc: [common.max_head_dim]f32 = undefined;
                var vtmp: [common.max_head_dim]f32 = undefined;
                @memset(acc[0..dv], 0);
                var m: f32 = -std.math.inf(f32);
                var l: f32 = 0;
                for (lo..pos + 1) |j| {
                    const block = blocks[j / bs];
                    try require(block >= 0 and (@as(usize, @intCast(block)) + 1) * bs <= n_slots);
                    const slot = @as(usize, @intCast(block)) * bs + j % bs;
                    var score = kfmt.dotF32(kv.k.row(kvh, slot, 0), qv, dk) * o.scale;
                    if (o.softcap > 0) score = o.softcap * std.math.tanh(score / o.softcap);
                    if (score > m) {
                        const correction = @exp(m - score);
                        for (acc[0..dv]) |*a| a.* *= correction;
                        l *= correction;
                        m = score;
                    }
                    const weight = @exp(score - m);
                    l += weight;
                    vfmt.dequantRow(kv.v.row(kvh, slot, 0), &vtmp, dv);
                    for (0..dv) |d| acc[d] += weight * vtmp[d];
                }
                const dst = out.rowF32(first + i, 0, 0) + h * dv;
                for (0..dv) |d| dst[d] = acc[d] / l;
            }
        }
    }
}
