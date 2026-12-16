//! A naive llama forward pass read straight from GGUF bytes: the oracle for the decoder and the
//! runner. Values are stored as f32 between ops (like the engine) and accumulated in f64 inside
//! them (`ref_ops`); the KV cache is not rounded to f16, so the engine may differ by that much.
const std = @import("std");
const lib = @import("uselessinfer");
const ref = @import("ref_ops.zig");

const Allocator = std.mem.Allocator;

/// A tensor decoded to f32, row-major with `ne[0]` innermost.
fn load(gpa: Allocator, f: *const lib.gguf.File, name: []const u8) ![]f32 {
    const info = f.tensor(name) orelse return error.MissingTensor;
    const dtype = lib.dtype.DType.fromGgml(info.type) orelse return error.UnsupportedType;
    const n_in: usize = @intCast(info.ne[0]);
    const rows: usize = @intCast(info.ne[1] * info.ne[2] * info.ne[3]);
    const out = try gpa.alloc(f32, n_in * rows);
    const bytes = f.tensorBytes(info);
    const fmt = lib.quant.get(dtype);
    for (0..rows) |r| fmt.dequantRow(bytes[r * dtype.rowBytes(n_in) ..].ptr, out[r * n_in ..].ptr, n_in);
    return out;
}

fn key(buf: []u8, comptime fmt: []const u8, args: anytype) []const u8 {
    return std.fmt.bufPrint(buf, fmt, args) catch unreachable;
}

/// Logits of the token after `tokens` (the sequence starts at position 0).
pub fn lastLogits(gpa: Allocator, f: *const lib.gguf.File, tokens: []const u32) ![]f32 {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var kb: [96]u8 = undefined;

    const n_layer = f.getInt(usize, "llama.block_count").?;
    const n_embd = f.getInt(usize, "llama.embedding_length").?;
    const n_ff = f.getInt(usize, "llama.feed_forward_length").?;
    const n_head = f.getInt(usize, "llama.attention.head_count").?;
    const n_kv = f.getInt(usize, "llama.attention.head_count_kv") orelse n_head;
    const hd = f.getInt(usize, "llama.attention.key_length") orelse n_embd / n_head;
    const rope_dims = f.getInt(usize, "llama.rope.dimension_count") orelse hd;
    const base: f64 = f.getFloat("llama.rope.freq_base") orelse 10000;
    const eps = f.getFloat("llama.attention.layer_norm_rms_epsilon").?;
    const linear = if (f.getString("llama.rope.scaling.type")) |t| std.mem.eql(u8, t, "linear") else false;
    const rope_scale: f64 = if (linear) 1 / @as(f64, f.getFloat("llama.rope.scaling.factor").?) else 1;
    const q_dim = n_head * hd;
    const kv_dim = n_kv * hd;
    const embd = try load(arena, f, "token_embd.weight");
    const n_vocab = embd.len / n_embd;
    const out_norm = try load(arena, f, "output_norm.weight");
    const output = if (f.tensor("output.weight") != null) try load(arena, f, "output.weight") else embd;

    // Residual stream of every token; K and V of the current layer, position-major.
    const xs = try arena.alloc(f32, tokens.len * n_embd);
    for (tokens, 0..) |tok, t| @memcpy(xs[t * n_embd ..][0..n_embd], embd[tok * n_embd ..][0..n_embd]);
    const ck = try arena.alloc(f32, tokens.len * kv_dim);
    const cv = try arena.alloc(f32, tokens.len * kv_dim);
    const h = try arena.alloc(f32, n_embd);
    const q = try arena.alloc(f32, q_dim);
    const attn = try arena.alloc(f32, q_dim);
    const proj = try arena.alloc(f32, n_embd);
    const gate = try arena.alloc(f32, n_ff);
    const up = try arena.alloc(f32, n_ff);

    for (0..n_layer) |l| {
        const attn_norm = try load(arena, f, key(&kb, "blk.{d}.attn_norm.weight", .{l}));
        const wq = try load(arena, f, key(&kb, "blk.{d}.attn_q.weight", .{l}));
        const wk = try load(arena, f, key(&kb, "blk.{d}.attn_k.weight", .{l}));
        const wv = try load(arena, f, key(&kb, "blk.{d}.attn_v.weight", .{l}));
        const wo = try load(arena, f, key(&kb, "blk.{d}.attn_output.weight", .{l}));
        const ffn_norm = try load(arena, f, key(&kb, "blk.{d}.ffn_norm.weight", .{l}));
        const wg = try load(arena, f, key(&kb, "blk.{d}.ffn_gate.weight", .{l}));
        const wu = try load(arena, f, key(&kb, "blk.{d}.ffn_up.weight", .{l}));
        const wd = try load(arena, f, key(&kb, "blk.{d}.ffn_down.weight", .{l}));
        for (0..tokens.len) |pos| {
            const x = xs[pos * n_embd ..][0..n_embd];
            const position: f64 = @floatFromInt(pos);
            ref.rmsnorm(h, x, attn_norm, n_embd, 1, eps);
            ref.matmul(q, h, wq, n_embd, q_dim, 1);
            ref.matmul(ck[pos * kv_dim ..][0..kv_dim], h, wk, n_embd, kv_dim, 1);
            ref.matmul(cv[pos * kv_dim ..][0..kv_dim], h, wv, n_embd, kv_dim, 1);
            for (0..n_head) |hh| ref.rope(q[hh * hd ..][0..hd], position, rope_dims, false, base, rope_scale, null);
            for (0..n_kv) |hh| ref.rope(ck[pos * kv_dim + hh * hd ..][0..hd], position, rope_dims, false, base, rope_scale, null);
            try ref.attention(gpa, attn, q, ck, cv, pos, .{
                .n_head = n_head,
                .n_kv = n_kv,
                .dk = hd,
                .dv = hd,
                .scale = 1 / @sqrt(@as(f32, @floatFromInt(hd))),
            });
            ref.matmul(proj, attn, wo, q_dim, n_embd, 1);
            for (x, proj) |*a, b| a.* += b;

            ref.rmsnorm(h, x, ffn_norm, n_embd, 1, eps);
            ref.matmul(gate, h, wg, n_embd, n_ff, 1);
            ref.matmul(up, h, wu, n_embd, n_ff, 1);
            for (gate, up) |*g, u| g.* = @floatCast(ref.silu(g.*) * u);
            ref.matmul(proj, gate, wd, n_ff, n_embd, 1);
            for (x, proj) |*a, b| a.* += b;
        }
    }
    const last = xs[(tokens.len - 1) * n_embd ..][0..n_embd];
    ref.rmsnorm(h, last, out_norm, n_embd, 1, eps);
    const logits = try gpa.alloc(f32, n_vocab);
    ref.matmul(logits, h, output, n_embd, n_vocab, 1);
    return logits;
}
