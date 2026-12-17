//! A naive forward pass read straight from GGUF bytes (llama, and the architectures of the registry: rope style and qk-norm
//! come from their declaration, the mixture-of-experts feed-forward block is done in f64): the oracle for the decoder and the
//! runner. Values are stored as f32 between ops (like the engine) and accumulated in f64 inside
//! them (`ref_ops`); K and V are rounded to f16, the type of the engine's default cache.
//! Weights of the types that have an integer kernel see their input quantized, as in the engine (the numerical
//! policy of docs/plans/m2-cpu-performance.md, section 2.1).
const std = @import("std");
const lib = @import("uselessinfer");
const ref = @import("ref_ops.zig");

const Allocator = std.mem.Allocator;

/// A weight matrix decoded to f32, row-major with `ne[0]` innermost.
const Weight = struct {
    values: []f32,
    /// The activation format of its integer kernel; null when the activations stay f32.
    dot_type: ?lib.dtype.DType,
};

fn loadWeight(gpa: Allocator, f: *const lib.gguf.File, name: []const u8) !Weight {
    const info = f.tensor(name) orelse return error.MissingTensor;
    const dtype = lib.dtype.DType.fromGgml(info.type) orelse return error.UnsupportedType;
    const n_in: usize = @intCast(info.ne[0]);
    const rows: usize = @intCast(info.ne[1] * info.ne[2] * info.ne[3]);
    const out = try gpa.alloc(f32, n_in * rows);
    const bytes = f.tensorBytes(info);
    const fmt = lib.quant.get(dtype);
    for (0..rows) |r| fmt.dequantRow(bytes[r * dtype.rowBytes(n_in) ..].ptr, out[r * n_in ..].ptr, n_in);
    return .{ .values = out, .dot_type = fmt.dot_type };
}

/// A vector decoded to f32 (norm weights).
fn load(gpa: Allocator, f: *const lib.gguf.File, name: []const u8) ![]f32 {
    return (try loadWeight(gpa, f, name)).values;
}

/// out = w * x for one token, with the activations seen the way the weight's kernel sees them (`quantize_acts`: an integer
/// kernel sees them rounded to its activation format; a backend that keeps them in f32 sees them as they are).
fn matmul(gpa: Allocator, out: []f32, x: []const f32, w: Weight, n_in: usize, n_out: usize, quantize_acts: bool) !void {
    const seen = try gpa.dupe(f32, x);
    defer gpa.free(seen);
    if (w.dot_type) |act_type| if (quantize_acts) switch (act_type) {
        .q8_0 => ref.roundTripQ8_0(seen),
        .q8_k => ref.roundTripQ8_K(seen),
        else => return error.UnsupportedType,
    };
    ref.matmul(out, seen, w.values, n_in, n_out, 1);
}

fn key(buf: []u8, comptime fmt: []const u8, args: anytype) []const u8 {
    return std.fmt.bufPrint(buf, fmt, args) catch unreachable;
}

/// `{arch}.{suffix}` lookups.
const Keys = struct {
    f: *const lib.gguf.File,
    arch: []const u8,
    buf: [96]u8 = undefined,

    fn name(k: *Keys, comptime suffix: []const u8) []const u8 {
        return std.fmt.bufPrint(&k.buf, "{s}." ++ suffix, .{k.arch}) catch unreachable;
    }

    fn int(k: *Keys, comptime suffix: []const u8) ?usize {
        return k.f.getInt(usize, k.name(suffix));
    }

    fn float(k: *Keys, comptime suffix: []const u8) ?f32 {
        return k.f.getFloat(k.name(suffix));
    }
};

/// A gated feed-forward block `width` wide; its output replaces `out`.
const Dense = struct {
    gate: Weight,
    up: Weight,
    down: Weight,

    fn run(d: Dense, gpa: Allocator, out: []f32, h: []const f32, width: usize, n_embd: usize, qa: bool) !void {
        const gate = try gpa.alloc(f32, width);
        defer gpa.free(gate);
        const up = try gpa.alloc(f32, width);
        defer gpa.free(up);
        try matmul(gpa, gate, h, d.gate, n_embd, width, qa);
        try matmul(gpa, up, h, d.up, n_embd, width, qa);
        for (gate, up) |*g, u| g.* = @floatCast(ref.silu(g.*) * u);
        try matmul(gpa, out, gate, d.down, width, n_embd, qa);
    }
};

/// Expert `e` of the stacked tensor `w`, which holds `n_expert` matrices of `rows` rows of `n_in` values.
fn expertOf(w: Weight, e: usize, rows: usize, n_in: usize) Weight {
    return .{ .values = w.values[e * rows * n_in ..][0 .. rows * n_in], .dot_type = w.dot_type };
}

/// The mixture-of-experts feed-forward block for one token: `out = shared(h) + sum over the chosen experts of weight * expert(h)`.
const Experts = struct {
    router: Weight,
    gate: Weight,
    up: Weight,
    down: Weight,
    shared: ?Dense,
    n_expert: usize,
    k: usize,
    n_ff_exp: usize,
    n_ff_shexp: usize,
    norm: bool,
    scale: f32,

    fn run(m: Experts, gpa: Allocator, out: []f32, h: []const f32, n_embd: usize, qa: bool) !void {
        const scores = try gpa.alloc(f32, m.n_expert);
        defer gpa.free(scores);
        try matmul(gpa, scores, h, m.router, n_embd, m.n_expert, qa);
        var ids: [32]i32 = undefined;
        var weights: [32]f32 = undefined;
        ref.moeRoute(ids[0..m.k], weights[0..m.k], scores, m.n_expert, m.k, 1, m.norm, m.scale);
        const acc = try gpa.alloc(f64, n_embd);
        defer gpa.free(acc);
        @memset(acc, 0);
        const gate = try gpa.alloc(f32, m.n_ff_exp);
        defer gpa.free(gate);
        const up = try gpa.alloc(f32, m.n_ff_exp);
        defer gpa.free(up);
        const one = try gpa.alloc(f32, n_embd);
        defer gpa.free(one);
        for (ids[0..m.k], weights[0..m.k]) |id, wt| {
            const e: usize = @intCast(id);
            try matmul(gpa, gate, h, expertOf(m.gate, e, m.n_ff_exp, n_embd), n_embd, m.n_ff_exp, qa);
            try matmul(gpa, up, h, expertOf(m.up, e, m.n_ff_exp, n_embd), n_embd, m.n_ff_exp, qa);
            for (gate, up) |*g, u| g.* = @floatCast(ref.silu(g.*) * u);
            try matmul(gpa, one, gate, expertOf(m.down, e, n_embd, m.n_ff_exp), m.n_ff_exp, n_embd, qa);
            for (acc, one) |*a, v| a.* += @as(f64, wt) * v;
        }
        if (m.shared) |sh| {
            try sh.run(gpa, out, h, m.n_ff_shexp, n_embd, qa);
            for (out, acc) |*o, a| o.* = @floatCast(o.* + a);
        } else {
            for (out, acc) |*o, a| o.* = @floatCast(a);
        }
    }
};

pub const Options = struct {
    /// What the KV cache holds: K and V are rounded to these types (the engine's default is f16).
    dtype_k: ref.CacheType = .f16,
    dtype_v: ref.CacheType = .f16,
    /// Attention window of each layer (0 = all); layers beyond the list attend to everything.
    windows: []const u32 = &.{},
    /// Round the activations that meet a weight with an integer kernel to that kernel's format (the CPU backend does; a
    /// GPU that keeps them in f32 does not).
    quantize_acts: bool = true,
};

/// Logits of the token after `tokens` (the sequence starts at position 0).
pub fn lastLogits(gpa: Allocator, f: *const lib.gguf.File, tokens: []const u32) ![]f32 {
    return lastLogitsWith(gpa, f, tokens, .{});
}

/// `lastLogits` with a KV cache of another type and attention windows.
pub fn lastLogitsWith(gpa: Allocator, f: *const lib.gguf.File, tokens: []const u32, opts: Options) ![]f32 {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var kb: [96]u8 = undefined;

    var keys: Keys = .{ .f = f, .arch = f.getString("general.architecture").? };
    const arch = lib.model.arch.find(keys.arch).?;
    const n_layer = keys.int("block_count").?;
    const n_embd = keys.int("embedding_length").?;
    const n_ff = keys.int("feed_forward_length").?;
    const n_head = keys.int("attention.head_count").?;
    const n_kv = keys.int("attention.head_count_kv") orelse n_head;
    const hd = keys.int("attention.key_length") orelse n_embd / n_head;
    const rope_dims = keys.int("rope.dimension_count") orelse hd;
    const base: f64 = keys.float("rope.freq_base") orelse 10000;
    const eps = keys.float("attention.layer_norm_rms_epsilon").?;
    const linear = if (f.getString(keys.name("rope.scaling.type"))) |t| std.mem.eql(u8, t, "linear") else false;
    const rope_scale: f64 = if (linear) 1 / @as(f64, keys.float("rope.scaling.factor").?) else 1;
    const neox = arch.rope == .neox;
    const q_dim = n_head * hd;
    const kv_dim = n_kv * hd;
    // The mixture-of-experts keys; a dense file has none of them.
    const n_expert = keys.int("expert_count") orelse 0;
    const n_used = keys.int("expert_used_count") orelse 0;
    const n_ff_exp = keys.int("expert_feed_forward_length") orelse n_ff;
    const n_shared = keys.int("expert_shared_count") orelse 0;
    const n_ff_shexp = keys.int("expert_shared_feed_forward_length") orelse n_ff_exp * n_shared;
    const n_leading = keys.int("leading_dense_block_count") orelse 0;
    const norm_topk = f.getBool(keys.name("expert_weights_norm")) orelse if (arch.moe) |m| m.norm_topk else false;
    const topk_scale: f32 = keys.float("expert_weights_scale") orelse 1;
    const embd_w = try loadWeight(arena, f, "token_embd.weight");
    const embd = embd_w.values;
    const n_vocab = embd.len / n_embd;
    const out_norm = try load(arena, f, "output_norm.weight");
    const output = if (f.tensor("output.weight") != null) try loadWeight(arena, f, "output.weight") else embd_w;

    // Residual stream of every token; K and V of the current layer, position-major.
    const xs = try arena.alloc(f32, tokens.len * n_embd);
    for (tokens, 0..) |tok, t| @memcpy(xs[t * n_embd ..][0..n_embd], embd[tok * n_embd ..][0..n_embd]);
    const ck = try arena.alloc(f32, tokens.len * kv_dim);
    const cv = try arena.alloc(f32, tokens.len * kv_dim);
    const h = try arena.alloc(f32, n_embd);
    const q = try arena.alloc(f32, q_dim);
    const attn = try arena.alloc(f32, q_dim);
    const proj = try arena.alloc(f32, n_embd);

    for (0..n_layer) |l| {
        const attn_norm = try load(arena, f, key(&kb, "blk.{d}.attn_norm.weight", .{l}));
        const wq = try loadWeight(arena, f, key(&kb, "blk.{d}.attn_q.weight", .{l}));
        const wk = try loadWeight(arena, f, key(&kb, "blk.{d}.attn_k.weight", .{l}));
        const wv = try loadWeight(arena, f, key(&kb, "blk.{d}.attn_v.weight", .{l}));
        const wo = try loadWeight(arena, f, key(&kb, "blk.{d}.attn_output.weight", .{l}));
        const q_norm = if (arch.qk_norm == .none) null else try load(arena, f, key(&kb, "blk.{d}.attn_q_norm.weight", .{l}));
        const k_norm = if (arch.qk_norm == .none) null else try load(arena, f, key(&kb, "blk.{d}.attn_k_norm.weight", .{l}));
        const ffn_norm = try load(arena, f, key(&kb, "blk.{d}.ffn_norm.weight", .{l}));
        const is_moe = n_expert > 0 and l >= n_leading;
        var dense: Dense = undefined;
        var experts: Experts = undefined;
        if (is_moe) {
            experts = .{
                .router = try loadWeight(arena, f, key(&kb, "blk.{d}.ffn_gate_inp.weight", .{l})),
                .gate = try loadWeight(arena, f, key(&kb, "blk.{d}.ffn_gate_exps.weight", .{l})),
                .up = try loadWeight(arena, f, key(&kb, "blk.{d}.ffn_up_exps.weight", .{l})),
                .down = try loadWeight(arena, f, key(&kb, "blk.{d}.ffn_down_exps.weight", .{l})),
                .shared = if (n_shared == 0) null else .{
                    .gate = try loadWeight(arena, f, key(&kb, "blk.{d}.ffn_gate_shexp.weight", .{l})),
                    .up = try loadWeight(arena, f, key(&kb, "blk.{d}.ffn_up_shexp.weight", .{l})),
                    .down = try loadWeight(arena, f, key(&kb, "blk.{d}.ffn_down_shexp.weight", .{l})),
                },
                .n_expert = n_expert,
                .k = n_used,
                .n_ff_exp = n_ff_exp,
                .n_ff_shexp = n_ff_shexp,
                .norm = norm_topk,
                .scale = topk_scale,
            };
        } else {
            dense = .{
                .gate = try loadWeight(arena, f, key(&kb, "blk.{d}.ffn_gate.weight", .{l})),
                .up = try loadWeight(arena, f, key(&kb, "blk.{d}.ffn_up.weight", .{l})),
                .down = try loadWeight(arena, f, key(&kb, "blk.{d}.ffn_down.weight", .{l})),
            };
        }
        for (0..tokens.len) |pos| {
            const x = xs[pos * n_embd ..][0..n_embd];
            const position: f64 = @floatFromInt(pos);
            ref.rmsnorm(h, x, attn_norm, n_embd, 1, eps);
            try matmul(arena, q, h, wq, n_embd, q_dim, opts.quantize_acts);
            const k_row = ck[pos * kv_dim ..][0..kv_dim];
            try matmul(arena, k_row, h, wk, n_embd, kv_dim, opts.quantize_acts);
            try matmul(arena, cv[pos * kv_dim ..][0..kv_dim], h, wv, n_embd, kv_dim, opts.quantize_acts);
            switch (arch.qk_norm) {
                .none => {},
                .full_width => {
                    ref.rmsnorm(q, q, q_norm.?, q_dim, 1, eps);
                    ref.rmsnorm(k_row, k_row, k_norm.?, kv_dim, 1, eps);
                },
                .per_head => {
                    ref.rmsnorm(q, q, q_norm.?, hd, n_head, eps);
                    ref.rmsnorm(k_row, k_row, k_norm.?, hd, n_kv, eps);
                },
            }
            for (0..n_head) |hh| ref.rope(q[hh * hd ..][0..hd], position, rope_dims, neox, base, rope_scale, null);
            for (0..n_kv) |hh| ref.rope(ck[pos * kv_dim + hh * hd ..][0..hd], position, rope_dims, neox, base, rope_scale, null);
            // The engine's cache holds K and V in its element type (f16 by default): the oracle sees what the cache
            // holds. (Left unrounded, the difference would be amplified by the rounding of the quantized activations
            // further on.)
            ref.roundToCache(opts.dtype_k, ck[pos * kv_dim ..][0..kv_dim], hd);
            ref.roundToCache(opts.dtype_v, cv[pos * kv_dim ..][0..kv_dim], hd);
            try ref.attention(gpa, attn, q, ck, cv, pos, .{
                .n_head = n_head,
                .n_kv = n_kv,
                .dk = hd,
                .dv = hd,
                .scale = 1 / @sqrt(@as(f32, @floatFromInt(hd))),
                .window = if (l < opts.windows.len) opts.windows[l] else 0,
            });
            try matmul(arena, proj, attn, wo, q_dim, n_embd, opts.quantize_acts);
            for (x, proj) |*a, b| a.* += b;

            ref.rmsnorm(h, x, ffn_norm, n_embd, 1, eps);
            if (is_moe) {
                try experts.run(arena, proj, h, n_embd, opts.quantize_acts);
            } else {
                try dense.run(arena, proj, h, n_ff, n_embd, opts.quantize_acts);
            }
            for (x, proj) |*a, b| a.* += b;
        }
    }
    const last = xs[(tokens.len - 1) * n_embd ..][0..n_embd];
    ref.rmsnorm(h, last, out_norm, n_embd, 1, eps);
    const logits = try gpa.alloc(f32, n_vocab);
    try matmul(gpa, logits, h, output, n_embd, n_vocab, opts.quantize_acts);
    return logits;
}

/// The largest difference between two rows of logits, relative to the largest of 1 and the wanted values (infinite when
/// `got` holds a value that is not finite).
pub fn maxRelDiff(want: []const f32, got: []const f32) f32 {
    std.debug.assert(want.len == got.len);
    var scale: f32 = 1;
    for (want) |x| scale = @max(scale, @abs(x));
    var worst: f32 = 0;
    for (want, got) |a, b| {
        if (!std.math.isFinite(b)) return std.math.inf(f32);
        worst = @max(worst, @abs(a - b));
    }
    return worst / scale;
}

pub fn expectLogitsClose(want: []const f32, got: []const f32, tol: f32) !void {
    try std.testing.expectEqual(want.len, got.len);
    const diff = maxRelDiff(want, got);
    if (!(diff <= tol)) {
        std.debug.print("logits differ by {d} of the largest logit, at most {d} allowed\n", .{ diff, tol });
        return error.TestExpectedApproxEqAbs;
    }
}
