//! The generic decoder: records the ops of one forward pass over a batch of tokens. Architectures
//! differ only through `Arch` and the hyperparameters; there is no per-model forward function.
//!
//! Ops run in recorded order, so the per-layer temporaries are allocated once and reused by every
//! layer.
const std = @import("std");
const backend = @import("../backend/backend.zig");
const tensor = @import("../core/tensor.zig");
const kv_spec = @import("../kv/spec.zig");
const Arch = @import("arch.zig").Arch;
const HParams = @import("hparams.zig").HParams;
const wmod = @import("weights.zig");

const Weights = wmod.Weights;

const AttnMeta = backend.AttnMeta;
const Cmd = backend.Cmd;
const KVLayer = backend.KVLayer;
const Tensor = backend.Tensor;
const Workspace = tensor.Workspace;

/// Most KV groups a model may have.
pub const max_groups = kv_spec.max_groups;

/// What a step feeds to the layers of one KV group: where each token's K and V go, and what attention reads.
pub const GroupInputs = struct {
    /// Cache slot of each token in this group's cache.
    slots: Tensor,
    meta: AttnMeta,
};

/// The dimensions of a step's inputs, which fix how much workspace they take.
pub const Shape = struct {
    n_tok: u32,
    n_seqs: u32,
    /// How many tokens get logits.
    n_logits: u32,
    n_groups: u32 = 1,
    /// Block table length (columns) of each group.
    max_blocks: [max_groups]u32 = @splat(1),
    /// Attention window of each group (0: all).
    window: [max_groups]u32 = @splat(0),
};

/// The integer inputs of one step. They are allocated from the step workspace and filled in by
/// the executor (uploaded, for backends with their own memory).
pub const Batch = struct {
    n_tok: u32,
    /// How many tokens get logits (those listed in `logits_idx`).
    n_logits: u32,
    tokens: Tensor,
    pos: Tensor,
    logits_idx: Tensor,
    n_groups: u32,
    groups: [max_groups]GroupInputs,

    pub fn alloc(ws: *Workspace, s: Shape) error{WorkspaceFull}!Batch {
        std.debug.assert(s.n_groups >= 1 and s.n_groups <= max_groups);
        var b: Batch = .{
            .n_tok = s.n_tok,
            .n_logits = s.n_logits,
            .tokens = try ws.alloc(.i32, &.{s.n_tok}),
            .pos = try ws.alloc(.i32, &.{s.n_tok}),
            .logits_idx = try ws.alloc(.i32, &.{s.n_logits}),
            .n_groups = s.n_groups,
            .groups = undefined,
        };
        for (b.groups[0..s.n_groups], 0..) |*g, i| g.* = .{
            .slots = try ws.alloc(.i32, &.{s.n_tok}),
            .meta = .{
                .n_seqs = s.n_seqs,
                .q_start = try ws.alloc(.i32, &.{s.n_seqs + 1}),
                .ctx_len = try ws.alloc(.i32, &.{s.n_seqs}),
                .block_table = try ws.alloc(.i32, &.{ s.max_blocks[i], s.n_seqs }),
                .window = s.window[i],
            },
        };
        return b;
    }
};

/// The KV cache as the decoder sees it: one `KVLayer` per model layer, and which group's inputs each layer uses.
pub const KVView = struct {
    layers: []const KVLayer,
    layer_group: []const u32,
};

/// The extra working tensors of the mixture-of-experts feed-forward blocks.
pub const MoeActs = struct {
    /// The router's score of every expert for every token `[n_expert, n_tok]`.
    logits: Tensor,
    /// The experts each token uses `[k, n_tok]` (i32) and their weights.
    ids: Tensor,
    weights: Tensor,
    /// Scratch of `matmul_id`: room to group the (token, slot) pairs by expert. The gate and the up product each get their
    /// own, so that a backend which writes it (it is not told which products will) can still run the two side by side.
    map: Tensor,
    map_up: Tensor,
    /// What each chosen expert made of its token `[n_embd, k, n_tok]`.
    down: Tensor,
};

/// A view of `t`'s memory with other dimensions (the same bytes, a contiguous layout of `ne`).
fn view(t: Tensor, ne: []const u32) Tensor {
    return Tensor.init(t.buf, t.off, t.dtype, ne);
}

/// The f32 working tensors of a step.
pub const Activations = struct {
    /// Residual stream.
    x: Tensor,
    /// Normalized input of the attention and feed-forward blocks.
    h: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    /// Attention output, before the output projection.
    attn: Tensor,
    /// Output of the attention projection and of the feed-forward block (never live together).
    proj: Tensor,
    /// The feed-forward intermediates, `ffn_rows` wide: as wide as the widest block (a dense one, all the experts a token
    /// uses, or the shared block), viewed with the shape each block needs.
    gate: Tensor,
    up: Tensor,
    act: Tensor,
    /// The rows of `x` that get logits, then their normalized form.
    last: Tensor,
    logits: Tensor,
    moe: ?MoeActs,

    pub fn alloc(ws: *Workspace, hp: HParams, n_vocab: u32, n_tok: u32, n_logits: u32) error{WorkspaceFull}!Activations {
        var ffn_rows: u32 = if (hp.hasDenseLayers()) hp.n_ff else 0;
        if (hp.n_expert > 0) ffn_rows = @max(ffn_rows, hp.n_expert_used * hp.n_ff_exp, hp.n_ff_shexp);
        const x = try ws.alloc(.f32, &.{ hp.n_embd, n_tok });
        const h = try ws.alloc(.f32, &.{ hp.n_embd, n_tok });
        const q = try ws.alloc(.f32, &.{ hp.qDim(), n_tok });
        const k = try ws.alloc(.f32, &.{ hp.kDim(), n_tok });
        const v = try ws.alloc(.f32, &.{ hp.vDim(), n_tok });
        const attn = try ws.alloc(.f32, &.{ hp.n_head * hp.head_dim_v, n_tok });
        const proj = try ws.alloc(.f32, &.{ hp.n_embd, n_tok });
        const gate = try ws.alloc(.f32, &.{ ffn_rows, n_tok });
        const up = try ws.alloc(.f32, &.{ ffn_rows, n_tok });
        const act = try ws.alloc(.f32, &.{ ffn_rows, n_tok });
        const moe: ?MoeActs = if (hp.n_expert == 0) null else .{
            .logits = try ws.alloc(.f32, &.{ hp.n_expert, n_tok }),
            .ids = try ws.alloc(.i32, &.{ hp.n_expert_used, n_tok }),
            .weights = try ws.alloc(.f32, &.{ hp.n_expert_used, n_tok }),
            .map = try ws.alloc(.i32, &.{backend.matmulIdMapLen(hp.n_expert, hp.n_expert_used, n_tok)}),
            .map_up = try ws.alloc(.i32, &.{backend.matmulIdMapLen(hp.n_expert, hp.n_expert_used, n_tok)}),
            .down = try ws.alloc(.f32, &.{ hp.n_embd, hp.n_expert_used, n_tok }),
        };
        return .{
            .x = x,
            .h = h,
            .q = q,
            .k = k,
            .v = v,
            .attn = attn,
            .proj = proj,
            .gate = gate,
            .up = up,
            .act = act,
            .last = try ws.alloc(.f32, &.{ hp.n_embd, n_logits }),
            .logits = try ws.alloc(.f32, &.{ n_vocab, n_logits }),
            .moe = moe,
        };
    }
};

pub const Decoder = struct {
    hp: HParams,
    arch: *const Arch,
    w: *const Weights,

    /// Workspace bytes a step needs, measured by allocating from a workspace without memory.
    pub fn workspaceBytes(d: Decoder, s: Shape) usize {
        var ws: Workspace = .{ .buf = .{ .host = null, .len = std.math.maxInt(usize) } };
        _ = Batch.alloc(&ws, s) catch unreachable;
        _ = Activations.alloc(&ws, d.hp, d.w.n_vocab, s.n_tok, s.n_logits) catch unreachable;
        return ws.peak;
    }

    /// The attention window of layer `l` (0: attends to everything), from the architecture's pattern.
    pub fn layerWindow(d: Decoder, l: usize) u32 {
        const n = d.arch.swa_pattern;
        if (n == 0 or d.hp.sliding_window == 0) return 0;
        if (n > 1 and (l + 1) % n == 0) return 0;
        return d.hp.sliding_window;
    }

    /// What layer `l` needs from the KV cache.
    pub fn kvSpec(d: Decoder, l: usize) kv_spec.KVSpec {
        const hp = d.hp;
        const window = d.layerWindow(l);
        if (window == 0) return .{ .full = .{ .n_kv_heads = hp.n_head_kv, .dk = hp.head_dim, .dv = hp.head_dim_v } };
        return .{ .sliding = .{ .n_kv_heads = hp.n_head_kv, .dk = hp.head_dim, .dv = hp.head_dim_v, .window = window } };
    }

    /// Fill `out` (one entry per layer) with `kvSpec`.
    pub fn kvSpecs(d: Decoder, out: []kv_spec.KVSpec) void {
        std.debug.assert(out.len == d.w.layers.len);
        for (out, 0..) |*s, l| s.* = d.kvSpec(l);
    }

    /// The normalization of q and k that some architectures apply to the projections (`Arch.qk_norm`), in place.
    fn qkNorm(d: Decoder, cmd: *Cmd, a: Activations, l: wmod.Layer, n_tok: u32) !void {
        const hp = d.hp;
        switch (d.arch.qk_norm) {
            .none => {},
            .full_width => {
                try cmd.rmsnorm(a.q, a.q, l.q_norm.?, hp.rms_eps);
                try cmd.rmsnorm(a.k, a.k, l.k_norm.?, hp.rms_eps);
            },
            .per_head => {
                // Every head's vector is a row: one weight of `head_dim` for all of them.
                const q = view(a.q, &.{ hp.head_dim, hp.n_head * n_tok });
                const k = view(a.k, &.{ hp.head_dim, hp.n_head_kv * n_tok });
                try cmd.rmsnorm(q, q, l.q_norm.?, hp.rms_eps);
                try cmd.rmsnorm(k, k, l.k_norm.?, hp.rms_eps);
            },
        }
    }

    /// `a.proj = down(act(gate(h)) * up(h))` for a block `width` wide; `a.h` holds the normalized input.
    fn denseFfn(d: Decoder, cmd: *Cmd, a: Activations, f: wmod.Dense, width: u32, n_tok: u32) !void {
        const gate = view(a.gate, &.{ width, n_tok });
        const up = view(a.up, &.{ width, n_tok });
        const act = view(a.act, &.{ width, n_tok });
        try cmd.matmul(gate, a.h, f.gate);
        try cmd.matmul(up, a.h, f.up);
        try cmd.actMul(act, gate, up, d.arch.act);
        try cmd.matmul(a.proj, act, f.down);
    }

    /// `a.proj` = the shared block (if any) plus the weighted outputs of the experts each token chose.
    fn moeFfn(d: Decoder, cmd: *Cmd, a: Activations, m: wmod.Experts, n_tok: u32) !void {
        const hp = d.hp;
        const mo = a.moe.?;
        const k = hp.n_expert_used;
        const norm = hp.expert_weights_norm orelse d.arch.moe.?.norm_topk;
        // The shared block goes first, into `a.proj`, which `moe_combine` then adds to in place.
        if (m.shared) |sh| try d.denseFfn(cmd, a, sh, hp.n_ff_shexp, n_tok);
        try cmd.matmul(mo.logits, a.h, m.router);
        try cmd.moeRoute(mo.ids, mo.weights, mo.logits, .{ .norm_topk = norm, .scale = hp.expert_weights_scale });
        const h3 = view(a.h, &.{ hp.n_embd, 1, n_tok });
        const gate = view(a.gate, &.{ hp.n_ff_exp, k, n_tok });
        const up = view(a.up, &.{ hp.n_ff_exp, k, n_tok });
        const act = view(a.act, &.{ hp.n_ff_exp, k, n_tok });
        try cmd.matmulId(gate, h3, m.gate, mo.ids, mo.map);
        try cmd.matmulId(up, h3, m.up, mo.ids, mo.map_up);
        try cmd.actMul(act, gate, up, d.arch.act);
        try cmd.matmulId(mo.down, act, m.down, mo.ids, mo.map);
        try cmd.moeCombine(a.proj, mo.down, mo.weights, if (m.shared != null) a.proj else null);
    }

    /// Record the forward pass of `b`. With `b.n_logits > 0` the logits of the tokens in
    /// `b.logits_idx` end up in `a.logits` (`[n_vocab, n_logits]`).
    pub fn forward(d: Decoder, cmd: *Cmd, a: Activations, kv: KVView, b: Batch) !void {
        const hp = d.hp;
        const w = d.w;
        std.debug.assert(kv.layers.len == w.layers.len and kv.layer_group.len == w.layers.len);
        const q3 = a.q.reshape(&.{ hp.head_dim, hp.n_head, b.n_tok });
        const k3 = a.k.reshape(&.{ hp.head_dim, hp.n_head_kv, b.n_tok });
        const v3 = a.v.reshape(&.{ hp.head_dim_v, hp.n_head_kv, b.n_tok });
        const rope: backend.RopeParams = .{
            .n_dims = hp.rope_dims,
            .style = d.arch.rope,
            .freq_base = hp.rope_base,
            .freq_scale = hp.rope_freq_scale,
            .freq_factors = w.rope_freqs,
        };
        const scale = 1 / @sqrt(@as(f32, @floatFromInt(hp.head_dim)));

        try cmd.getRows(a.x, w.token_embd, b.tokens);
        for (w.layers, kv.layers, kv.layer_group) |l, layer_kv, group| {
            const inputs = b.groups[group];
            // attention block
            try cmd.rmsnorm(a.h, a.x, l.attn_norm, hp.rms_eps);
            try cmd.matmul(a.q, a.h, l.wq);
            try cmd.matmul(a.k, a.h, l.wk);
            try cmd.matmul(a.v, a.h, l.wv);
            try d.qkNorm(cmd, a, l, b.n_tok);
            try cmd.rope(q3, k3, b.pos, rope);
            try cmd.kvWrite(layer_kv, k3, v3, inputs.slots);
            try cmd.attention(a.attn, q3, layer_kv, inputs.meta, scale, 0);
            try cmd.matmul(a.proj, a.attn, l.wo);
            try cmd.add(a.x, a.x, a.proj);
            // feed-forward block
            try cmd.rmsnorm(a.h, a.x, l.ffn_norm, hp.rms_eps);
            switch (l.ffn) {
                .dense => |f| try d.denseFfn(cmd, a, f, hp.n_ff, b.n_tok),
                .moe => |m| try d.moeFfn(cmd, a, m, b.n_tok),
            }
            try cmd.add(a.x, a.x, a.proj);
        }
        if (b.n_logits > 0) {
            try cmd.getRows(a.last, a.x, b.logits_idx);
            try cmd.rmsnorm(a.last, a.last, w.output_norm, hp.rms_eps);
            try cmd.matmul(a.logits, a.last, w.output);
        }
    }
};

const testing = std.testing;

fn testParams() HParams {
    return .{
        .n_layer = 6,
        .n_ctx_train = 0,
        .n_embd = 64,
        .n_ff = 96,
        .n_head = 4,
        .n_head_kv = 2,
        .head_dim = 24,
        .head_dim_v = 24,
        .rms_eps = 1e-5,
        .rope_dims = 24,
        .rope_base = 1e4,
        .rope_freq_scale = 1,
    };
}

test "workspace measurement covers a real allocation" {
    var hp = testParams();
    hp.n_layer = 1;
    var weights: Weights = undefined;
    weights.n_vocab = 40;
    const d: Decoder = .{ .hp = hp, .arch = &@import("arch/llama.zig").arch, .w = &weights };
    const shape: Shape = .{ .n_tok = 7, .n_seqs = 1, .n_logits = 1 };
    const bytes = d.workspaceBytes(shape);
    var mem: [64 * 1024]u8 align(64) = undefined;
    var ws: Workspace = .{ .buf = .{ .host = &mem, .len = bytes } };
    _ = try Batch.alloc(&ws, shape);
    const a = try Activations.alloc(&ws, hp, 40, 7, 1);
    try testing.expectEqual(bytes, ws.peak);
    try testing.expectEqual(@as(usize, 64 * 7 * 4), a.x.nbytes());
    // One byte less must not fit.
    ws = .{ .buf = .{ .host = &mem, .len = bytes - 1 } };
    _ = try Batch.alloc(&ws, shape);
    try testing.expectError(error.WorkspaceFull, Activations.alloc(&ws, hp, 40, 7, 1));
}

test "every group gets its own slots, tables and window" {
    var mem: [64 * 1024]u8 align(64) = undefined;
    var ws: Workspace = .{ .buf = .{ .host = &mem, .len = mem.len } };
    var shape: Shape = .{ .n_tok = 5, .n_seqs = 2, .n_logits = 2, .n_groups = 2 };
    shape.max_blocks[0] = 3;
    shape.max_blocks[1] = 7;
    shape.window[1] = 16;
    const b = try Batch.alloc(&ws, shape);
    try testing.expectEqual(@as(u32, 2), b.n_groups);
    try testing.expect(b.groups[0].slots.off != b.groups[1].slots.off);
    try testing.expectEqual(@as(u32, 3), b.groups[0].meta.block_table.ne[0]);
    try testing.expectEqual(@as(u32, 7), b.groups[1].meta.block_table.ne[0]);
    try testing.expectEqual(@as(u32, 2), b.groups[1].meta.block_table.ne[1]);
    try testing.expectEqual(@as(u32, 0), b.groups[0].meta.window);
    try testing.expectEqual(@as(u32, 16), b.groups[1].meta.window);
}

test "the architecture's pattern decides which layers slide" {
    var weights: Weights = undefined;
    weights.n_vocab = 40;
    var hp = testParams();
    const base: Arch = .{ .name = "t", .rope = .norm };
    var plain = base;
    // No pattern: the window in the file is ignored.
    hp.sliding_window = 32;
    var d: Decoder = .{ .hp = hp, .arch = &plain, .w = &weights };
    for (0..6) |l| try testing.expectEqual(@as(u32, 0), d.layerWindow(l));
    // Every layer, whatever the file says about a missing window.
    plain.swa_pattern = 1;
    for (0..6) |l| try testing.expectEqual(@as(u32, 32), d.layerWindow(l));
    d.hp.sliding_window = 0;
    for (0..6) |l| try testing.expectEqual(@as(u32, 0), d.layerWindow(l));
    // gemma3-like: every third layer attends to everything.
    d.hp.sliding_window = 32;
    var third = base;
    third.swa_pattern = 3;
    d.arch = &third;
    const want = [_]u32{ 32, 32, 0, 32, 32, 0 };
    for (want, 0..) |w, l| try testing.expectEqual(w, d.layerWindow(l));
    try testing.expect(d.kvSpec(0) == .sliding and d.kvSpec(2) == .full);
    try testing.expectEqual(@as(u32, 24), d.kvSpec(2).shape().dk);
    try testing.expectEqual(@as(u32, 32), d.kvSpec(1).window());
}
