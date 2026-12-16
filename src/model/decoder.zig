//! The generic decoder: records the ops of one forward pass over a batch of tokens. Architectures
//! differ only through `Arch` and the hyperparameters; there is no per-model forward function.
//!
//! Ops run in recorded order, so the per-layer temporaries are allocated once and reused by every
//! layer.
const std = @import("std");
const backend = @import("../backend/backend.zig");
const tensor = @import("../core/tensor.zig");
const Arch = @import("arch.zig").Arch;
const HParams = @import("hparams.zig").HParams;
const Weights = @import("weights.zig").Weights;

const AttnMeta = backend.AttnMeta;
const Cmd = backend.Cmd;
const KVLayer = backend.KVLayer;
const Tensor = backend.Tensor;
const Workspace = tensor.Workspace;

/// The integer inputs of one step. They are allocated from the step workspace and filled in by
/// the runner (uploaded, for backends with their own memory).
pub const Batch = struct {
    n_tok: u32,
    /// How many tokens get logits (those listed in `logits_idx`).
    n_logits: u32,
    tokens: Tensor,
    pos: Tensor,
    /// KV slot of each token.
    slots: Tensor,
    logits_idx: Tensor,
    meta: AttnMeta,

    pub fn alloc(ws: *Workspace, n_tok: u32, n_seqs: u32, max_blocks: u32, n_logits: u32) error{WorkspaceFull}!Batch {
        return .{
            .n_tok = n_tok,
            .n_logits = n_logits,
            .tokens = try ws.alloc(.i32, &.{n_tok}),
            .pos = try ws.alloc(.i32, &.{n_tok}),
            .slots = try ws.alloc(.i32, &.{n_tok}),
            .logits_idx = try ws.alloc(.i32, &.{n_logits}),
            .meta = .{
                .n_seqs = n_seqs,
                .q_start = try ws.alloc(.i32, &.{n_seqs + 1}),
                .ctx_len = try ws.alloc(.i32, &.{n_seqs}),
                .block_table = try ws.alloc(.i32, &.{ max_blocks, n_seqs }),
            },
        };
    }
};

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
    gate: Tensor,
    up: Tensor,
    act: Tensor,
    /// The rows of `x` that get logits, then their normalized form.
    last: Tensor,
    logits: Tensor,

    pub fn alloc(ws: *Workspace, hp: HParams, n_vocab: u32, n_tok: u32, n_logits: u32) error{WorkspaceFull}!Activations {
        return .{
            .x = try ws.alloc(.f32, &.{ hp.n_embd, n_tok }),
            .h = try ws.alloc(.f32, &.{ hp.n_embd, n_tok }),
            .q = try ws.alloc(.f32, &.{ hp.qDim(), n_tok }),
            .k = try ws.alloc(.f32, &.{ hp.kDim(), n_tok }),
            .v = try ws.alloc(.f32, &.{ hp.vDim(), n_tok }),
            .attn = try ws.alloc(.f32, &.{ hp.n_head * hp.head_dim_v, n_tok }),
            .proj = try ws.alloc(.f32, &.{ hp.n_embd, n_tok }),
            .gate = try ws.alloc(.f32, &.{ hp.n_ff, n_tok }),
            .up = try ws.alloc(.f32, &.{ hp.n_ff, n_tok }),
            .act = try ws.alloc(.f32, &.{ hp.n_ff, n_tok }),
            .last = try ws.alloc(.f32, &.{ hp.n_embd, n_logits }),
            .logits = try ws.alloc(.f32, &.{ n_vocab, n_logits }),
        };
    }
};

pub const Decoder = struct {
    hp: HParams,
    arch: *const Arch,
    w: *const Weights,

    /// Workspace bytes a step needs, measured by allocating from a workspace without memory.
    pub fn workspaceBytes(d: Decoder, n_tok: u32, n_seqs: u32, max_blocks: u32, n_logits: u32) usize {
        var ws: Workspace = .{ .buf = .{ .host = null, .len = std.math.maxInt(usize) } };
        _ = Batch.alloc(&ws, n_tok, n_seqs, max_blocks, n_logits) catch unreachable;
        _ = Activations.alloc(&ws, d.hp, d.w.n_vocab, n_tok, n_logits) catch unreachable;
        return ws.peak;
    }

    /// Record the forward pass of `b`. With `b.n_logits > 0` the logits of the tokens in
    /// `b.logits_idx` end up in `a.logits` (`[n_vocab, n_logits]`).
    pub fn forward(d: Decoder, cmd: *Cmd, a: Activations, kv: []const KVLayer, b: Batch) !void {
        const hp = d.hp;
        const w = d.w;
        std.debug.assert(kv.len == w.layers.len);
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
        for (w.layers, kv) |l, layer_kv| {
            // attention block
            try cmd.rmsnorm(a.h, a.x, l.attn_norm, hp.rms_eps);
            try cmd.matmul(a.q, a.h, l.wq);
            try cmd.matmul(a.k, a.h, l.wk);
            try cmd.matmul(a.v, a.h, l.wv);
            try cmd.rope(q3, k3, b.pos, rope);
            try cmd.kvWrite(layer_kv, k3, v3, b.slots);
            try cmd.attention(a.attn, q3, layer_kv, b.meta, scale, 0);
            try cmd.matmul(a.proj, a.attn, l.wo);
            try cmd.add(a.x, a.x, a.proj);
            // feed-forward block
            try cmd.rmsnorm(a.h, a.x, l.ffn_norm, hp.rms_eps);
            try cmd.matmul(a.gate, a.h, l.ffn_gate);
            try cmd.matmul(a.up, a.h, l.ffn_up);
            try cmd.actMul(a.act, a.gate, a.up, d.arch.act);
            try cmd.matmul(a.proj, a.act, l.ffn_down);
            try cmd.add(a.x, a.x, a.proj);
        }
        if (b.n_logits > 0) {
            try cmd.getRows(a.last, a.x, b.logits_idx);
            try cmd.rmsnorm(a.last, a.last, w.output_norm, hp.rms_eps);
            try cmd.matmul(a.logits, a.last, w.output);
        }
    }
};

test "workspace measurement covers a real allocation" {
    const hp: HParams = .{
        .n_layer = 1,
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
    var weights: Weights = undefined;
    weights.n_vocab = 40;
    const d: Decoder = .{ .hp = hp, .arch = &@import("arch/llama.zig").arch, .w = &weights };
    const bytes = d.workspaceBytes(7, 1, 1, 1);
    var mem: [64 * 1024]u8 align(64) = undefined;
    var ws: Workspace = .{ .buf = .{ .host = &mem, .len = bytes } };
    _ = try Batch.alloc(&ws, 7, 1, 1, 1);
    const a = try Activations.alloc(&ws, hp, 40, 7, 1);
    try std.testing.expectEqual(bytes, ws.peak);
    try std.testing.expectEqual(@as(usize, 64 * 7 * 4), a.x.nbytes());
    // One byte less must not fit.
    ws = .{ .buf = .{ .host = &mem, .len = bytes - 1 } };
    _ = try Batch.alloc(&ws, 7, 1, 1, 1);
    try std.testing.expectError(error.WorkspaceFull, Activations.alloc(&ws, hp, 40, 7, 1));
}
