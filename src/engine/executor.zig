//! Runs one step of the model over any set of sequences: turns "these sequences, these new tokens" into the flat batch
//! the decoder wants (tokens, positions, per-group slot mappings and block tables, `q_start` / `ctx_len`, the rows that
//! need logits), records the forward pass, executes it on the backend and returns the logits. The scheduler and the
//! single-stream `Runner` both sit on top of it. Everything it needs is sized at init: a step allocates nothing.
const std = @import("std");
const Allocator = std.mem.Allocator;
const backend = @import("../backend/backend.zig");
const tensor = @import("../core/tensor.zig");
const decoder = @import("../model/decoder.zig");
const kv_manager = @import("../kv/manager.zig");
const kv_spec = @import("../kv/spec.zig");

const Backend = backend.Backend;
const Cmd = backend.Cmd;
const Manager = kv_manager.Manager;
const SeqId = kv_manager.SeqId;
const Workspace = tensor.Workspace;

pub const Error = error{InvalidArgument} || Allocator.Error || backend.Error || error{WorkspaceFull};

/// The new tokens of one sequence in a step.
pub const SeqStep = struct {
    seq: SeqId,
    tokens: []const u32,
    /// Speculated tokens: computed after `tokens`, at the positions that follow them (a draft the engine will verify).
    draft: []const u32 = &.{},
    /// Position of `tokens[0]` in the sequence (the tokens before it are already in the cache).
    pos0: u32,
    /// Return the logits of the last `rows` of the step's tokens (`tokens`, then `draft`): one row each, in order.
    rows: u32 = 0,
};

pub const Limits = struct {
    /// Most new tokens in one step.
    max_tokens: u32,
    max_seqs: u32,
    /// Most rows of logits a step returns; 0 means one per sequence.
    max_rows: u32 = 0,
};

/// Host-side copies of one group's inputs.
const GroupStage = struct {
    slots: []i32,
    q_start: []i32,
    ctx_len: []i32,
    table: []i32,
    window: u32,
    table_len: u32,
};

pub const Executor = struct {
    gpa: Allocator,
    be: Backend,
    dec: decoder.Decoder,
    view: decoder.KVView,
    /// On the heap: the tensors of a step point at `ws.buf`.
    ws: *Workspace,
    cmd: Cmd,
    limits: Limits,
    tokens: []i32,
    pos: []i32,
    logits_idx: []i32,
    groups: []GroupStage,
    /// The rows of logits that the steps asked for, `n_vocab` floats each, in the order of the steps.
    logits: []f32,

    /// `plan` is read here and not kept; `view` must stay valid for the executor's lifetime.
    pub fn init(gpa: Allocator, be: Backend, dec: decoder.Decoder, view: decoder.KVView, plan: *const kv_spec.Plan, lim: Limits) Error!Executor {
        if (lim.max_tokens == 0 or lim.max_seqs == 0 or plan.groups.len == 0 or plan.groups.len > decoder.max_groups)
            return error.InvalidArgument;
        var limits = lim;
        if (limits.max_rows == 0) limits.max_rows = limits.max_seqs;
        const n_groups = plan.groups.len;
        var shape: decoder.Shape = .{ .n_tok = lim.max_tokens, .n_seqs = lim.max_seqs, .n_logits = limits.max_rows, .n_groups = @intCast(n_groups) };
        for (plan.groups, 0..) |g, i| {
            shape.max_blocks[i] = g.table_len;
            shape.window[i] = g.spec.window();
        }
        const ws = try gpa.create(Workspace);
        errdefer gpa.destroy(ws);
        ws.* = .{ .buf = try be.alloc(dec.workspaceBytes(shape), .activations) };
        errdefer be.free(ws.buf);

        const tokens = try gpa.alloc(i32, lim.max_tokens);
        errdefer gpa.free(tokens);
        const pos = try gpa.alloc(i32, lim.max_tokens);
        errdefer gpa.free(pos);
        const logits_idx = try gpa.alloc(i32, limits.max_rows);
        errdefer gpa.free(logits_idx);
        const logits = try gpa.alloc(f32, @as(usize, limits.max_rows) * dec.w.n_vocab);
        errdefer gpa.free(logits);
        const groups = try gpa.alloc(GroupStage, n_groups);
        errdefer gpa.free(groups);
        var made: usize = 0;
        errdefer for (groups[0..made]) |g| freeStage(gpa, g);
        for (groups, plan.groups) |*stage, g| {
            stage.* = .{
                .slots = try gpa.alloc(i32, lim.max_tokens),
                .q_start = undefined,
                .ctx_len = undefined,
                .table = undefined,
                .window = g.spec.window(),
                .table_len = g.table_len,
            };
            errdefer gpa.free(stage.slots);
            stage.q_start = try gpa.alloc(i32, lim.max_seqs + 1);
            errdefer gpa.free(stage.q_start);
            stage.ctx_len = try gpa.alloc(i32, lim.max_seqs);
            errdefer gpa.free(stage.ctx_len);
            stage.table = try gpa.alloc(i32, @as(usize, lim.max_seqs) * g.table_len);
            made += 1;
        }
        return .{
            .gpa = gpa,
            .be = be,
            .dec = dec,
            .view = view,
            .ws = ws,
            .cmd = Cmd.init(gpa),
            .limits = limits,
            .tokens = tokens,
            .pos = pos,
            .logits_idx = logits_idx,
            .groups = groups,
            .logits = logits,
        };
    }

    fn freeStage(gpa: Allocator, g: GroupStage) void {
        gpa.free(g.slots);
        gpa.free(g.q_start);
        gpa.free(g.ctx_len);
        gpa.free(g.table);
    }

    pub fn deinit(ex: *Executor) void {
        for (ex.groups) |g| freeStage(ex.gpa, g);
        ex.gpa.free(ex.groups);
        ex.gpa.free(ex.logits);
        ex.gpa.free(ex.logits_idx);
        ex.gpa.free(ex.pos);
        ex.gpa.free(ex.tokens);
        ex.cmd.deinit();
        ex.be.free(ex.ws.buf);
        ex.gpa.destroy(ex.ws);
        ex.* = undefined;
    }

    /// Run the new tokens of `steps` (distinct sequences of `mgr`, whose tables must already cover them) through the
    /// model. Returns the logits rows that the steps asked for, in order: `n_vocab` floats each, valid until the next
    /// call.
    pub fn run(ex: *Executor, mgr: *const Manager, steps: []const SeqStep) Error![]const f32 {
        const n_vocab = ex.dec.w.n_vocab;
        var n_tok: u32 = 0;
        var n_logits: u32 = 0;
        for (steps) |s| {
            const n: u32 = @intCast(s.tokens.len + s.draft.len);
            if (s.rows > n) return error.InvalidArgument;
            n_tok += n;
            n_logits += s.rows;
        }
        if (steps.len == 0 or steps.len > ex.limits.max_seqs or n_tok == 0 or n_tok > ex.limits.max_tokens or n_logits > ex.limits.max_rows)
            return error.InvalidArgument;
        const n_seqs: u32 = @intCast(steps.len);

        var shape: decoder.Shape = .{ .n_tok = n_tok, .n_seqs = n_seqs, .n_logits = n_logits, .n_groups = @intCast(ex.groups.len) };
        for (ex.groups, 0..) |g, gi| {
            var widest: u32 = 1;
            for (steps) |s| widest = @max(widest, mgr.tableLen(s.seq, gi));
            shape.max_blocks[gi] = widest;
            shape.window[gi] = g.window;
        }
        ex.ws.reset();
        ex.cmd.reset();
        const b = try decoder.Batch.alloc(ex.ws, shape);
        const a = try decoder.Activations.alloc(ex.ws, ex.dec.hp, n_vocab, n_tok, n_logits);

        // Flatten the sequences: tokens and positions, the slot of every token in every group, where each sequence
        // starts and how long its context is, and which rows need logits.
        var t: usize = 0;
        var row: usize = 0;
        for (steps, 0..) |s, si| {
            for (ex.groups) |g| g.q_start[si] = @intCast(t);
            var k: u32 = 0; // tokens of this sequence so far
            for ([_][]const u32{ s.tokens, s.draft }) |part| for (part) |tok| {
                if (tok >= n_vocab) return error.InvalidArgument;
                const pos: u32 = s.pos0 + k;
                ex.tokens[t] = @intCast(tok);
                ex.pos[t] = @intCast(pos);
                for (ex.groups, 0..) |g, gi| g.slots[t] = @intCast(mgr.slot(s.seq, gi, pos));
                t += 1;
                k += 1;
            };
            for (ex.groups) |g| g.ctx_len[si] = @intCast(s.pos0 + k);
            for (0..s.rows) |r| {
                ex.logits_idx[row] = @intCast(t - s.rows + r);
                row += 1;
            }
        }
        for (ex.groups) |g| g.q_start[steps.len] = @intCast(t);

        try ex.upload(b.tokens, ex.tokens[0..n_tok]);
        try ex.upload(b.pos, ex.pos[0..n_tok]);
        if (n_logits > 0) try ex.upload(b.logits_idx, ex.logits_idx[0..n_logits]);
        for (ex.groups, b.groups[0..ex.groups.len], 0..) |g, inputs, gi| {
            const width = shape.max_blocks[gi];
            const table = g.table[0 .. @as(usize, width) * n_seqs];
            for (steps, 0..) |s, si| {
                const dst = table[si * width ..][0..width];
                const n = mgr.fillTable(s.seq, gi, dst);
                @memset(dst[n..], 0);
            }
            try ex.upload(inputs.slots, g.slots[0..n_tok]);
            try ex.upload(inputs.meta.q_start, g.q_start[0 .. n_seqs + 1]);
            try ex.upload(inputs.meta.ctx_len, g.ctx_len[0..n_seqs]);
            try ex.upload(inputs.meta.block_table, table);
        }

        try ex.dec.forward(&ex.cmd, a, ex.view, b);
        try ex.be.submit(ex.cmd.slice());
        try ex.be.sync();
        const out = ex.logits[0 .. @as(usize, n_logits) * n_vocab];
        if (n_logits > 0) try ex.be.downloadTensor(a.logits, std.mem.sliceAsBytes(out));
        return out;
    }

    fn upload(ex: *Executor, t: backend.Tensor, values: []const i32) Error!void {
        try ex.be.uploadTensor(t, std.mem.sliceAsBytes(values));
    }
};
