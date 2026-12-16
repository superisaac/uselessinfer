//! Runs a model over one sequence: builds each step's batch, records the forward pass, executes it
//! on the backend and returns the logits of the last token. Long inputs are processed in chunks.
//! (The multi-sequence scheduler arrives with M3; this is the single-stream case.)
const std = @import("std");
const Allocator = std.mem.Allocator;
const backend = @import("../backend/backend.zig");
const tensor = @import("../core/tensor.zig");
const decoder = @import("../model/decoder.zig");
const kv_store = @import("../kv/store.zig");

const Backend = backend.Backend;
const Cmd = backend.Cmd;
const Workspace = tensor.Workspace;

pub const Error = error{
    /// The sequence would grow beyond the context size.
    ContextFull,
    EmptyInput,
    /// A token id is not in the vocabulary.
    TokenOutOfRange,
    InvalidArgument,
} || Allocator.Error || backend.Error || error{WorkspaceFull};

pub const Options = struct {
    /// Most tokens the sequence may hold.
    n_ctx: u32,
    /// Most tokens evaluated per step; longer inputs are split.
    max_batch: u32 = 512,
};

pub const Runner = struct {
    gpa: Allocator,
    be: Backend,
    dec: decoder.Decoder,
    store: kv_store.Store,
    /// On the heap: tensors point at `ws.buf`.
    ws: *Workspace,
    cmd: Cmd,
    /// Logits of the last evaluated token.
    logits: []f32,
    /// Host staging for the per-token inputs (tokens, positions, slots).
    staging: []i32,
    n_ctx: u32,
    max_batch: u32,
    /// Tokens already in the sequence.
    n_past: u32 = 0,

    pub fn init(gpa: Allocator, be: Backend, dec: decoder.Decoder, o: Options) Error!Runner {
        if (o.n_ctx == 0 or o.max_batch == 0 or o.n_ctx > std.math.maxInt(i32)) return error.InvalidArgument;
        const hp = dec.hp;
        const max_batch = @min(o.max_batch, o.n_ctx);
        var store = try kv_store.Store.init(gpa, be, .{
            .n_layer = hp.n_layer,
            .n_kv_heads = hp.n_head_kv,
            .dk = hp.head_dim,
            .dv = hp.head_dim_v,
            .n_slots = o.n_ctx,
            .block_size = o.n_ctx, // contiguous: one block holds the whole sequence
        });
        errdefer store.deinit();
        const ws = try gpa.create(Workspace);
        errdefer gpa.destroy(ws);
        ws.* = .{ .buf = try be.alloc(dec.workspaceBytes(max_batch, 1, 1, 1), .activations) };
        errdefer be.free(ws.buf);
        const logits = try gpa.alloc(f32, dec.w.n_vocab);
        errdefer gpa.free(logits);
        const staging = try gpa.alloc(i32, 3 * @as(usize, max_batch));
        return .{
            .gpa = gpa,
            .be = be,
            .dec = dec,
            .store = store,
            .ws = ws,
            .cmd = Cmd.init(gpa),
            .logits = logits,
            .staging = staging,
            .n_ctx = o.n_ctx,
            .max_batch = max_batch,
        };
    }

    pub fn deinit(r: *Runner) void {
        r.gpa.free(r.staging);
        r.gpa.free(r.logits);
        r.cmd.deinit();
        r.be.free(r.ws.buf);
        r.gpa.destroy(r.ws);
        r.store.deinit();
        r.* = undefined;
    }

    /// Start a new sequence (the cache is simply overwritten).
    pub fn reset(r: *Runner) void {
        r.n_past = 0;
    }

    /// Append `tokens` to the sequence and return the logits of the last one (valid until the
    /// next call).
    pub fn eval(r: *Runner, tokens: []const u32) Error![]const f32 {
        if (tokens.len == 0) return error.EmptyInput;
        if (tokens.len > r.n_ctx - r.n_past) return error.ContextFull;
        for (tokens) |t| if (t >= r.dec.w.n_vocab) return error.TokenOutOfRange;
        var done: usize = 0;
        while (done < tokens.len) {
            const n = @min(tokens.len - done, r.max_batch);
            try r.step(tokens[done..][0..n], done + n == tokens.len);
            done += n;
        }
        return r.logits;
    }

    fn step(r: *Runner, tokens: []const u32, want_logits: bool) Error!void {
        const n: u32 = @intCast(tokens.len);
        const n_logits: u32 = @intFromBool(want_logits);
        r.ws.reset();
        r.cmd.reset();
        const b = try decoder.Batch.alloc(r.ws, n, 1, 1, n_logits);
        const a = try decoder.Activations.alloc(r.ws, r.dec.hp, r.dec.w.n_vocab, n, n_logits);

        const ids = r.staging[0..n];
        const pos = r.staging[n..][0..n];
        for (tokens, ids, pos, 0..) |t, *id, *p, i| {
            id.* = @intCast(t);
            p.* = @intCast(r.n_past + i);
        }
        // A contiguous cache stores position p in slot p.
        try r.upload(b.tokens, ids);
        try r.upload(b.pos, pos);
        try r.upload(b.slots, pos);
        try r.upload(b.meta.q_start, &.{ 0, @as(i32, @intCast(n)) });
        try r.upload(b.meta.ctx_len, &.{@as(i32, @intCast(r.n_past + n))});
        try r.upload(b.meta.block_table, &.{0});
        if (want_logits) try r.upload(b.logits_idx, &.{@as(i32, @intCast(n - 1))});

        try r.dec.forward(&r.cmd, a, r.store.layers, b);
        try r.be.submit(r.cmd.slice());
        try r.be.sync();
        if (want_logits) try r.be.downloadTensor(a.logits, std.mem.sliceAsBytes(r.logits));
        r.n_past += n;
    }

    fn upload(r: *Runner, t: backend.Tensor, values: []const i32) Error!void {
        try r.be.uploadTensor(t, std.mem.sliceAsBytes(values));
    }
};

const testing = std.testing;
const gguf = @import("../gguf/gguf.zig");
const cpu = @import("../backend/cpu/cpu.zig");
const model = @import("../model/model.zig");
const Diag = @import("../core/diag.zig").Diag;

fn expectClose(want: []const f32, got: []const f32) !void {
    try testing.expectEqual(want.len, got.len);
    for (want, got) |a, b| try testing.expectApproxEqAbs(a, b, 1e-5 + 1e-5 * @abs(a));
}

test "chunking and incremental decoding give the same logits" {
    const bytes = try model.fixture.tinyLlama(testing.allocator, .{ .dtype = .q8_0 });
    defer testing.allocator.free(bytes);
    var f = try gguf.File.parse(testing.allocator, bytes);
    defer f.close(testing.io);
    const be = try cpu.create(testing.allocator);
    defer be.deinit();
    var diag: Diag = .{};
    var m = try model.Model.load(testing.allocator, be, &f, &diag);
    defer m.deinit();

    const tokens = [_]u32{ 3, 17, 5, 5, 39, 0, 12, 8, 21, 30, 2 };
    var whole = try Runner.init(testing.allocator, be, m.decoder(), .{ .n_ctx = 32 });
    defer whole.deinit();
    const want = try testing.allocator.dupe(f32, try whole.eval(&tokens));
    defer testing.allocator.free(want);
    for (want) |x| try testing.expect(std.math.isFinite(x));

    var chunked = try Runner.init(testing.allocator, be, m.decoder(), .{ .n_ctx = 32, .max_batch = 4 });
    defer chunked.deinit();
    try expectClose(want, try chunked.eval(&tokens));

    var steps = try Runner.init(testing.allocator, be, m.decoder(), .{ .n_ctx = 32 });
    defer steps.deinit();
    _ = try steps.eval(tokens[0..6]);
    for (tokens[6..10]) |t| _ = try steps.eval(&.{t});
    try expectClose(want, try steps.eval(tokens[10..]));
    try testing.expectEqual(@as(u32, tokens.len), steps.n_past);

    // reset starts over, and the answer does not depend on what was cached before
    steps.reset();
    try expectClose(want, try steps.eval(&tokens));
}

test "input errors" {
    const bytes = try model.fixture.tinyLlama(testing.allocator, .{});
    defer testing.allocator.free(bytes);
    var f = try gguf.File.parse(testing.allocator, bytes);
    defer f.close(testing.io);
    const be = try cpu.create(testing.allocator);
    defer be.deinit();
    var diag: Diag = .{};
    var m = try model.Model.load(testing.allocator, be, &f, &diag);
    defer m.deinit();
    var r = try Runner.init(testing.allocator, be, m.decoder(), .{ .n_ctx = 8 });
    defer r.deinit();
    try testing.expectError(error.EmptyInput, r.eval(&.{}));
    try testing.expectError(error.TokenOutOfRange, r.eval(&.{40})); // vocabulary has 40 entries
    _ = try r.eval(&.{ 1, 2, 3, 4, 5 });
    try testing.expectError(error.ContextFull, r.eval(&.{ 1, 2, 3, 4 }));
    _ = try r.eval(&.{ 1, 2, 3 }); // exactly full
    try testing.expectError(error.ContextFull, r.eval(&.{1}));
    try testing.expectError(error.InvalidArgument, Runner.init(testing.allocator, be, m.decoder(), .{ .n_ctx = 0 }));
}
