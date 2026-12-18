//! The single-stream API: one sequence in a contiguous cache, evaluated chunk by chunk, returning the logits of the last
//! token. It is the simplest way to run a model (the `bench` command and the oracle of the engine tests use it): a
//! one-sequence `Manager` and an `Executor`, with no scheduling in between.
const std = @import("std");
const Allocator = std.mem.Allocator;
const backend = @import("../backend/backend.zig");
const decoder = @import("../model/decoder.zig");
const kv_manager = @import("../kv/manager.zig");
const kv_spec = @import("../kv/spec.zig");
const kv_store = @import("../kv/store.zig");
const DType = @import("../core/dtype.zig").DType;
const executor = @import("executor.zig");

const Backend = backend.Backend;

pub const Error = error{
    /// The sequence would grow beyond the context size.
    ContextFull,
    EmptyInput,
    /// A token id is not in the vocabulary.
    TokenOutOfRange,
    InvalidArgument,
} || executor.Error || kv_spec.Error;

pub const Options = struct {
    /// Most tokens the sequence may hold.
    n_ctx: u32,
    /// Most tokens evaluated per step; longer inputs are split.
    max_batch: u32 = 512,
    /// Element types of the cache.
    dtype_k: DType = .f16,
    dtype_v: DType = .f16,
    /// Attend to at most this many recent tokens in every layer (0: what the model says).
    window: u32 = 0,
};

pub const Runner = struct {
    gpa: Allocator,
    dec: decoder.Decoder,
    plan: kv_spec.Plan,
    store: kv_store.Store,
    mgr: kv_manager.Manager,
    exec: executor.Executor,
    seq: kv_manager.SeqId,
    n_ctx: u32,
    max_batch: u32,
    /// Tokens already in the sequence.
    n_past: u32 = 0,

    pub fn init(gpa: Allocator, be: Backend, dec: decoder.Decoder, o: Options) Error!Runner {
        if (o.n_ctx == 0 or o.max_batch == 0 or o.n_ctx > std.math.maxInt(i32)) return error.InvalidArgument;
        const max_batch = @min(o.max_batch, o.n_ctx);
        const specs = try gpa.alloc(kv_spec.KVSpec, dec.hp.n_layer);
        defer gpa.free(specs);
        dec.kvSpecs(specs);
        // One block per group holds the whole context: the contiguous layout with a single sequence.
        var plan = try kv_spec.plan(gpa, specs, .{
            .layout = .contiguous,
            .dtype_k = o.dtype_k,
            .dtype_v = o.dtype_v,
            .window = o.window,
            .budget = .{ .n_blocks = 1 },
        }, .{ .max_num_seqs = 1, .max_model_len = o.n_ctx, .max_num_batched_tokens = max_batch }, 0);
        errdefer plan.deinit();
        var store = try kv_store.Store.init(gpa, be, &plan);
        errdefer store.deinit();
        const cfgs = try gpa.alloc(kv_manager.GroupConfig, plan.groups.len);
        defer gpa.free(cfgs);
        for (cfgs, plan.groups) |*c, g| c.* = .{ .block_size = g.block_size, .n_blocks = g.n_blocks, .window = g.spec.window(), .table_len = g.table_len };
        var mgr = try kv_manager.Manager.init(gpa, cfgs, 1);
        errdefer mgr.deinit();
        const seq = mgr.open().?;
        mgr.grow(seq, o.n_ctx) catch unreachable; // the plan gave every group one block per sequence
        var exec = try executor.Executor.init(gpa, be, dec, .{ .layers = store.layers, .layer_group = plan.layer_group }, &plan, .{
            .max_tokens = max_batch,
            .max_seqs = 1,
        });
        errdefer exec.deinit();
        return .{
            .gpa = gpa,
            .dec = dec,
            .plan = plan,
            .store = store,
            .mgr = mgr,
            .exec = exec,
            .seq = seq,
            .n_ctx = o.n_ctx,
            .max_batch = max_batch,
        };
    }

    pub fn deinit(r: *Runner) void {
        r.exec.deinit();
        r.mgr.deinit();
        r.store.deinit();
        r.plan.deinit();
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
        var logits: []const f32 = &.{};
        while (done < tokens.len) {
            const n = @min(tokens.len - done, r.max_batch);
            const last = done + n == tokens.len;
            logits = try r.exec.run(&r.mgr, &.{.{
                .seq = r.seq,
                .tokens = tokens[done..][0..n],
                .pos0 = r.n_past,
                .rows = @intFromBool(last),
            }});
            r.n_past += @intCast(n);
            done += n;
        }
        return logits;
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

test "a quantized cache that does not fit the head size is refused" {
    const bytes = try model.fixture.tinyLlama(testing.allocator, .{}); // head size 24: not a multiple of 32
    defer testing.allocator.free(bytes);
    var f = try gguf.File.parse(testing.allocator, bytes);
    defer f.close(testing.io);
    const be = try cpu.create(testing.allocator);
    defer be.deinit();
    var diag: Diag = .{};
    var m = try model.Model.load(testing.allocator, be, &f, &diag);
    defer m.deinit();
    try testing.expectError(error.BadHeadSize, Runner.init(testing.allocator, be, m.decoder(), .{ .n_ctx = 8, .dtype_k = .q8_0 }));
    var ok = try Runner.init(testing.allocator, be, m.decoder(), .{ .n_ctx = 8, .dtype_k = .bf16, .dtype_v = .f32 });
    ok.deinit();
}
