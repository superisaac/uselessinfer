//! The engine: continuous batching over a paged KV cache. Requests are added at any time; each `step` asks the
//! scheduler what to compute (running requests first, waiting ones within a token budget, the cache's blocks allocated
//! or preempted as needed), runs it as one batch through the executor, and samples a token for every request that
//! reached the end of its tokens. Everything is sized when the engine is created.
//!
//! With speculative decoding (`Options.spec`) a request may carry a draft: guessed tokens that follow its own and are
//! computed in the same step. Row `j` of its logits is the model's opinion after the `j`-th drafted token, so the engine
//! samples row 0 with the request's own sampler, and if the sampled token is the first drafted one, row 1, and so on:
//! every token is sampled from the row it would have had without drafts, with the request's own random stream and
//! history, so the output is the same, token for token, whatever the sampler is; the drafted tokens that were confirmed
//! save their steps.
//!
//! The engine is single-threaded: whoever drives it calls `step` in a loop and reads `events` after each call. (Threads
//! and a request queue around it are the server's business, M6.)
const std = @import("std");
const Allocator = std.mem.Allocator;
const backend = @import("../backend/backend.zig");
const decoder = @import("../model/decoder.zig");
const kv_cache = @import("../kv/cache.zig");
const kv_manager = @import("../kv/manager.zig");
const kv_spec = @import("../kv/spec.zig");
const kv_store = @import("../kv/store.zig");
const kv_tier = @import("../kv/tier.zig");

pub const executor = @import("executor.zig");
pub const fingerprint = @import("fingerprint.zig");
pub const request = @import("request.zig");
pub const runner = @import("runner.zig");
pub const sampler = @import("sampler.zig");
pub const scheduler = @import("scheduler.zig");
pub const spec = @import("spec.zig");

pub const Executor = executor.Executor;
pub const Runner = runner.Runner;
pub const Sampler = sampler.Sampler;
pub const Event = request.Event;
pub const FinishReason = request.FinishReason;
pub const RequestId = request.RequestId;
pub const RequestParams = request.Params;
pub const Stats = scheduler.Stats;

const Backend = backend.Backend;
const Request = request.Request;

pub const Error = error{
    EmptyPrompt,
    /// The prompt leaves no room for even one generated token.
    PromptTooLong,
    TokenOutOfRange,
    InvalidArgument,
    /// Work is waiting but nothing fits in the cache (the plan makes this impossible for valid requests).
    NoProgress,
} || Allocator.Error || backend.Error || executor.Error || kv_spec.Error || kv_tier.Tier.Error;

/// Called with the raw logits row of every request that is about to be sampled (debug options and tests).
pub const Observer = struct {
    ctx: ?*anyopaque = null,
    onLogits: *const fn (ctx: ?*anyopaque, id: RequestId, logits: []const f32) void,
};

pub const Options = struct {
    /// Requests running at once.
    max_num_seqs: u32 = 8,
    /// Most new tokens computed in one step, across all requests.
    max_num_batched_tokens: u32 = 512,
    /// Longest sequence, prompt and output together.
    max_model_len: u32,
    kv: kv_spec.KVConfig = .{},
    /// The memory `kv.budget.fraction` is a fraction of; 0 asks the system for its physical memory.
    memory_bytes: u64 = 0,
    /// The tiers of the prefix cache read and write files, which needs this (`kv.tier`).
    io: ?std.Io = null,
    /// Speculative decoding (off unless `max_draft` is set); it never changes what a request produces. The engine keeps the
    /// settings as they were resolved for its model (`opts.spec`).
    spec: spec.Config = .{},
    observer: ?Observer = null,
};

pub const Engine = struct {
    gpa: Allocator,
    dec: decoder.Decoder,
    opts: Options,
    plan: kv_spec.Plan,
    store: kv_store.Store,
    mgr: kv_manager.Manager,
    exec: executor.Executor,
    sched: scheduler.Scheduler,
    /// Present when `kv.prefix_cache` is on, and the tiers behind it when `kv.tier` is set.
    cache: ?*kv_cache.PrefixCache,
    tier: ?*kv_tier.Tier,
    scratch: sampler.Scratch,
    steps: std.ArrayList(executor.SeqStep),
    out: std.ArrayList(Event),
    next_id: RequestId = 1,

    /// The engine points at itself (the scheduler at the manager, the executor at the store), so it lives on the heap.
    pub fn create(gpa: Allocator, be: Backend, dec: decoder.Decoder, o: Options) Error!*Engine {
        if (o.max_num_seqs == 0 or o.max_num_batched_tokens == 0 or o.max_model_len == 0) return error.InvalidArgument;
        try o.spec.validate();
        const spec_cfg = o.spec.resolved(dec.hp.n_expert > 0);
        try spec_cfg.validate();
        // Rows of logits a step can ask for: one per request, and the drafted tokens of each.
        const max_rows = std.math.mul(u32, o.max_num_seqs, 1 + spec_cfg.max_draft) catch return error.InvalidArgument;
        const e = try gpa.create(Engine);
        errdefer gpa.destroy(e);
        e.gpa = gpa;
        e.dec = dec;
        e.opts = o;
        e.opts.spec = spec_cfg;
        e.next_id = 1;
        // A step never computes more tokens than the longest sequence has.
        const max_tokens = @min(o.max_num_batched_tokens, o.max_model_len);
        e.opts.max_num_batched_tokens = max_tokens;

        const specs = try gpa.alloc(kv_spec.KVSpec, dec.hp.n_layer);
        defer gpa.free(specs);
        dec.kvSpecs(specs);
        const memory = if (o.memory_bytes != 0) o.memory_bytes else std.process.totalSystemMemory() catch 0;
        e.plan = try kv_spec.plan(gpa, specs, o.kv, .{
            .max_num_seqs = o.max_num_seqs,
            .max_model_len = o.max_model_len,
            .max_num_batched_tokens = max_tokens,
        }, memory);
        errdefer e.plan.deinit();
        e.store = try kv_store.Store.init(gpa, be, &e.plan);
        errdefer e.store.deinit();

        const cfgs = try gpa.alloc(kv_manager.GroupConfig, e.plan.groups.len);
        defer gpa.free(cfgs);
        for (cfgs, e.plan.groups) |*c, g| c.* = .{ .block_size = g.block_size, .n_blocks = g.n_blocks, .window = g.spec.window(), .table_len = g.table_len };
        e.mgr = try kv_manager.Manager.init(gpa, cfgs, o.max_num_seqs);
        errdefer e.mgr.deinit();
        e.exec = try executor.Executor.init(gpa, be, dec, .{ .layers = e.store.layers, .layer_group = e.plan.layer_group }, &e.plan, .{
            .max_tokens = max_tokens,
            .max_seqs = o.max_num_seqs,
            .max_rows = max_rows,
        });
        errdefer e.exec.deinit();
        e.scratch = try sampler.Scratch.init(gpa, dec.w.n_vocab);
        errdefer e.scratch.deinit();
        e.sched = try scheduler.Scheduler.init(gpa, &e.mgr, .{
            .max_num_seqs = o.max_num_seqs,
            .max_num_batched_tokens = max_tokens,
            .max_model_len = o.max_model_len,
            .spec = spec_cfg,
        });
        errdefer e.sched.deinit();
        e.steps = try std.ArrayList(executor.SeqStep).initCapacity(gpa, o.max_num_seqs);
        errdefer e.steps.deinit(gpa);
        e.out = try std.ArrayList(Event).initCapacity(gpa, max_rows);
        errdefer e.out.deinit(gpa);

        e.tier = null;
        e.cache = null;
        if (o.kv.prefix_cache) {
            if (o.kv.tier) |tc| {
                const io = o.io orelse return error.InvalidArgument;
                e.tier = try kv_tier.Tier.create(gpa, io, &e.store, &e.plan, fingerprint.compute(dec, &e.plan), tc);
            }
            errdefer if (e.tier) |t| t.destroy();
            e.cache = try kv_cache.PrefixCache.create(gpa, &e.mgr, if (e.tier) |t| t.hooks() else null);
            e.sched.cache = e.cache;
        }
        return e;
    }

    /// Release everything, including requests that are still queued or running.
    pub fn destroy(e: *Engine) void {
        const gpa = e.gpa;
        for (e.sched.running.items) |r| r.destroy();
        while (e.sched.waiting.popFront()) |r| r.destroy();
        if (e.cache) |c| {
            _ = c.flush(std.math.maxInt(usize)); // what the persistent tier does not have yet
            c.destroy();
        }
        if (e.tier) |t| t.destroy();
        e.out.deinit(gpa);
        e.steps.deinit(gpa);
        e.sched.deinit();
        e.scratch.deinit();
        e.exec.deinit();
        e.mgr.deinit();
        e.store.deinit();
        e.plan.deinit();
        gpa.destroy(e);
    }

    /// Queue a request. The prompt is copied. The tokens it generates arrive as events of later `step`s.
    pub fn add(e: *Engine, prompt: []const u32, params: RequestParams) Error!RequestId {
        if (prompt.len == 0) return error.EmptyPrompt;
        if (prompt.len >= e.opts.max_model_len) return error.PromptTooLong;
        for (prompt) |t| if (t >= e.dec.w.n_vocab) return error.TokenOutOfRange;
        if (params.max_tokens == 0) return error.InvalidArgument;
        try params.sampling.validate();
        if (params.logprobs) |n| if (n > request.max_top_logprobs) return error.InvalidArgument;
        const req = try Request.create(e.gpa, e.next_id, prompt, params, e.opts.max_model_len);
        errdefer req.destroy();
        try e.sched.add(req);
        e.next_id += 1;
        return req.id;
    }

    /// Drop a request, queued or running, and free its cache blocks. Returns false if there is no such request (it may
    /// have finished). No event is produced for it.
    pub fn abort(e: *Engine, id: RequestId) Allocator.Error!bool {
        const req = (try e.sched.abort(id)) orelse return false;
        req.destroy();
        return true;
    }

    pub fn hasWork(e: *const Engine) bool {
        return e.sched.hasWork();
    }

    /// The tokens sampled by the last `step`, in the order of the batch. Valid until the next `step`.
    pub fn events(e: *const Engine) []const Event {
        return e.out.items;
    }

    pub fn stats(e: *const Engine) Stats {
        return e.sched.stats;
    }

    /// What the tiers of the prefix cache hold and did; null without tiers.
    pub fn tierStats(e: *const Engine) ?kv_tier.Stats {
        return if (e.tier) |t| t.snapshot() else null;
    }

    /// Hand at most `limit` blocks that are only in the pool to the persistent tier (the server does this when idle);
    /// returns how many it saved.
    pub fn flushCache(e: *Engine, limit: usize) usize {
        return if (e.cache) |c| c.flush(limit) else 0;
    }

    /// Run one step: schedule, compute, sample. Does nothing when there is no work.
    pub fn step(e: *Engine) Error!void {
        e.out.clearRetainingCapacity();
        if (!e.sched.hasWork()) return;
        const entries = try e.sched.schedule();
        e.steps.clearRetainingCapacity();
        for (entries) |en| {
            const req = en.req;
            // A step that reaches the end of the request's tokens samples the next one from its last row, and the drafted
            // tokens after it have a row each.
            const ends = req.n_computed + en.n_new == req.tokens.items.len;
            e.steps.appendAssumeCapacity(.{
                .seq = req.seq.?,
                .tokens = req.tokens.items[req.n_computed..][0..en.n_new],
                .draft = en.draft,
                .pos0 = req.n_computed,
                .rows = if (ends) 1 + @as(u32, @intCast(en.draft.len)) else 0,
            });
        }
        const logits = try e.exec.run(&e.mgr, e.steps.items);
        const n_vocab = e.dec.w.n_vocab;
        var row: usize = 0;
        for (entries, e.steps.items) |en, st| {
            const req = en.req;
            if (st.rows == 0) {
                e.sched.advanceBy(req, en.n_new);
                continue;
            }
            const rows = logits[row * n_vocab ..][0 .. st.rows * n_vocab];
            row += st.rows;
            if (en.draft.len > 0) {
                e.verify(en, rows);
                continue;
            }
            e.sched.advanceBy(req, en.n_new);
            if (e.sampleRow(req, rows) != null) e.release(req);
        }
    }

    /// Sample the next token of `req` from its logits and record the event. Returns why the request is done, if it is;
    /// the caller then releases it.
    fn sampleRow(e: *Engine, req: *Request, logits: []const f32) ?FinishReason {
        if (e.opts.observer) |ob| ob.onLogits(ob.ctx, req.id, logits);
        const token = req.sampler.sample(&e.scratch, logits, req.history());
        var ev: Event = .{ .id = req.id, .token = token };
        if (req.params.logprobs) |n| {
            const lp = sampler.logprobs(&e.scratch, logits, token, ev.top[0..n]);
            ev.logprob = lp.chosen;
            ev.n_top = @intCast(lp.n_top);
        }
        req.tokens.appendAssumeCapacity(token);
        ev.finish = if (req.isStop(token))
            .stop
        else if (req.nOutput() >= req.params.max_tokens)
            .length
        else if (req.tokens.items.len >= e.opts.max_model_len)
            .context
        else
            null;
        e.out.appendAssumeCapacity(ev);
        return ev.finish;
    }

    fn release(e: *Engine, req: *Request) void {
        e.sched.finish(req);
        req.destroy();
    }

    /// The step computed `en.draft` after the request's own tokens, and `rows` holds one row of logits for the last of
    /// those tokens and one for each drafted token. Sample row 0; the sampled token is emitted like any other. If it is
    /// the first drafted token, the model agrees with the draft so far, row 1 was computed with the right context and is
    /// sampled next, and so on, until a token differs from the draft (it corrects it), the draft is used up (the last token
    /// is a bonus) or the request is done. The cache holds the request's own tokens and the drafted tokens that were
    /// confirmed, and that is all `n_computed` counts: the rest is overwritten by the next step.
    fn verify(e: *Engine, en: scheduler.Entry, rows: []const f32) void {
        const req = en.req;
        const n_vocab = e.dec.w.n_vocab;
        var accepted: u32 = 0;
        var done: ?FinishReason = null;
        var j: usize = 0;
        while (true) {
            done = e.sampleRow(req, rows[j * n_vocab ..][0..n_vocab]);
            const hit = j < en.draft.len and req.tokens.items[req.tokens.items.len - 1] == en.draft[j];
            accepted += @intFromBool(hit);
            j += 1;
            if (done != null or !hit) break;
        }
        e.sched.advanceBy(req, en.n_new + accepted);
        e.sched.settleDraft(req, @intCast(en.draft.len), accepted);
        if (done != null) e.release(req);
    }
};

test {
    _ = executor;
    _ = spec;
    _ = fingerprint;
    _ = request;
    _ = runner;
    _ = sampler;
    _ = scheduler;
}

const testing = std.testing;
const fixture = @import("../model/fixture.zig");

/// Run the engine until it has nothing left to do, collecting the tokens of every request.
fn drain(e: *Engine, out: *std.AutoHashMap(RequestId, std.ArrayList(u32))) !void {
    var guard: usize = 0;
    while (e.hasWork()) : (guard += 1) {
        try testing.expect(guard < 10_000);
        try e.step();
        for (e.events()) |ev| {
            const slot = try out.getOrPut(ev.id);
            if (!slot.found_existing) slot.value_ptr.* = .empty;
            try slot.value_ptr.append(testing.allocator, ev.token);
        }
    }
}

fn freeTokens(out: *std.AutoHashMap(RequestId, std.ArrayList(u32))) void {
    var it = out.valueIterator();
    while (it.next()) |l| l.deinit(testing.allocator);
    out.deinit();
}

fn greedyAlone(l: *fixture.Loaded, prompt: []const u32, n: usize, kv: kv_spec.KVConfig, out: *std.ArrayList(u32)) !void {
    var r = try Runner.init(testing.allocator, l.be, l.model.decoder(), .{ .n_ctx = 64, .dtype_k = kv.dtype_k, .dtype_v = kv.dtype_v, .window = kv.window });
    defer r.deinit();
    var logits = try r.eval(prompt);
    for (0..n) |_| {
        const t = sampler.argmax(logits);
        try out.append(testing.allocator, t);
        logits = try r.eval(&.{t});
    }
}

test "a request generates its tokens, ends at max_tokens and matches the single-stream runner" {
    const l = try fixture.Loaded.init(testing.allocator, .{}, .{});
    defer l.deinit();
    const e = try Engine.create(testing.allocator, l.be, l.model.decoder(), .{
        .max_model_len = 64,
        .max_num_seqs = 2,
        .kv = .{ .block_size = 4, .budget = .{ .n_blocks = 40 } },
    });
    defer e.destroy();
    const prompt = [_]u32{ 3, 17, 5, 5, 39 };
    const id = try e.add(&prompt, .{ .max_tokens = 6 });
    var got = std.AutoHashMap(RequestId, std.ArrayList(u32)).init(testing.allocator);
    defer freeTokens(&got);
    try drain(e, &got);
    var want: std.ArrayList(u32) = .empty;
    defer want.deinit(testing.allocator);
    try greedyAlone(l, &prompt, 6, .{}, &want);
    try testing.expectEqualSlices(u32, want.items, got.get(id).?.items);
    try testing.expectEqual(@as(u32, 40), e.mgr.freeBlocks(0)); // everything went back
    try testing.expectEqual(@as(u64, 0), e.stats().preemptions);
}

test "stop ids, the context limit and the finish reasons" {
    const l = try fixture.Loaded.init(testing.allocator, .{}, .{});
    defer l.deinit();
    const e = try Engine.create(testing.allocator, l.be, l.model.decoder(), .{
        .max_model_len = 10,
        .kv = .{ .block_size = 4, .budget = .{ .n_blocks = 30 } },
    });
    defer e.destroy();
    const prompt = [_]u32{ 3, 17, 5, 5, 39, 1 };
    var free_run: std.ArrayList(u32) = .empty;
    defer free_run.deinit(testing.allocator);
    try greedyAlone(l, &prompt, 4, .{}, &free_run);

    // Unbounded max_tokens: the sequence stops at the model length (6 + 4 tokens), reported as `context`.
    _ = try e.add(&prompt, .{ .max_tokens = 1000 });
    var n: usize = 0;
    while (e.hasWork()) {
        try e.step();
        for (e.events()) |ev| {
            try testing.expectEqual(free_run.items[n], ev.token);
            n += 1;
            try testing.expect((ev.finish == null) == (n < 4));
            if (ev.finish) |f| try testing.expectEqual(FinishReason.context, f);
        }
    }
    try testing.expectEqual(@as(usize, 4), n);

    // A stop id ends the request at the second token, which is still reported.
    _ = try e.add(&prompt, .{ .max_tokens = 100, .stop_ids = &.{ 40 - 1, free_run.items[1] } });
    n = 0;
    while (e.hasWork()) {
        try e.step();
        for (e.events()) |ev| {
            n += 1;
            if (n == 2) {
                try testing.expectEqual(free_run.items[1], ev.token);
                try testing.expectEqual(FinishReason.stop, ev.finish.?);
            } else {
                try testing.expect(ev.finish == null);
            }
        }
    }
    try testing.expectEqual(@as(usize, 2), n);
}

test "bad requests are refused before they are queued" {
    const l = try fixture.Loaded.init(testing.allocator, .{}, .{});
    defer l.deinit();
    const e = try Engine.create(testing.allocator, l.be, l.model.decoder(), .{ .max_model_len = 8, .kv = .{ .budget = .{ .n_blocks = 8 } } });
    defer e.destroy();
    try testing.expectError(error.EmptyPrompt, e.add(&.{}, .{}));
    try testing.expectError(error.PromptTooLong, e.add(&.{ 1, 2, 3, 4, 5, 6, 7, 1 }, .{}));
    try testing.expectError(error.TokenOutOfRange, e.add(&.{ 1, 40 }, .{}));
    try testing.expectError(error.InvalidArgument, e.add(&.{1}, .{ .max_tokens = 0 }));
    try testing.expectError(error.InvalidArgument, e.add(&.{1}, .{ .sampling = .{ .top_p = 0 } }));
    try testing.expectError(error.InvalidArgument, e.add(&.{1}, .{ .logprobs = 21 }));
    try testing.expect(!e.hasWork());
    _ = try e.add(&.{ 1, 2, 3, 4, 5, 6, 7 }, .{}); // one token of room is enough
    try testing.expect(e.hasWork());
    try testing.expectError(error.InvalidArgument, Engine.create(testing.allocator, l.be, l.model.decoder(), .{ .max_model_len = 8, .max_num_seqs = 0 }));
}

test "abort frees a running request and a queued one" {
    const l = try fixture.Loaded.init(testing.allocator, .{}, .{});
    defer l.deinit();
    const e = try Engine.create(testing.allocator, l.be, l.model.decoder(), .{
        .max_model_len = 32,
        .max_num_seqs = 1,
        .kv = .{ .block_size = 4, .budget = .{ .n_blocks = 16 } },
    });
    defer e.destroy();
    const a = try e.add(&.{ 1, 2, 3, 4, 5 }, .{ .max_tokens = 20 });
    const b = try e.add(&.{ 6, 7 }, .{ .max_tokens = 3 });
    try e.step();
    try e.step();
    try testing.expect(e.mgr.freeBlocks(0) < 16);
    try testing.expect(try e.abort(a)); // running
    try testing.expectEqual(@as(u32, 16), e.mgr.freeBlocks(0));
    try testing.expect(!(try e.abort(a)));
    var got = std.AutoHashMap(RequestId, std.ArrayList(u32)).init(testing.allocator);
    defer freeTokens(&got);
    try drain(e, &got); // b was waiting and now runs to its end
    try testing.expectEqual(@as(usize, 3), got.get(b).?.items.len);
    try testing.expect(!(try e.abort(b)));
    // Aborting a queued request, and destroying the engine with requests inside, leaks nothing (the allocator checks).
    _ = try e.add(&.{ 1, 2 }, .{});
    const c = try e.add(&.{ 3, 4 }, .{});
    try testing.expect(try e.abort(c));
    try e.step();
    _ = try e.add(&.{ 5, 6 }, .{});
}

const Seen = struct {
    rows: usize = 0,
    ids: [4]RequestId = undefined,

    fn onLogits(ctx: ?*anyopaque, id: RequestId, logits: []const f32) void {
        const self: *Seen = @ptrCast(@alignCast(ctx.?));
        std.debug.assert(logits.len == 40);
        if (self.rows < self.ids.len) self.ids[self.rows] = id;
        self.rows += 1;
    }
};

test "the observer sees every sampled row; logprobs are reported on request" {
    const l = try fixture.Loaded.init(testing.allocator, .{}, .{});
    defer l.deinit();
    var seen: Seen = .{};
    const e = try Engine.create(testing.allocator, l.be, l.model.decoder(), .{
        .max_model_len = 32,
        .kv = .{ .block_size = 4, .budget = .{ .n_blocks = 16 } },
        .observer = .{ .ctx = &seen, .onLogits = Seen.onLogits },
    });
    defer e.destroy();
    const id = try e.add(&.{ 1, 2, 3 }, .{ .max_tokens = 3, .logprobs = 4 });
    while (e.hasWork()) {
        try e.step();
        for (e.events()) |ev| {
            try testing.expectEqual(id, ev.id);
            try testing.expect(ev.logprob.? <= 0);
            try testing.expectEqual(@as(u8, 4), ev.n_top);
            // Greedy: the sampled token is the likeliest one, with the best logprob.
            try testing.expectEqual(ev.token, ev.top[0].token);
            try testing.expectApproxEqAbs(ev.logprob.?, ev.top[0].logprob, 1e-6);
            for (ev.top[1..ev.n_top], ev.top[0 .. ev.n_top - 1]) |lo, hi| try testing.expect(lo.logprob <= hi.logprob);
        }
    }
    try testing.expectEqual(@as(usize, 3), seen.rows);
    try testing.expectEqual(id, seen.ids[0]);
}
