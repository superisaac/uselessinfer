//! What the engine tests share: a request, what it produced, the single-stream reference it must equal, and a driver
//! that runs a workload through an engine and checks the block pools after every step.
const std = @import("std");
const lib = @import("uselessinfer");

const testing = std.testing;
const gpa = testing.allocator;
const fixture = lib.model.fixture;
const engine = lib.engine;
const ref_model = @import("ref_model.zig");
const DType = lib.dtype.DType;
const Backend = lib.backend.Backend;
const Decoder = lib.model.Decoder;

/// Head size 32, so that every cache type fits a head; q8_0 weights, so that the integer kernels run.
pub const base_model: fixture.Options = .{ .dtype = .q8_0, .head_dim = 32 };

/// A request: the prompt and everything that decides what it generates.
pub const Job = struct {
    prompt: []const u32,
    params: engine.RequestParams = .{},
};

/// Element types and window of the cache (the window 0 leaves it to the model).
pub const Cache = struct {
    dtype_k: DType = .f16,
    dtype_v: DType = .f16,
    window: u32 = 0,
};

/// What a request produced: its tokens, the logits row each of them was sampled from, and why it ended.
pub const Trace = struct {
    tokens: std.ArrayList(u32) = .empty,
    logits: std.ArrayList(f32) = .empty,
    finish: ?engine.FinishReason = null,
    /// What the engine reported for each token (logprobs included); only an engine run has them.
    events: std.ArrayList(engine.Event) = .empty,

    pub fn deinit(t: *Trace) void {
        t.tokens.deinit(gpa);
        t.logits.deinit(gpa);
        t.events.deinit(gpa);
    }
};

pub fn freeTraces(traces: []Trace) void {
    for (traces) |*t| t.deinit();
    gpa.free(traces);
}

/// The job alone on a single-stream runner: the reference of every test. It samples with the engine's `Sampler` and ends
/// the request by the engine's rules (a stop token, then `max_tokens`, then the model length).
pub fn solo(be: Backend, dec: Decoder, job: Job, max_len: u32, cache: Cache) !Trace {
    var r = try engine.Runner.init(gpa, be, dec, .{
        .n_ctx = max_len,
        .dtype_k = cache.dtype_k,
        .dtype_v = cache.dtype_v,
        .window = cache.window,
    });
    defer r.deinit();
    var scratch = try engine.sampler.Scratch.init(gpa, dec.w.n_vocab);
    defer scratch.deinit();
    var sampler = engine.Sampler.init(job.params.sampling);
    var t: Trace = .{};
    errdefer t.deinit();
    var logits = try r.eval(job.prompt);
    while (true) {
        try t.logits.appendSlice(gpa, logits);
        const token = sampler.sample(&scratch, logits, .{ .prompt = job.prompt, .output = t.tokens.items });
        try t.tokens.append(gpa, token);
        if (std.mem.indexOfScalar(u32, job.params.stop_ids, token) != null) {
            t.finish = .stop;
        } else if (t.tokens.items.len >= job.params.max_tokens) {
            t.finish = .length;
        } else if (job.prompt.len + t.tokens.items.len >= max_len) {
            t.finish = .context;
        } else {
            logits = try r.eval(&.{token});
            continue;
        }
        return t;
    }
}

pub fn soloAll(be: Backend, dec: Decoder, jobs: []const Job, max_len: u32, cache: Cache) ![]Trace {
    const traces = try gpa.alloc(Trace, jobs.len);
    var made: usize = 0;
    errdefer {
        for (traces[0..made]) |*t| t.deinit();
        gpa.free(traces);
    }
    for (jobs, traces) |job, *t| {
        t.* = try solo(be, dec, job, max_len, cache);
        made += 1;
    }
    return traces;
}

/// Collects the logits row of every sampled token, by request.
const Recorder = struct {
    ids: []const engine.RequestId,
    traces: []Trace,
    ok: bool = true,

    fn observer(self: *Recorder) engine.Observer {
        return .{ .ctx = self, .onLogits = onLogits };
    }

    fn onLogits(ctx: ?*anyopaque, id: engine.RequestId, logits: []const f32) void {
        const self: *Recorder = @ptrCast(@alignCast(ctx.?));
        const i = std.mem.indexOfScalar(engine.RequestId, self.ids, id) orelse {
            self.ok = false;
            return;
        };
        self.traces[i].logits.appendSlice(gpa, logits) catch {
            self.ok = false;
        };
    }
};

/// Requests to cancel while the engine runs: `job` is aborted once `step` steps have been taken.
pub const Abort = struct { job: usize, step: usize };

const max_groups = lib.kv.spec.max_groups;

pub const Run = struct {
    traces: []Trace,
    stats: engine.Stats,
    n_groups: usize,
    /// Blocks of each group's pool, and the most that were in use at once.
    n_blocks: [max_groups]u32 = @splat(0),
    peak_used: [max_groups]u32 = @splat(0),
    /// What the tiers of the prefix cache held and did, when the engine had them.
    tier: ?lib.kv.tier.Stats = null,

    pub fn deinit(r: Run) void {
        freeTraces(r.traces);
    }
};

/// Add `jobs` to a new engine, step it until it is idle, and return what every request produced. After each step the
/// block pools are checked for consistency, and at the end every block must be back in its pool.
pub fn runEngine(be: Backend, dec: Decoder, jobs: []const Job, o_in: engine.Options, aborts: []const Abort) !Run {
    const traces = try gpa.alloc(Trace, jobs.len);
    @memset(traces, .{});
    errdefer freeTraces(traces);
    const ids = try gpa.alloc(engine.RequestId, jobs.len);
    defer gpa.free(ids);
    var recorder: Recorder = .{ .ids = ids, .traces = traces };
    var o = o_in;
    o.observer = recorder.observer();
    const e = try engine.Engine.create(gpa, be, dec, o);
    defer e.destroy();
    for (jobs, ids) |job, *id| id.* = try e.add(job.prompt, job.params);

    var run: Run = .{ .traces = traces, .stats = .{}, .n_groups = e.plan.groups.len };
    var steps: usize = 0;
    while (e.hasWork()) {
        try testing.expect(steps < 10_000); // a scheduler that stops making progress must not hang the test
        try e.step();
        steps += 1;
        try e.mgr.verify();
        if (e.cache) |c| try c.verify();
        for (e.plan.groups, 0..) |g, gi| {
            run.n_blocks[gi] = g.n_blocks;
            run.peak_used[gi] = @max(run.peak_used[gi], g.n_blocks - e.mgr.freeBlocks(gi));
        }
        for (e.events()) |ev| {
            const i = std.mem.indexOfScalar(engine.RequestId, ids, ev.id).?;
            try traces[i].tokens.append(gpa, ev.token);
            try traces[i].events.append(gpa, ev);
            if (ev.finish) |f| traces[i].finish = f;
        }
        for (aborts) |a| if (a.step == steps) try testing.expect(try e.abort(ids[a.job]));
    }
    try testing.expect(recorder.ok);
    for (e.plan.groups, 0..) |g, gi| try testing.expectEqual(g.n_blocks, e.mgr.freeBlocks(gi));
    run.stats = e.stats();
    run.tier = e.tierStats();
    return run;
}

/// `got` equals `want` bit for bit (rows of `n_vocab` values).
pub fn expectBitEqual(want: []const f32, got: []const f32, n_vocab: usize) !void {
    try testing.expectEqual(want.len, got.len);
    for (want, got, 0..) |a, b, i| {
        const x: u32 = @bitCast(a);
        const y: u32 = @bitCast(b);
        if (x != y) {
            std.debug.print("logits differ at row {d}, column {d}: {d} vs {d} (bits {x:0>8} vs {x:0>8})\n", .{ i / n_vocab, i % n_vocab, a, b, x, y });
            return error.TestExpectedEqual;
        }
    }
}

/// `got` equals `want` (rows of `n_vocab` values): bit for bit when `tol` is 0, else every row within `tol` of its largest
/// logit.
pub fn expectLogits(want: []const f32, got: []const f32, n_vocab: usize, tol: f32) !void {
    if (tol == 0) return expectBitEqual(want, got, n_vocab);
    try testing.expectEqual(want.len, got.len);
    for (0..want.len / n_vocab) |row| {
        const diff = ref_model.maxRelDiff(want[row * n_vocab ..][0..n_vocab], got[row * n_vocab ..][0..n_vocab]);
        if (!(diff <= tol)) {
            std.debug.print("logits row {d} differs by {d} of the largest logit, at most {d} allowed\n", .{ row, diff, tol });
            return error.TestExpectedApproxEqAbs;
        }
    }
}

pub const Compare = enum {
    /// Same tokens, same ending, same logits.
    complete,
    /// The request was cut short: `got` is the beginning of `want`.
    prefix,
};

/// `got` is `want` (or its beginning, by `how`): the same tokens, and logits that agree to `tol` (see `expectLogits`).
pub fn expectTrace(want: Trace, got: Trace, n_vocab: usize, how: Compare, tol: f32) !void {
    switch (how) {
        .complete => {
            try testing.expectEqualSlices(u32, want.tokens.items, got.tokens.items);
            try testing.expectEqual(want.finish, got.finish);
        },
        .prefix => {
            try testing.expect(got.tokens.items.len <= want.tokens.items.len);
            try testing.expectEqualSlices(u32, want.tokens.items[0..got.tokens.items.len], got.tokens.items);
        },
    }
    try expectLogits(want.logits.items[0 .. got.tokens.items.len * n_vocab], got.logits.items, n_vocab, tol);
}

pub fn expectTraces(want: []const Trace, got: []const Trace, n_vocab: usize, tol: f32) !void {
    try testing.expectEqual(want.len, got.len);
    for (want, got, 0..) |w, g, i| {
        errdefer std.debug.print("job {d}\n", .{i});
        try expectTrace(w, g, n_vocab, .complete, tol);
    }
}

/// Sampling with every stage on.
pub fn everyStage(seed: u64) engine.sampler.Params {
    return .{
        .temp = 0.8,
        .top_k = 12,
        .top_p = 0.95,
        .min_p = 0.02,
        .seed = seed,
        .repetition_penalty = 1.15,
        .frequency_penalty = 0.2,
    };
}

/// A source of drafts for speculative decoding that knows what every request is going to say: the continuation each job
/// has when it runs alone (`truth`), right, wrong or spoiled at a random place as the mode says, at random lengths. What the
/// drafts are does not matter for the exactness of speculation, only for which paths a test takes: confirmed in full, in
/// part, or not at all. Jobs are told apart by their prompts (the longest that starts the tokens wins).
pub const Script = struct {
    jobs: []const Job,
    truth: []const Trace,
    n_vocab: u32,
    prng: std.Random.DefaultPrng,
    mode: Mode,
    /// Drafts asked for.
    calls: u64 = 0,

    pub const Mode = enum {
        /// As long as allowed, and the truth for as far as there is some.
        right,
        /// A token that is not the truth, one to `out.len` of them.
        wrong,
        /// One to `out.len` tokens, the first of which are the truth.
        mixed,
    };

    pub fn init(jobs: []const Job, truth: []const Trace, n_vocab: u32, seed: u64, mode: Mode) Script {
        return .{ .jobs = jobs, .truth = truth, .n_vocab = n_vocab, .prng = .init(seed), .mode = mode };
    }

    pub fn source(sc: *Script) engine.spec.Source {
        return .{ .ctx = sc, .propose = propose };
    }

    fn propose(ctx: ?*anyopaque, tokens: []const u32, out: []u32) usize {
        const sc: *Script = @ptrCast(@alignCast(ctx.?));
        sc.calls += 1;
        if (out.len == 0) return 0;
        const rng = sc.prng.random();
        // The job whose prompt starts the tokens (the longest, when one prompt starts another).
        var found: ?usize = null;
        for (sc.jobs, 0..) |j, i| {
            if (tokens.len < j.prompt.len or !std.mem.eql(u32, tokens[0..j.prompt.len], j.prompt)) continue;
            if (found == null or j.prompt.len > sc.jobs[found.?].prompt.len) found = i;
        }
        const ji = found orelse return 0;
        const said = tokens.len - sc.jobs[ji].prompt.len;
        const truth = sc.truth[ji].tokens.items;
        const k = switch (sc.mode) {
            .right => out.len,
            .wrong, .mixed => rng.intRangeAtMost(usize, 1, out.len),
        };
        const n_right = switch (sc.mode) {
            .right => k,
            .wrong => 0,
            .mixed => rng.intRangeAtMost(usize, 0, k),
        };
        for (out[0..k], 0..) |*o, i| {
            const known = said + i < truth.len;
            const t = if (known) truth[said + i] else rng.uintLessThan(u32, sc.n_vocab);
            o.* = if (i < n_right and known) t else (t + 1 + rng.uintLessThan(u32, sc.n_vocab - 1)) % sc.n_vocab;
        }
        return k;
    }
};

/// The events of two runs of the same requests agree: the same tokens, the same finish, logprobs and alternatives (bit for
/// bit when `tol` is 0, else within `tol`).
pub fn expectEvents(want: []const Trace, got: []const Trace, tol: f32) !void {
    try testing.expectEqual(want.len, got.len);
    for (want, got, 0..) |w, g, i| {
        errdefer std.debug.print("events of job {d}\n", .{i});
        try testing.expectEqual(w.events.items.len, g.events.items.len);
        for (w.events.items, g.events.items, 0..) |a, b, k| {
            errdefer std.debug.print("event {d}\n", .{k});
            try testing.expectEqual(a.token, b.token);
            try testing.expectEqual(a.finish, b.finish);
            try testing.expectEqual(a.n_top, b.n_top);
            try testing.expectEqual(a.logprob == null, b.logprob == null);
            if (a.logprob) |x| try testing.expectApproxEqAbs(x, b.logprob.?, tol);
            for (a.top[0..a.n_top], b.top[0..b.n_top]) |x, y| {
                try testing.expectEqual(x.token, y.token);
                try testing.expectApproxEqAbs(x.logprob, y.logprob, tol);
            }
        }
    }
}
