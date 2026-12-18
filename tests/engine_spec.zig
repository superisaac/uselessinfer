//! Speculative decoding end to end, on generated tiny models, on the CPU and on the GPU. A request that is drafted for must
//! give what it gives alone on a single-stream `Runner` (with the same seed, if it samples): the same tokens, the same ending and, on the CPU, the same
//! logits bit for bit (on the GPU to the tolerance of any other batching), whatever the draft was: confirmed in full, in
//! part, or not at all. The drafts come from a script that knows what each request is going to say (`harness.Script`), so that
//! all three happen on purpose, and from the real prompt lookup. What holds without speculation is checked with it: cache types
//! and layouts, windows, chunking, thread counts, preemption in tight caches, stop ids and limits that fall inside a confirmed
//! run, penalties and logprobs, the prefix cache, aborts.
const std = @import("std");
const lib = @import("uselessinfer");
const harness = @import("engine_harness.zig");
const e2e = @import("engine_e2e.zig");
const prefix_tests = @import("engine_prefix.zig");
const Target = @import("target.zig").Target;

const testing = std.testing;
const gpa = testing.allocator;
const engine = lib.engine;
const DType = lib.dtype.DType;

const Job = harness.Job;
const Cache = harness.Cache;
const Script = harness.Script;
const base_model = harness.base_model;
const freeTraces = harness.freeTraces;
const soloAll = harness.soloAll;
const runEngine = harness.runEngine;
const expectTraces = harness.expectTraces;

/// Requests with repeated stretches in their prompts, greedy and sampled (a draft is verified against what the request's own
/// sampler picks, so it works for all of them). The prompts start with different tokens.
const mixed_jobs = [_]Job{
    .{ .prompt = &.{ 3, 17, 5, 5, 39, 0, 12, 8, 21, 3, 17, 5, 5, 39 }, .params = .{ .max_tokens = 14 } },
    .{ .prompt = &.{ 30, 2, 11, 30, 2, 11, 30, 2 }, .params = .{ .max_tokens = 10 } },
    .{ .prompt = &.{ 1, 4, 9, 16, 25, 36, 2, 8, 13, 22, 31, 7 }, .params = .{ .max_tokens = 12 } },
    .{ .prompt = &.{9}, .params = .{ .max_tokens = 16 } },
    .{ .prompt = &.{ 6, 6, 6, 6, 6 }, .params = .{ .max_tokens = 12, .sampling = .{ .temp = 0.9, .top_k = 8, .seed = 7 } } },
};

/// What a set of runs drafted.
const Totals = struct {
    drafted: u64 = 0,
    accepted: u64 = 0,
    steps: u64 = 0,
    preemptions: u64 = 0,

    fn add(t: *Totals, st: engine.Stats) void {
        t.drafted += st.draft_tokens;
        t.accepted += st.draft_accepted;
        t.steps += st.draft_steps;
        t.preemptions += st.preemptions;
    }

    /// Drafts were given, and they were confirmed in full, in part and not at all (somewhere in the runs).
    fn expectMixed(t: Totals) !void {
        try testing.expect(t.drafted > 0 and t.accepted > 0 and t.accepted < t.drafted);
    }
};

/// Nothing is computed twice: the engine computed the tokens of the prompts and of the replies once each (the last token of a
/// reply is not computed, unless a draft had it), and the drafted tokens that were not confirmed. Only for runs with no
/// preemption and no prefix cache.
fn expectNoRecompute(jobs: []const Job, run: harness.Run) !void {
    var useful: u64 = 0;
    for (jobs, run.traces) |j, tr| useful += j.prompt.len + tr.tokens.items.len;
    const wasted = run.stats.draft_tokens - run.stats.draft_accepted;
    try testing.expect(run.stats.tokens >= useful - jobs.len + wasted);
    try testing.expect(run.stats.tokens <= useful + wasted);
}

fn scripted(t: Target) !void {
    const Layout = struct { kind: lib.kv.spec.Layout, block_size: u32 };
    const layouts = [_]Layout{
        .{ .kind = .contiguous, .block_size = 0 },
        .{ .kind = .paged, .block_size = 1 },
        .{ .kind = .paged, .block_size = 3 },
        .{ .kind = .paged, .block_size = 16 },
    };
    const types = [_][2]DType{ .{ .f16, .f16 }, .{ .q8_0, .q4_0 } };
    const drafts = [_]struct { len: u32, mode: Script.Mode }{
        .{ .len = 2, .mode = .mixed },
        .{ .len = 8, .mode = .mixed },
        .{ .len = 8, .mode = .right },
    };
    const max_len = 40;
    var totals: Totals = .{};
    for (t.threadCounts()) |threads| {
        const l = try t.load(gpa, base_model, threads);
        defer l.deinit();
        const dec = l.model.decoder();
        for (types) |ty| for ([_]u32{ 0, 7 }) |window| {
            const cache: Cache = .{ .dtype_k = ty[0], .dtype_v = ty[1], .window = window };
            const want = try soloAll(l.be, dec, &mixed_jobs, max_len, cache);
            defer freeTraces(want);
            for (layouts) |layout| for ([_]u32{ 3, 64 }) |chunk| for (drafts, 0..) |d, di| {
                errdefer std.debug.print("threads {d}, cache {s}/{s}, window {d}, {s} blocks of {d}, chunk {d}, draft {d} {s}\n", .{
                    threads, @tagName(ty[0]), @tagName(ty[1]), window, @tagName(layout.kind), layout.block_size, chunk, d.len, @tagName(d.mode),
                });
                var script = Script.init(&mixed_jobs, want, dec.w.n_vocab, di * 7 + chunk, d.mode);
                const run = try runEngine(l.be, dec, &mixed_jobs, .{
                    .max_num_seqs = 3, // one of the five requests has to wait
                    .max_num_batched_tokens = chunk,
                    .max_model_len = max_len,
                    .kv = .{
                        .layout = layout.kind,
                        .block_size = layout.block_size,
                        .dtype_k = cache.dtype_k,
                        .dtype_v = cache.dtype_v,
                        .window = window,
                        .budget = .{ .bytes = 1 << 30 },
                    },
                    .spec = .{ .max_draft = d.len, .source = script.source() },
                }, &.{});
                defer run.deinit();
                // A draft takes only blocks that nobody needs, so a cache sized for the requests never preempts.
                try testing.expectEqual(@as(u64, 0), run.stats.preemptions);
                try expectTraces(want, run.traces, dec.w.n_vocab, t.batchTol());
                try expectNoRecompute(&mixed_jobs, run);
                totals.add(run.stats);
            };
        };
    }
    try totals.expectMixed();
}

test "drafts that are confirmed, spoiled or wrong change nothing, over cache types, layouts, windows, chunks and threads" {
    try scripted(.cpu);
}

test "drafts that are confirmed, spoiled or wrong change nothing, over cache types, layouts, windows and chunks (GPU)" {
    try scripted(.metal);
}

fn allWrong(t: Target) !void {
    const l = try t.load(gpa, base_model, 1);
    defer l.deinit();
    const dec = l.model.decoder();
    const want = try soloAll(l.be, dec, &mixed_jobs, 40, .{});
    defer freeTraces(want);
    var script = Script.init(&mixed_jobs, want, dec.w.n_vocab, 5, .wrong);
    const run = try runEngine(l.be, dec, &mixed_jobs, .{
        .max_num_seqs = 3,
        .max_model_len = 40,
        .kv = .{ .block_size = 4, .budget = .{ .bytes = 1 << 30 } },
        .spec = .{ .max_draft = 6, .source = script.source() },
    }, &.{});
    defer run.deinit();
    try expectTraces(want, run.traces, dec.w.n_vocab, t.batchTol());
    // Every draft was wrong, so nothing was gained: a step still gave its one token, and the controller backed off.
    try testing.expectEqual(@as(u64, 0), run.stats.draft_accepted);
    try testing.expect(run.stats.draft_tokens > 0);
    var total: usize = 0;
    for (run.traces) |tr| total += tr.tokens.items.len;
    try testing.expect(run.stats.steps >= total / 5); // no step gave more than one token to a request
    try testing.expect(script.calls < run.stats.steps * 3); // and backing off means fewer drafts than steps
}

test "drafts that are all wrong cost steps of nothing but still give the right tokens" {
    try allWrong(.cpu);
}

test "drafts that are all wrong cost steps of nothing but still give the right tokens (GPU)" {
    try allWrong(.metal);
}

/// Requests whose ends fall inside a confirmed run: a stop id, `max_tokens` and the model length.
fn finishInside(t: Target) !void {
    const l = try t.load(gpa, base_model, 1);
    defer l.deinit();
    const dec = l.model.decoder();
    const max_len = 24;
    // A prompt whose greedy reply has a token at index 3 or later that has not come before, as a stop id: the request
    // then ends in the middle of what a draft can confirm. (The fixture's model often repeats one token for ever.)
    var stop_prompt: [9]u32 = undefined;
    var stop: u32 = 0;
    var prng = std.Random.DefaultPrng.init(11);
    search: for (0..400) |_| {
        for (&stop_prompt) |*x| x.* = prng.random().uintLessThan(u32, dec.w.n_vocab);
        var free_run = try harness.solo(l.be, dec, .{ .prompt = &stop_prompt, .params = .{ .max_tokens = 10 } }, max_len, .{});
        defer free_run.deinit();
        for (free_run.tokens.items, 0..) |tok, i| {
            if (i >= 3 and std.mem.indexOfScalar(u32, free_run.tokens.items[0..i], tok) == null) {
                stop = tok;
                break :search;
            }
        }
    } else return error.NoPromptWithAStopToken;
    const jobs = [_]Job{
        .{ .prompt = &stop_prompt, .params = .{ .max_tokens = 12, .stop_ids = &.{stop} } }, // a stop token in the middle of a run
        .{ .prompt = &.{ 30, 2, 11 }, .params = .{ .max_tokens = 5 } }, // the length limit
        .{ .prompt = &.{ 1, 4, 9, 16, 25, 36, 2, 8, 13, 22, 31, 7, 5, 5, 1, 2, 3, 4, 5, 6 }, .params = .{ .max_tokens = 100 } }, // the model length
        .{ .prompt = &.{ 6, 7, 8, 9 }, .params = .{ .max_tokens = 1 } }, // one token: nothing to draft
        .{ .prompt = &.{ 2, 4, 6, 8 }, .params = .{ .max_tokens = 2 } }, // room for one drafted token
    };
    const want = try soloAll(l.be, dec, &jobs, max_len, .{});
    defer freeTraces(want);
    try testing.expectEqual(engine.FinishReason.stop, want[0].finish.?);
    try testing.expect(want[0].tokens.items.len >= 4);
    try testing.expectEqual(stop, want[0].tokens.items[want[0].tokens.items.len - 1]);
    try testing.expectEqual(engine.FinishReason.length, want[1].finish.?);
    try testing.expectEqual(@as(usize, 5), want[1].tokens.items.len);
    try testing.expectEqual(engine.FinishReason.context, want[2].finish.?);
    try testing.expectEqual(@as(usize, 4), want[2].tokens.items.len);
    try testing.expectEqual(@as(usize, 1), want[3].tokens.items.len);
    try testing.expectEqual(@as(usize, 2), want[4].tokens.items.len);
    var totals: Totals = .{};
    for ([_]Script.Mode{ .right, .mixed }) |mode| for ([_]u32{ 1, 4, 8 }) |max_draft| for ([_]u32{ 4, 64 }) |chunk| {
        errdefer std.debug.print("{s} drafts of up to {d}, chunk {d}\n", .{ @tagName(mode), max_draft, chunk });
        var script = Script.init(&jobs, want, dec.w.n_vocab, max_draft * 3 + chunk, mode);
        const run = try runEngine(l.be, dec, &jobs, .{
            .max_num_seqs = 5,
            .max_num_batched_tokens = chunk,
            .max_model_len = max_len,
            .kv = .{ .block_size = 3, .budget = .{ .bytes = 1 << 30 } },
            .spec = .{ .max_draft = max_draft, .source = script.source() },
        }, &.{});
        defer run.deinit();
        try expectTraces(want, run.traces, dec.w.n_vocab, t.batchTol());
        try expectNoRecompute(&jobs, run);
        totals.add(run.stats);
    };
    try testing.expect(totals.accepted > 0);
    // The request with the stop id alone, so that its first step has room for a draft that covers the stop token: the stop
    // is sampled from a row in the middle of the draft, and the rows after it are dropped.
    for ([_]u32{ 4, 8 }) |max_draft| {
        var script = Script.init(jobs[0..1], want[0..1], dec.w.n_vocab, 3, .right);
        const run = try runEngine(l.be, dec, jobs[0..1], .{
            .max_num_seqs = 1,
            .max_model_len = max_len,
            .kv = .{ .block_size = 3, .budget = .{ .bytes = 1 << 30 } },
            .spec = .{ .max_draft = max_draft, .source = script.source() },
        }, &.{});
        defer run.deinit();
        try expectTraces(want[0..1], run.traces, dec.w.n_vocab, t.batchTol());
        try testing.expectEqual(engine.FinishReason.stop, run.traces[0].finish.?);
        try testing.expect(run.stats.draft_accepted >= @min(max_draft, want[0].tokens.items.len - 1));
    }
}

test "a stop id, max_tokens and the model length inside a confirmed run end the request there" {
    try finishInside(.cpu);
}

test "a stop id, max_tokens and the model length inside a confirmed run end the request there (GPU)" {
    try finishInside(.metal);
}

/// Greedy requests with penalties (which look at the tokens before each one, drafted ones that were confirmed included) and
/// logprobs: the same events, to the last bit on the CPU, with and without speculation.
fn penaltiesAndLogprobs(t: Target) !void {
    const l = try t.load(gpa, base_model, 1);
    defer l.deinit();
    const dec = l.model.decoder();
    const jobs = [_]Job{
        .{ .prompt = &.{ 3, 17, 5, 5, 39, 0, 12, 8, 21, 3, 17 }, .params = .{ .max_tokens = 14, .logprobs = 3, .sampling = .{ .repetition_penalty = 1.3, .presence_penalty = 0.4, .frequency_penalty = 0.25 } } },
        .{ .prompt = &.{ 30, 2, 11, 30, 2, 11 }, .params = .{ .max_tokens = 12, .logprobs = 0, .sampling = .{ .repetition_penalty = 1.1 } } },
        .{ .prompt = &.{ 1, 4, 9, 16, 25, 36, 2 }, .params = .{ .max_tokens = 10, .logprobs = 5 } },
        .{ .prompt = &.{ 9, 9, 9 }, .params = .{ .max_tokens = 12, .sampling = .{ .presence_penalty = 0.8, .frequency_penalty = 0.5 } } },
    };
    const max_len = 32;
    const want = try soloAll(l.be, dec, &jobs, max_len, .{});
    defer freeTraces(want);
    const base: engine.Options = .{ .max_num_seqs = 4, .max_model_len = max_len, .kv = .{ .block_size = 4, .budget = .{ .bytes = 1 << 30 } } };
    const plain = try runEngine(l.be, dec, &jobs, base, &.{});
    defer plain.deinit();
    try expectTraces(want, plain.traces, dec.w.n_vocab, t.batchTol());
    var totals: Totals = .{};
    for ([_]Script.Mode{ .right, .mixed }) |mode| {
        var script = Script.init(&jobs, want, dec.w.n_vocab, 99, mode);
        var o = base;
        o.spec = .{ .max_draft = 6, .source = script.source() };
        const run = try runEngine(l.be, dec, &jobs, o, &.{});
        defer run.deinit();
        try expectTraces(want, run.traces, dec.w.n_vocab, t.batchTol());
        try harness.expectEvents(plain.traces, run.traces, if (t == .cpu) 0 else 1e-3);
        totals.add(run.stats);
    }
    try totals.expectMixed();
}

test "penalties and logprobs see the same history and the same logits with drafts" {
    try penaltiesAndLogprobs(.cpu);
}

test "penalties and logprobs see the same history and the same logits with drafts (GPU)" {
    try penaltiesAndLogprobs(.metal);
}

const long_jobs = [_]Job{
    .{ .prompt = &.{ 3, 17, 5, 5, 39, 0, 12 }, .params = .{ .max_tokens = 24 } },
    .{ .prompt = &.{ 30, 2, 11, 1, 1, 7 }, .params = .{ .max_tokens = 28 } },
    .{ .prompt = &.{ 1, 4, 9, 16, 25, 36, 2, 8, 13 }, .params = .{ .max_tokens = 26 } },
    .{ .prompt = &.{ 6, 6, 6 }, .params = .{ .max_tokens = 20 } },
};

/// Caches too small for the requests: drafts take only free blocks (never a preemption), and requests that are preempted
/// anyway recompute and are drafted for again.
fn tightCaches(t: Target) !void {
    const l = try t.load(gpa, base_model, 2);
    defer l.deinit();
    const dec = l.model.decoder();
    const max_len = 40;
    const Pool = struct { window: u32, block_size: u32, n_blocks: u32 };
    const pools = [_]Pool{
        .{ .window = 0, .block_size = 4, .n_blocks = 10 },
        .{ .window = 0, .block_size = 3, .n_blocks = 16 },
        .{ .window = 7, .block_size = 4, .n_blocks = 6 },
        .{ .window = 7, .block_size = 2, .n_blocks = 10 },
    };
    var totals: Totals = .{};
    for (pools) |pool| for ([_]Script.Mode{ .right, .mixed }) |mode| for ([_]bool{ false, true }) |prefix_cache| {
        errdefer std.debug.print("window {d}, blocks {d} x {d}, {s}, prefix cache {}\n", .{ pool.window, pool.n_blocks, pool.block_size, @tagName(mode), prefix_cache });
        const cache: Cache = .{ .window = pool.window };
        const want = try soloAll(l.be, dec, &long_jobs, max_len, cache);
        defer freeTraces(want);
        var script = Script.init(&long_jobs, want, dec.w.n_vocab, pool.n_blocks, mode);
        const run = try runEngine(l.be, dec, &long_jobs, .{
            .max_num_seqs = 3,
            .max_num_batched_tokens = 8,
            .max_model_len = max_len,
            .kv = .{ .block_size = pool.block_size, .window = pool.window, .prefix_cache = prefix_cache, .budget = .{ .n_blocks = pool.n_blocks } },
            .spec = .{ .max_draft = 4, .source = script.source() },
        }, &.{});
        defer run.deinit();
        try expectTraces(want, run.traces, dec.w.n_vocab, t.batchTol());
        totals.add(run.stats);
    };
    try testing.expect(totals.preemptions > 0 and totals.drafted > 0 and totals.accepted > 0);
}

test "drafts in caches that preempt: only free blocks are used, and recomputed requests are the same" {
    try tightCaches(.cpu);
}

test "drafts in caches that preempt: only free blocks are used, and recomputed requests are the same (GPU)" {
    try tightCaches(.metal);
}

fn randomWorkloads(t: Target) !void {
    const l = try t.load(gpa, base_model, 2);
    defer l.deinit();
    const dec = l.model.decoder();
    var prng = std.Random.DefaultPrng.init(0xd4af7);
    const rng = prng.random();
    const max_len = 32;
    const cache_types = [_]DType{ .f16, .q8_0, .f32 };
    var totals: Totals = .{};
    for (0..12) |round| {
        const jobs = try e2e.randomJobs(rng, rng.intRangeAtMost(usize, 3, 8), 12, 14, dec.w.n_vocab);
        defer e2e.freeJobs(jobs);
        const cache: Cache = .{
            .dtype_k = cache_types[rng.uintLessThan(usize, cache_types.len)],
            .dtype_v = cache_types[rng.uintLessThan(usize, cache_types.len)],
            .window = if (rng.boolean()) 0 else rng.intRangeAtMost(u32, 3, 9),
        };
        const want = try soloAll(l.be, dec, jobs, max_len, cache);
        defer freeTraces(want);
        var script = Script.init(jobs, want, dec.w.n_vocab, rng.int(u64), .mixed);
        var o: engine.Options = .{
            .max_num_seqs = rng.intRangeAtMost(u32, 1, 4),
            .max_num_batched_tokens = rng.intRangeAtMost(u32, 2, 14),
            .max_model_len = max_len,
            .kv = .{
                .block_size = rng.intRangeAtMost(u32, 1, 6),
                .dtype_k = cache.dtype_k,
                .dtype_v = cache.dtype_v,
                .window = cache.window,
                .prefix_cache = rng.boolean(),
            },
            .spec = .{ .max_draft = rng.intRangeAtMost(u32, 1, 6), .source = script.source() },
        };
        const min = try e2e.minBlocks(dec, o);
        o.kv.budget = .{ .n_blocks = min + rng.uintLessThan(u32, 2 * min) };
        errdefer std.debug.print("round {d}: {d} seqs, chunk {d}, {d} blocks of {d}, cache {s}/{s}, window {d}, prefix cache {}, draft {d}\n", .{
            round,                   o.max_num_seqs,          o.max_num_batched_tokens, o.kv.budget.n_blocks, o.kv.block_size,
            @tagName(cache.dtype_k), @tagName(cache.dtype_v), cache.window,             o.kv.prefix_cache,    o.spec.max_draft,
        });
        const run = try runEngine(l.be, dec, jobs, o, &.{});
        defer run.deinit();
        try expectTraces(want, run.traces, dec.w.n_vocab, t.batchTol());
        totals.add(run.stats);
    }
    try totals.expectMixed();
}

test "random workloads on random caches with drafts give what each request gives alone" {
    try randomWorkloads(.cpu);
}

test "random workloads on random caches with drafts give what each request gives alone (GPU)" {
    try randomWorkloads(.metal);
}

/// The real lookup, with nothing scripted: prompts with repeated stretches, against the single-stream runner.
fn lookupOnly(t: Target) !void {
    const l = try t.load(gpa, base_model, 1);
    defer l.deinit();
    const dec = l.model.decoder();
    const max_len = 48;
    const want = try soloAll(l.be, dec, &mixed_jobs, max_len, .{});
    defer freeTraces(want);
    var totals: Totals = .{};
    for ([_]struct { n: u32, min: u32, max: u32 }{ .{ .n = 4, .min = 2, .max = 3 }, .{ .n = 8, .min = 1, .max = 4 }, .{ .n = 16, .min = 1, .max = 1 } }) |c| {
        const run = try runEngine(l.be, dec, &mixed_jobs, .{
            .max_num_seqs = 3,
            .max_model_len = max_len,
            .kv = .{ .block_size = 4, .budget = .{ .bytes = 1 << 30 } },
            .spec = .{ .max_draft = c.n, .ngram_min = c.min, .ngram_max = c.max },
        }, &.{});
        defer run.deinit();
        try expectTraces(want, run.traces, dec.w.n_vocab, t.batchTol());
        totals.add(run.stats);
    }
    try testing.expect(totals.drafted > 0); // the repetitions of the prompts gave the lookup something to guess
}

test "the prompt lookup alone changes nothing" {
    try lookupOnly(.cpu);
}

test "the prompt lookup alone changes nothing (GPU)" {
    try lookupOnly(.metal);
}

/// The prefix cache sees only what is final: blocks that drafted tokens filled are cached when they are confirmed and never
/// before, so that a second request which finds them in the cache says what it says alone. A conversation: the second
/// turn's prompt holds the first turn's reply.
fn withPrefixCache(t: Target) !void {
    const l = try t.load(gpa, base_model, 1);
    defer l.deinit();
    const dec = l.model.decoder();
    const max_len = 48;
    const first = [_]Job{.{ .prompt = &prefix_tests.prompt_a, .params = .{ .max_tokens = 10 } }};
    const reply = try soloAll(l.be, dec, &first, max_len, .{});
    defer freeTraces(reply);
    var second_prompt: [prefix_tests.prompt_a.len + 10 + 3]u32 = undefined;
    @memcpy(second_prompt[0..prefix_tests.prompt_a.len], &prefix_tests.prompt_a);
    @memcpy(second_prompt[prefix_tests.prompt_a.len..][0..10], reply[0].tokens.items);
    @memcpy(second_prompt[prefix_tests.prompt_a.len + 10 ..], &[_]u32{ 7, 8, 9 });
    const jobs = [_]Job{
        first[0],
        .{ .prompt = &second_prompt, .params = .{ .max_tokens = 6 } },
        .{ .prompt = &prefix_tests.prompt_b, .params = .{ .max_tokens = 8 } },
        .{ .prompt = &prefix_tests.prompt_c, .params = .{ .max_tokens = 8 } },
    };
    const want = try soloAll(l.be, dec, &jobs, max_len, .{});
    defer freeTraces(want);
    var totals: Totals = .{};
    var hits: u64 = 0;
    for ([_]u32{ 1, 3, 4 }) |bs| for ([_]Script.Mode{ .right, .mixed }) |mode| {
        errdefer std.debug.print("blocks of {d}, {s}\n", .{ bs, @tagName(mode) });
        var script = Script.init(&jobs, want, dec.w.n_vocab, bs, mode);
        const base: engine.Options = .{
            .max_num_seqs = 1, // one at a time: each request finds what the earlier ones left
            .max_num_batched_tokens = 16,
            .max_model_len = max_len,
            .kv = .{ .block_size = bs, .prefix_cache = true, .budget = .{ .n_blocks = 400 } },
        };
        var o = base;
        o.spec = .{ .max_draft = 6, .source = script.source() };
        const run = try runEngine(l.be, dec, &jobs, o, &.{});
        defer run.deinit();
        try expectTraces(want, run.traces, dec.w.n_vocab, t.batchTol());
        // The cache saves at least what it saves without drafts: a confirmed draft token has been computed, so a block that
        // ends on it may be cached one step earlier or one position further than without.
        const plain = try runEngine(l.be, dec, &jobs, base, &.{});
        defer plain.deinit();
        try testing.expect(run.stats.prefix_hit_tokens >= plain.stats.prefix_hit_tokens);
        hits += run.stats.prefix_hit_tokens;
        totals.add(run.stats);
    };
    try testing.expect(hits > 0 and totals.accepted > 0);
}

test "the prefix cache holds only confirmed tokens, and a second turn finds the reply of the first" {
    try withPrefixCache(.cpu);
}

test "the prefix cache holds only confirmed tokens, and a second turn finds the reply of the first (GPU)" {
    try withPrefixCache(.metal);
}

const abort_jobs = [_]Job{
    .{ .prompt = &.{ 3, 17, 5, 5, 39, 0, 12 }, .params = .{ .max_tokens = 24 } },
    .{ .prompt = &.{ 30, 2, 11, 1, 1, 7 }, .params = .{ .max_tokens = 28 } },
    .{ .prompt = &.{ 1, 4, 9, 16, 25, 36 }, .params = .{ .max_tokens = 26 } },
    .{ .prompt = &.{ 6, 6, 6 }, .params = .{ .max_tokens = 30 } },
    .{ .prompt = &.{ 2, 4, 6, 8 }, .params = .{ .max_tokens = 20 } },
};

/// Requests aborted while they run with drafts, and while they wait: the rest is untouched and every block comes back
/// (`runEngine` checks).
fn aborts(t: Target) !void {
    const l = try t.load(gpa, base_model, 1);
    defer l.deinit();
    const dec = l.model.decoder();
    const max_len = 40;
    const want = try soloAll(l.be, dec, &abort_jobs, max_len, .{});
    defer freeTraces(want);
    for ([_]Script.Mode{ .right, .mixed }) |mode| {
        var script = Script.init(&abort_jobs, want, dec.w.n_vocab, 4, mode);
        const run = try runEngine(l.be, dec, &abort_jobs, .{
            .max_num_seqs = 2,
            .max_num_batched_tokens = 24,
            .max_model_len = max_len,
            .kv = .{ .block_size = 4, .budget = .{ .n_blocks = 40 } },
            .spec = .{ .max_draft = 8, .source = script.source() },
        }, &.{ .{ .job = 1, .step = 1 }, .{ .job = 3, .step = 1 } }); // job 1 runs, job 3 waits for a slot
        defer run.deinit();
        const n_vocab = dec.w.n_vocab;
        for ([_]usize{ 0, 2, 4 }) |i| try harness.expectTrace(want[i], run.traces[i], n_vocab, .complete, t.batchTol());
        try testing.expect(run.traces[1].tokens.items.len > 0);
        try harness.expectTrace(want[1], run.traces[1], n_vocab, .prefix, t.batchTol());
        try testing.expectEqual(@as(?engine.FinishReason, null), run.traces[1].finish);
        try testing.expectEqual(@as(usize, 0), run.traces[3].tokens.items.len);
    }
}

test "aborting requests that carry drafts, or wait behind them, leaves the others alone" {
    try aborts(.cpu);
}

test "aborting requests that carry drafts, or wait behind them, leaves the others alone (GPU)" {
    try aborts(.metal);
}

test "sampled requests are drafted for too and say what they say without drafts, and impossible settings are refused" {
    const l = try Target.cpu.load(gpa, base_model, 1);
    defer l.deinit();
    const dec = l.model.decoder();
    var sampled: [mixed_jobs.len]Job = undefined;
    for (&sampled, mixed_jobs, 0..) |*s, j, i| s.* = .{ .prompt = j.prompt, .params = .{
        .max_tokens = j.params.max_tokens,
        .logprobs = 2,
        .sampling = if (i % 2 == 0) .{ .temp = 0.8, .top_k = 10, .seed = i } else harness.everyStage(i),
    } };
    const want = try soloAll(l.be, dec, &sampled, 40, .{});
    defer freeTraces(want);
    var totals: Totals = .{};
    for ([_]Script.Mode{ .right, .mixed }) |mode| {
        var script = Script.init(&sampled, want, dec.w.n_vocab, 1, mode);
        const run = try runEngine(l.be, dec, &sampled, .{
            .max_num_seqs = 3,
            .max_model_len = 40,
            .kv = .{ .block_size = 4, .budget = .{ .bytes = 1 << 30 } },
            .spec = .{ .max_draft = 8, .source = script.source() },
        }, &.{});
        defer run.deinit();
        // The same seeds give the same tokens, drawn from the same logits, whether or not the steps carried drafts.
        try expectTraces(want, run.traces, dec.w.n_vocab, 0);
        try testing.expect(script.calls > 0);
        totals.add(run.stats);
    }
    try totals.expectMixed();

    const Engine = engine.Engine;
    const kv: lib.kv.KVConfig = .{ .block_size = 4, .budget = .{ .n_blocks = 20 } };
    try testing.expectError(error.InvalidArgument, Engine.create(gpa, l.be, dec, .{ .max_model_len = 16, .kv = kv, .spec = .{ .max_draft = 65 } }));
    try testing.expectError(error.InvalidArgument, Engine.create(gpa, l.be, dec, .{ .max_model_len = 16, .kv = kv, .spec = .{ .max_draft = 4, .ngram_max = 1 } })); // below the default minimum of 2
    try testing.expectError(error.InvalidArgument, Engine.create(gpa, l.be, dec, .{ .max_model_len = 16, .kv = kv, .spec = .{ .max_draft = 4, .ngram_min = 3, .ngram_max = 2 } }));
    const e = try Engine.create(gpa, l.be, dec, .{ .max_model_len = 16, .kv = kv, .spec = .{ .max_draft = 4 } });
    // The n-gram lengths were left to the model: this one is dense.
    try testing.expectEqual(@as(u32, 2), e.opts.spec.ngram_min);
    try testing.expectEqual(@as(u32, 3), e.opts.spec.ngram_max);
    e.destroy();
    // A model with experts asks for more evidence.
    const moe = try Target.cpu.load(gpa, .{ .arch = "olmoe", .dtype = .q8_0, .head_dim = 32, .n_expert = 8, .n_expert_used = 2, .n_ff_exp = 32 }, 1);
    defer moe.deinit();
    const em = try Engine.create(gpa, moe.be, moe.model.decoder(), .{ .max_model_len = 16, .kv = kv, .spec = .{ .max_draft = 4 } });
    defer em.destroy();
    try testing.expectEqual(@as(u32, 4), em.opts.spec.ngram_min);
    try testing.expectEqual(@as(u32, 6), em.opts.spec.ngram_max);
}
