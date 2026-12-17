//! End-to-end checks of the engine on generated tiny models (CPU backend).
//!
//! The engine's contract is that batching is invisible: a request produces exactly what it produces alone on a
//! single-stream `Runner`, bit for bit (tokens and the logits they were sampled from), whatever else runs beside it,
//! however its tokens are chunked, wherever the cache puts them, and even when it is preempted and recomputed. Every
//! test below compares an engine run with the solo runs of the same requests (`engine_harness.zig`).
const std = @import("std");
const builtin = @import("builtin");
const lib = @import("uselessinfer");
const ref = @import("ref_ops.zig");
const ref_model = @import("ref_model.zig");
const harness = @import("engine_harness.zig");
const golden = @import("model_e2e.zig").smollm2;

const testing = std.testing;
const gpa = testing.allocator;
const fixture = lib.model.fixture;
const engine = lib.engine;
const DType = lib.dtype.DType;
const Decoder = lib.model.Decoder;

const Job = harness.Job;
const Cache = harness.Cache;
const Trace = harness.Trace;
const base_model = harness.base_model;
const everyStage = harness.everyStage;
const freeTraces = harness.freeTraces;
const solo = harness.solo;
const soloAll = harness.soloAll;
const runEngine = harness.runEngine;
const expectTrace = harness.expectTrace;
const expectTraces = harness.expectTraces;

const matrix_jobs = [_]Job{
    .{ .prompt = &.{ 3, 17, 5, 5, 39, 0, 12, 8, 21 }, .params = .{ .max_tokens = 8 } },
    .{ .prompt = &.{ 30, 2, 11 }, .params = .{ .max_tokens = 10, .sampling = .{ .temp = 0.9, .top_k = 8, .seed = 7 } } },
    .{ .prompt = &.{ 1, 4, 9, 16, 25, 36, 2, 8, 13, 22, 31, 7 }, .params = .{ .max_tokens = 6 } },
    .{ .prompt = &.{6}, .params = .{ .max_tokens = 12, .sampling = .{ .temp = 1, .min_p = 0.05, .seed = 11, .repetition_penalty = 1.1 } } },
};

test "requests that run together give what each gives alone, over layouts, cache types, windows, chunks and threads" {
    const Layout = struct { kind: lib.kv.spec.Layout, block_size: u32 };
    const layouts = [_]Layout{
        .{ .kind = .contiguous, .block_size = 0 },
        .{ .kind = .paged, .block_size = 1 },
        .{ .kind = .paged, .block_size = 3 },
        .{ .kind = .paged, .block_size = 4 },
        .{ .kind = .paged, .block_size = 16 },
    };
    const types = [_][2]DType{ .{ .f16, .f16 }, .{ .f32, .f32 }, .{ .q8_0, .q8_0 }, .{ .q4_0, .q4_0 }, .{ .q8_0, .f16 } };
    const max_len = 40;
    for ([_]u32{ 1, 3 }) |threads| {
        const l = try fixture.Loaded.init(gpa, base_model, .{ .threads = threads });
        defer l.deinit();
        const dec = l.model.decoder();
        for (types) |ty| for ([_]u32{ 0, 7 }) |window| {
            const cache: Cache = .{ .dtype_k = ty[0], .dtype_v = ty[1], .window = window };
            const want = try soloAll(l.be, dec, &matrix_jobs, max_len, cache);
            defer freeTraces(want);
            for (layouts) |layout| for ([_]u32{ 3, 64 }) |chunk| {
                errdefer std.debug.print("threads {d}, cache {s}/{s}, window {d}, {s} blocks of {d}, chunk {d}\n", .{
                    threads, @tagName(ty[0]), @tagName(ty[1]), window, @tagName(layout.kind), layout.block_size, chunk,
                });
                const run = try runEngine(l.be, dec, &matrix_jobs, .{
                    .max_num_seqs = 3, // one of the four requests has to wait
                    .max_num_batched_tokens = chunk,
                    .max_model_len = max_len,
                    .kv = .{
                        .layout = layout.kind,
                        .block_size = layout.block_size,
                        .dtype_k = cache.dtype_k,
                        .dtype_v = cache.dtype_v,
                        .window = window,
                        .budget = .{ .bytes = 1 << 30 }, // more than they can use, so the plan sizes the cache
                    },
                }, &.{});
                defer run.deinit();
                try testing.expectEqual(@as(u64, 0), run.stats.preemptions);
                try testing.expectEqual(@as(u32, 3), run.stats.peak_running);
                try expectTraces(want, run.traces, dec.w.n_vocab);
            };
        };
    }
}

/// Four long requests, greedy or sampled.
fn longJobs(sampled: bool) [4]Job {
    return .{
        .{ .prompt = &.{ 3, 17, 5, 5, 39, 0, 12, 8, 21, 30 }, .params = .{ .max_tokens = 24, .sampling = if (sampled) everyStage(1) else .{} } },
        .{ .prompt = &.{ 30, 2, 11, 1, 1, 7 }, .params = .{ .max_tokens = 28, .sampling = if (sampled) everyStage(2) else .{} } },
        .{ .prompt = &.{ 1, 4, 9, 16, 25, 36, 2, 8, 13 }, .params = .{ .max_tokens = 26, .sampling = if (sampled) everyStage(3) else .{} } },
        .{ .prompt = &.{ 6, 6, 6 }, .params = .{ .max_tokens = 20, .sampling = if (sampled) everyStage(4) else .{} } },
    };
}

/// Tokens that have to be computed once for requests that all finished: the prompt and every generated token but the last
/// (which nothing follows).
fn uniqueTokens(jobs: []const Job, traces: []const Trace) u64 {
    var n: u64 = 0;
    for (jobs, traces) |job, t| n += job.prompt.len + t.tokens.items.len - 1;
    return n;
}

test "a cache too small for the requests preempts and recomputes without changing a bit" {
    const l = try fixture.Loaded.init(gpa, base_model, .{ .threads = 2 });
    defer l.deinit();
    const dec = l.model.decoder();
    const max_len = 40;
    const Pool = struct { window: u32, block_size: u32, n_blocks: u32 };
    // Never fewer blocks than one sequence can need: 10 of 4 tokens, or with a window of 7 and chunks of 6 tokens, 5.
    const pools = [_]Pool{
        .{ .window = 0, .block_size = 4, .n_blocks = 10 },
        .{ .window = 0, .block_size = 3, .n_blocks = 16 },
        .{ .window = 7, .block_size = 4, .n_blocks = 6 },
        .{ .window = 7, .block_size = 2, .n_blocks = 10 },
    };
    for ([_]bool{ false, true }) |sampled| {
        const jobs = longJobs(sampled);
        for (pools) |pool| {
            errdefer std.debug.print("sampled {}, window {d}, blocks {d} x {d}\n", .{ sampled, pool.window, pool.n_blocks, pool.block_size });
            const cache: Cache = .{ .window = pool.window };
            const want = try soloAll(l.be, dec, &jobs, max_len, cache);
            defer freeTraces(want);
            const run = try runEngine(l.be, dec, &jobs, .{
                .max_num_seqs = 3,
                .max_num_batched_tokens = 6,
                .max_model_len = max_len,
                .kv = .{ .block_size = pool.block_size, .window = pool.window, .budget = .{ .n_blocks = pool.n_blocks } },
            }, &.{});
            defer run.deinit();
            try testing.expect(run.stats.preemptions > 0);
            try testing.expect(run.stats.tokens > uniqueTokens(&jobs, run.traces)); // recomputed tokens are computed again
            try expectTraces(want, run.traces, dec.w.n_vocab);
        }
    }
}

test "a sliding window bounds the blocks a long sequence holds" {
    const l = try fixture.Loaded.init(gpa, base_model, .{});
    defer l.deinit();
    const dec = l.model.decoder();
    const max_len = 64;
    const jobs = [_]Job{.{ .prompt = &.{ 3, 17, 5, 5, 39 }, .params = .{ .max_tokens = 50 } }};
    const cache: Cache = .{ .window = 7 };
    const want = try soloAll(l.be, dec, &jobs, max_len, cache);
    defer freeTraces(want);
    try testing.expectEqual(@as(usize, 50), want[0].tokens.items.len);
    const run = try runEngine(l.be, dec, &jobs, .{
        .max_num_seqs = 1,
        .max_num_batched_tokens = 8,
        .max_model_len = max_len,
        .kv = .{ .block_size = 4, .window = 7, .budget = .{ .bytes = 1 << 30 } },
    }, &.{});
    defer run.deinit();
    // The sequence is 55 tokens, 14 blocks of 4. Its window of 7 and a chunk of 8 tokens keep 5 of them alive at most, and
    // the plan sized the pool for that: no more.
    try testing.expectEqual(@as(usize, 1), run.n_groups);
    try testing.expectEqual(@as(u32, 5), run.n_blocks[0]);
    try testing.expect(run.peak_used[0] <= 5);
    try testing.expectEqual(@as(u64, 0), run.stats.preemptions);
    try expectTraces(want, run.traces, dec.w.n_vocab);
}

/// The fixture is a llama model, which has no sliding layers. This one declares that every other layer slides, as gemma2
/// does: layers 0 and 2 look at the last 5 positions, layers 1 and 3 at everything. Two cache groups.
const hybrid = struct {
    const window = 5;
    const layer_windows = [_]u32{ window, 0, window, 0 };
    /// f32 weights: the engine then differs from the oracle only by the order of float sums (below 1e-4 of the largest
    /// logit). With quantized weights a quantized activation sitting on a rounding boundary flips by a step in one of them
    /// and not in the other, and four layers amplify that to 1e-2: no way to tell a wrong window from that.
    const options: fixture.Options = .{ .n_layer = 4, .head_dim = 32, .dtype = .f32, .sliding_window = window, .seed = 5 };

    fn decoder(l: *fixture.Loaded, arch: *lib.model.Arch) Decoder {
        arch.* = l.model.arch.*;
        arch.swa_pattern = 2;
        var dec = l.model.decoder();
        dec.arch = arch;
        return dec;
    }
};

test "a hybrid model, with sliding and full layers in two cache groups, matches the f64 oracle" {
    const l = try fixture.Loaded.init(gpa, hybrid.options, .{});
    defer l.deinit();
    var arch: lib.model.Arch = undefined;
    const dec = hybrid.decoder(l, &arch);
    for (hybrid.layer_windows, 0..) |w, i| try testing.expectEqual(w, dec.layerWindow(i));

    const jobs = [_]Job{
        .{ .prompt = &.{ 3, 17, 5, 5, 39, 0, 12, 8 }, .params = .{ .max_tokens = 10 } },
        .{ .prompt = &.{ 30, 2, 11, 1, 6 }, .params = .{ .max_tokens = 10 } },
    };
    const run = try runEngine(l.be, dec, &jobs, .{
        .max_num_seqs = 2,
        .max_num_batched_tokens = 4,
        .max_model_len = 40,
        .kv = .{ .block_size = 3, .budget = .{ .bytes = 1 << 30 } },
    }, &.{});
    defer run.deinit();
    try testing.expectEqual(@as(usize, 2), run.n_groups);

    // Every logits row the engine sampled from, against the oracle on the same context. The oracle with every layer
    // attending to everything must be clearly different, or the window would not be tested.
    const n_vocab = dec.w.n_vocab;
    var windowless_gap: f32 = 0;
    for (jobs, run.traces) |job, t| {
        try testing.expectEqual(@as(usize, job.params.max_tokens), t.tokens.items.len);
        for (0..t.tokens.items.len) |row| {
            var context: std.ArrayList(u32) = .empty;
            defer context.deinit(gpa);
            try context.appendSlice(gpa, job.prompt);
            try context.appendSlice(gpa, t.tokens.items[0..row]);
            const got = t.logits.items[row * n_vocab ..][0..n_vocab];
            const want = try ref_model.lastLogitsWith(gpa, &l.file, context.items, .{ .windows = &hybrid.layer_windows });
            defer gpa.free(want);
            try ref_model.expectLogitsClose(want, got, 1e-3);
            const plain = try ref_model.lastLogits(gpa, &l.file, context.items);
            defer gpa.free(plain);
            windowless_gap = @max(windowless_gap, ref_model.maxRelDiff(plain, got));
        }
    }
    try testing.expect(windowless_gap > 1e-2);
}

test "a hybrid model squeezed into a small cache preempts in both groups and changes nothing" {
    const l = try fixture.Loaded.init(gpa, hybrid.options, .{ .threads = 2 });
    defer l.deinit();
    var arch: lib.model.Arch = undefined;
    const dec = hybrid.decoder(l, &arch);
    const max_len = 18; // 6 blocks of 3 tokens for a sequence that grows to the end
    const jobs = [_]Job{
        .{ .prompt = &.{ 3, 17, 5, 5, 39, 0, 12, 8 }, .params = .{ .max_tokens = 10, .sampling = .{ .temp = 0.9, .seed = 5 } } },
        .{ .prompt = &.{ 30, 2, 11, 1, 6 }, .params = .{ .max_tokens = 12 } },
        .{ .prompt = &.{ 9, 9, 8, 7 }, .params = .{ .max_tokens = 13 } },
    };
    const want = try soloAll(l.be, dec, &jobs, max_len, .{});
    defer freeTraces(want);
    const run = try runEngine(l.be, dec, &jobs, .{
        .max_num_seqs = 3,
        .max_num_batched_tokens = 4,
        .max_model_len = max_len,
        // The pool of the full group is the tight one: 7 blocks, with one sequence needing up to 6.
        .kv = .{ .block_size = 3, .budget = .{ .n_blocks = 7 } },
    }, &.{});
    defer run.deinit();
    try testing.expectEqual(@as(usize, 2), run.n_groups);
    try testing.expect(run.stats.preemptions > 0);
    try expectTraces(want, run.traces, dec.w.n_vocab);
}

test "stop ids, token limits and aborts among concurrent requests, in a small cache" {
    const l = try fixture.Loaded.init(gpa, base_model, .{});
    defer l.deinit();
    const dec = l.model.decoder();
    const max_len = 24;
    const prompts = [_][]const u32{
        &.{ 3, 17, 5, 5, 39, 0, 12, 8, 21 },
        &.{ 30, 2, 11 },
        &.{ 1, 4, 9, 16, 25, 36, 2, 8, 13, 22, 31, 7, 5, 5, 1, 2, 3, 4, 5, 6 }, // 20 tokens: 4 left to generate
        &.{ 6, 7, 8, 9, 10, 11 },
        &.{ 2, 4, 6, 8, 10 },
        &.{ 4, 3, 2, 1, 0, 39, 38 },
    };
    // A stop id that the first request would meet in its output on its own, found by running it.
    var free_run = try solo(l.be, dec, .{ .prompt = prompts[0], .params = .{ .max_tokens = 12 } }, max_len, .{});
    defer free_run.deinit();
    const stop = free_run.tokens.items[4];
    const first_stop = std.mem.indexOfScalar(u32, free_run.tokens.items, stop).?;

    const jobs = [_]Job{
        .{ .prompt = prompts[0], .params = .{ .max_tokens = 12, .stop_ids = &.{ 39, stop } } }, // ends at a stop token
        .{ .prompt = prompts[1], .params = .{ .max_tokens = 5 } }, // ends at its length
        .{ .prompt = prompts[2], .params = .{ .max_tokens = 100 } }, // ends at the model length
        .{ .prompt = prompts[3], .params = .{ .max_tokens = 30 } }, // aborted while it waits for a slot
        .{ .prompt = prompts[4], .params = .{ .max_tokens = 6, .sampling = .{ .temp = 0.8, .seed = 3 } } }, // waits, then runs
        .{ .prompt = prompts[5], .params = .{ .max_tokens = 40 } }, // aborted while it runs
    };
    const want = try soloAll(l.be, dec, &jobs, max_len, .{});
    defer freeTraces(want);
    try testing.expectEqual(engine.FinishReason.stop, want[0].finish.?);
    try testing.expect(want[0].tokens.items.len <= first_stop + 1); // (39 is a stop id too, which may come first)
    try testing.expectEqual(engine.FinishReason.length, want[1].finish.?);
    try testing.expectEqual(engine.FinishReason.context, want[2].finish.?);
    try testing.expectEqual(@as(usize, 4), want[2].tokens.items.len);

    const run = try runEngine(l.be, dec, &jobs, .{
        .max_num_seqs = 3,
        .max_num_batched_tokens = 16,
        .max_model_len = max_len,
        .kv = .{ .block_size = 4, .budget = .{ .n_blocks = 6 } }, // as many as one sequence takes at the end: preemptions
    }, &.{ .{ .job = 3, .step = 1 }, .{ .job = 5, .step = 12 } });
    defer run.deinit();
    try testing.expect(run.stats.preemptions > 0);
    const n_vocab = dec.w.n_vocab;
    for ([_]usize{ 0, 1, 2, 4 }) |i| {
        errdefer std.debug.print("job {d}\n", .{i});
        try expectTrace(want[i], run.traces[i], n_vocab, .complete);
    }
    try testing.expectEqual(@as(usize, 0), run.traces[3].tokens.items.len); // never ran
    try testing.expect(run.traces[5].tokens.items.len > 0); // ran, then was cut short
    try expectTrace(want[5], run.traces[5], n_vocab, .prefix);
    try testing.expectEqual(@as(?engine.FinishReason, null), run.traces[5].finish);
}

/// Random prompts and sampling settings; the caller frees with `freeJobs`.
fn randomJobs(rng: std.Random, n: usize, max_prompt: usize, max_new: u32, n_vocab: u32) ![]Job {
    const jobs = try gpa.alloc(Job, n);
    var made: usize = 0;
    errdefer {
        for (jobs[0..made]) |j| gpa.free(j.prompt);
        gpa.free(jobs);
    }
    for (jobs) |*job| {
        const prompt = try gpa.alloc(u32, rng.intRangeAtMost(usize, 1, max_prompt));
        for (prompt) |*t| t.* = rng.uintLessThan(u32, n_vocab);
        const seed = rng.int(u64);
        const sampling: engine.sampler.Params = switch (rng.uintLessThan(u32, 4)) {
            0 => .{},
            1 => .{ .temp = 0.8, .top_k = 10, .seed = seed },
            2 => .{ .temp = 1, .top_p = 0.9, .min_p = 0.02, .seed = seed, .repetition_penalty = 1.2 },
            else => .{ .temp = 0.7, .seed = seed, .presence_penalty = 0.3, .frequency_penalty = 0.2 },
        };
        job.* = .{ .prompt = prompt, .params = .{ .max_tokens = rng.intRangeAtMost(u32, 1, max_new), .sampling = sampling } };
        made += 1;
    }
    return jobs;
}

fn freeJobs(jobs: []Job) void {
    for (jobs) |j| gpa.free(j.prompt);
    gpa.free(jobs);
}

/// Blocks a sequence can need in a pool of these options: the smallest cache the plan accepts.
fn minBlocks(dec: Decoder, o: engine.Options) !u32 {
    const specs = try gpa.alloc(lib.kv.KVSpec, dec.hp.n_layer);
    defer gpa.free(specs);
    dec.kvSpecs(specs);
    var kv = o.kv;
    kv.budget = .{ .bytes = 1 << 30 };
    var p = try lib.kv.spec.plan(gpa, specs, kv, .{
        .max_num_seqs = o.max_num_seqs,
        .max_model_len = o.max_model_len,
        .max_num_batched_tokens = @min(o.max_num_batched_tokens, o.max_model_len),
    }, 1 << 30);
    defer p.deinit();
    return p.groups[0].max_live_blocks;
}

test "random workloads on random caches give what each request gives alone" {
    const l = try fixture.Loaded.init(gpa, base_model, .{ .threads = 2 });
    defer l.deinit();
    const dec = l.model.decoder();
    var prng = std.Random.DefaultPrng.init(0x5eed);
    const rng = prng.random();
    const max_len = 32;
    const cache_types = [_]DType{ .f16, .q8_0, .f32 };
    var preemptions: u64 = 0;
    for (0..8) |round| {
        const jobs = try randomJobs(rng, rng.intRangeAtMost(usize, 3, 8), 12, 14, dec.w.n_vocab);
        defer freeJobs(jobs);
        const cache: Cache = .{
            .dtype_k = cache_types[rng.uintLessThan(usize, cache_types.len)],
            .dtype_v = cache_types[rng.uintLessThan(usize, cache_types.len)],
            .window = if (rng.boolean()) 0 else rng.intRangeAtMost(u32, 3, 9),
        };
        var o: engine.Options = .{
            .max_num_seqs = rng.intRangeAtMost(u32, 1, 4),
            .max_num_batched_tokens = rng.intRangeAtMost(u32, 1, 12),
            .max_model_len = max_len,
            .kv = .{ .block_size = rng.intRangeAtMost(u32, 1, 6), .dtype_k = cache.dtype_k, .dtype_v = cache.dtype_v, .window = cache.window },
        };
        const min = try minBlocks(dec, o);
        o.kv.budget = .{ .n_blocks = min + rng.uintLessThan(u32, 2 * min) };
        errdefer std.debug.print("round {d}: {d} seqs, chunk {d}, {d} blocks of {d}, cache {s}/{s}, window {d}\n", .{
            round,                   o.max_num_seqs,          o.max_num_batched_tokens, o.kv.budget.n_blocks, o.kv.block_size,
            @tagName(cache.dtype_k), @tagName(cache.dtype_v), cache.window,
        });
        const want = try soloAll(l.be, dec, jobs, max_len, cache);
        defer freeTraces(want);
        const run = try runEngine(l.be, dec, jobs, o, &.{});
        defer run.deinit();
        preemptions += run.stats.preemptions;
        try expectTraces(want, run.traces, dec.w.n_vocab);
    }
    try testing.expect(preemptions > 0); // the caches were tight enough, now and then, to matter
}

fn cacheType(dtype: DType) ref.CacheType {
    return std.meta.stringToEnum(ref.CacheType, @tagName(dtype)).?;
}

test "the runner matches the f64 oracle for every cache type and window" {
    const l = try fixture.Loaded.init(gpa, base_model, .{});
    defer l.deinit();
    const prompt = [_]u32{ 3, 17, 5, 5, 39, 0, 12, 8, 21, 30, 2, 11, 1 };
    const pairs = [_][2]DType{
        .{ .f32, .f32 },  .{ .f16, .f16 },  .{ .bf16, .bf16 }, .{ .q8_0, .q8_0 }, .{ .q4_0, .q4_0 },
        .{ .q8_0, .f16 }, .{ .f16, .q4_0 }, .{ .bf16, .q8_0 },
    };
    var tightest: f32 = 0;
    for (pairs) |ty| for ([_]u32{ 0, 5 }) |window| {
        errdefer std.debug.print("cache {s}/{s}, window {d}\n", .{ @tagName(ty[0]), @tagName(ty[1]), window });
        var r = try engine.Runner.init(gpa, l.be, l.model.decoder(), .{ .n_ctx = 16, .dtype_k = ty[0], .dtype_v = ty[1], .window = window });
        defer r.deinit();
        const got = try r.eval(&prompt);
        const windows = [_]u32{ window, window };
        const want = try ref_model.lastLogitsWith(gpa, &l.file, &prompt, .{
            .dtype_k = cacheType(ty[0]),
            .dtype_v = cacheType(ty[1]),
            .windows = &windows,
        });
        defer gpa.free(want);
        try ref_model.expectLogitsClose(want, got, 1e-3);
        // A coarse cache must not be mistaken for a fine one: against f32 the logits move by far more than the tolerance
        // for the 4-bit cache, so the oracle's rounding is really being compared.
        if (ty[0] == .q4_0) {
            const fine = try ref_model.lastLogitsWith(gpa, &l.file, &prompt, .{ .dtype_k = .f32, .dtype_v = .f32, .windows = &windows });
            defer gpa.free(fine);
            tightest = @max(tightest, ref_model.maxRelDiff(fine, got));
        }
    };
    try testing.expect(tightest > 1e-3);
}

test "SmolLM2: concurrent requests give llama.cpp's greedy tokens, and each gives what it gives alone" {
    const dir = testing.environ.getAlloc(gpa, "USELESSINFER_MODELS") catch return error.SkipZigTest;
    defer gpa.free(dir);
    const path = try std.fs.path.join(gpa, &.{ dir, golden.file });
    defer gpa.free(path);
    var file = lib.gguf.File.open(gpa, testing.io, path) catch return error.SkipZigTest;
    defer file.close(testing.io);
    const be = try lib.cpu.createWith(gpa, testing.io, .{ .threads = 4 });
    defer be.deinit();
    var diag: lib.diag.Diag = .{};
    var model = try lib.model.Model.load(gpa, be, &file, &diag);
    defer model.deinit();
    const dec = model.decoder();

    // The golden prompt alone and among others, a sampled copy of it, and two more prompts. The scalar kernels are slow in
    // Debug builds, so generate less there.
    const n_new: u32 = if (builtin.mode == .Debug) 3 else golden.first_divergence;
    const jobs = [_]Job{
        .{ .prompt = &golden.prompt, .params = .{ .max_tokens = n_new } },
        .{ .prompt = golden.prompt[0..2], .params = .{ .max_tokens = n_new } },
        .{ .prompt = &golden.prompt, .params = .{ .max_tokens = n_new, .sampling = everyStage(3) } },
        .{ .prompt = &.{ 4649, 314, 504, 3575, 282, 4649, 314 }, .params = .{ .max_tokens = n_new } },
    };
    const want = try soloAll(be, dec, &jobs, 64, .{});
    defer freeTraces(want);
    const run = try runEngine(be, dec, &jobs, .{
        .max_num_seqs = 4,
        .max_num_batched_tokens = 8, // the prompts are split across steps and share them
        .max_model_len = 64,
        .kv = .{ .block_size = 4, .budget = .{ .bytes = 1 << 30 } },
    }, &.{});
    defer run.deinit();
    try expectTraces(want, run.traces, dec.w.n_vocab);
    // Before the near-tie where our greedy choice leaves llama.cpp's, the tokens are llama.cpp's.
    try testing.expectEqualSlices(u32, golden.greedy[0..n_new], run.traces[0].tokens.items);
}
