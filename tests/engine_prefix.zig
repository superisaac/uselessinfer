//! The prefix cache end to end, on generated tiny models, on the CPU and on the GPU. A request that finds the start of its
//! tokens in the cache computes only what follows, and must still produce what it produces alone on a single-stream
//! `Runner`: the same tokens and, on the CPU, the same logits bit for bit (on the GPU, to the tolerance of any other
//! batching). That has to hold across cache types and block sizes, chunking, preemption, cache salts, evicted blocks that come
//! back from the RAM tier, and blocks that come back from files after a restart. The sequential scenarios check how many
//! tokens the cache saved against a count worked out from the tokens themselves.
const std = @import("std");
const lib = @import("uselessinfer");
const harness = @import("engine_harness.zig");
const Target = @import("target.zig").Target;

const testing = std.testing;
const gpa = testing.allocator;
const fixture = lib.model.fixture;
const DType = lib.dtype.DType;

const Job = harness.Job;
const Trace = harness.Trace;
const Cache = harness.Cache;
const base_model = harness.base_model;
const freeTraces = harness.freeTraces;
const soloAll = harness.soloAll;
const runEngine = harness.runEngine;
const expectTraces = harness.expectTraces;

/// What the requests have in common (21 tokens: five blocks of 4 and one more), and the requests.
pub const system = [_]u32{ 3, 17, 5, 5, 39, 0, 12, 8, 21, 30, 2, 11, 1, 6, 4, 9, 16, 25, 36, 7, 13 };
pub const prompt_a = system ++ [_]u32{ 2, 9, 14 };
pub const prompt_b = system ++ [_]u32{ 20, 21 };
pub const prompt_c = prompt_a ++ [_]u32{ 33, 34 };
pub const prompt_d = system;
pub const prompt_other = [_]u32{ 38, 37, 36, 35, 34, 33, 32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9 };
const max_len = 40;
const new_tokens = 6;

const shared_jobs = [_]Job{
    .{ .prompt = &prompt_a, .params = .{ .max_tokens = new_tokens } },
    .{ .prompt = &prompt_b, .params = .{ .max_tokens = new_tokens } },
    .{ .prompt = &prompt_c, .params = .{ .max_tokens = new_tokens } },
    .{ .prompt = &prompt_d, .params = .{ .max_tokens = new_tokens } },
};

/// Token `k` of the tokens request `j` computed: its prompt, then what it generated except the last token (which no step
/// ever computes).
fn computed(jobs: []const Job, traces: []const Trace, j: usize) usize {
    return jobs[j].prompt.len + traces[j].tokens.items.len - 1;
}

fn tokenAt(jobs: []const Job, traces: []const Trace, j: usize, k: usize) u32 {
    return if (k < jobs[j].prompt.len) jobs[j].prompt[k] else traces[j].tokens.items[k - jobs[j].prompt.len];
}

/// Tokens a sequential run (one request at a time, a cache that forgets nothing) does not compute again: for each request
/// the longest chain of full blocks it has in common with any earlier request, leaving one token to compute.
pub fn expectedHits(bs: u32, jobs: []const Job, traces: []const Trace) usize {
    var total: usize = 0;
    for (jobs, 0..) |job, i| {
        var best: usize = 0;
        for (0..i) |j| {
            var lcp: usize = 0;
            while (lcp < job.prompt.len and lcp < computed(jobs, traces, j) and job.prompt[lcp] == tokenAt(jobs, traces, j, lcp)) lcp += 1;
            best = @max(best, lcp / bs);
        }
        total += @min(best, (job.prompt.len - 1) / bs) * bs;
    }
    return total;
}

fn tokensWithoutCache(jobs: []const Job, traces: []const Trace) usize {
    var n: usize = 0;
    for (0..jobs.len) |j| n += computed(jobs, traces, j);
    return n;
}

fn sequential(t: Target) !void {
    const types = [_][2]DType{ .{ .f16, .f16 }, .{ .q8_0, .q8_0 }, .{ .q4_0, .q4_0 }, .{ .f32, .q8_0 } };
    for (t.threadCounts()) |threads| {
        const l = try t.load(gpa, base_model, threads);
        defer l.deinit();
        const dec = l.model.decoder();
        for (types) |ty| {
            const cache: Cache = .{ .dtype_k = ty[0], .dtype_v = ty[1] };
            const want = try soloAll(l.be, dec, &shared_jobs, max_len, cache);
            defer freeTraces(want);
            for ([_]u32{ 1, 3, 4, 16 }) |bs| for ([_]u32{ 3, 64 }) |chunk| {
                errdefer std.debug.print("threads {d}, cache {s}/{s}, blocks of {d}, chunk {d}\n", .{ threads, @tagName(ty[0]), @tagName(ty[1]), bs, chunk });
                const run = try runEngine(l.be, dec, &shared_jobs, .{
                    .max_num_seqs = 1, // one request at a time: each finds what the earlier ones left
                    .max_num_batched_tokens = chunk,
                    .max_model_len = max_len,
                    .kv = .{
                        .block_size = bs,
                        .dtype_k = cache.dtype_k,
                        .dtype_v = cache.dtype_v,
                        .prefix_cache = true,
                        .budget = .{ .n_blocks = 400 / bs + 8 }, // room for every block of every request
                    },
                }, &.{});
                defer run.deinit();
                try expectTraces(want, run.traces, dec.w.n_vocab, t.batchTol());
                const hits = expectedHits(bs, &shared_jobs, want);
                try testing.expect(hits >= 3 * 20 / bs * bs - 3 * (bs - 1)); // the system prompt at least, three times over
                try testing.expectEqual(@as(u64, hits), run.stats.prefix_hit_tokens);
                try testing.expectEqual(@as(u64, 3), run.stats.prefix_hits);
                try testing.expectEqual(@as(u64, shared_jobs.len), run.stats.prefix_lookups);
                // The saved tokens are tokens that no step computed.
                try testing.expectEqual(@as(u64, tokensWithoutCache(&shared_jobs, want) - hits), run.stats.tokens);
            };
        }
    }
}

test "requests that share a prefix skip it, and give what each gives alone" {
    try sequential(.cpu);
}

test "requests that share a prefix skip it, and give what each gives alone (GPU)" {
    try sequential(.metal);
}

fn concurrent(t: Target) !void {
    const l = try t.load(gpa, base_model, 3);
    defer l.deinit();
    const dec = l.model.decoder();
    const want = try soloAll(l.be, dec, &shared_jobs, max_len, .{});
    defer freeTraces(want);
    // Everything at once, two at a time and with a cache so small that requests are preempted and recompute (finding
    // their own blocks, and each other's, again): no change in what they produce.
    const cases = [_]struct { seqs: u32, blocks: u32, chunk: u32 }{
        .{ .seqs = 4, .blocks = 200, .chunk = 64 },
        .{ .seqs = 2, .blocks = 60, .chunk = 5 },
        .{ .seqs = 3, .blocks = 12, .chunk = 7 },
        .{ .seqs = 4, .blocks = 10, .chunk = 64 },
    };
    var preempted: u64 = 0;
    var hit: u64 = 0;
    for (cases) |c| {
        errdefer std.debug.print("{d} sequences, {d} blocks, chunk {d}\n", .{ c.seqs, c.blocks, c.chunk });
        const run = try runEngine(l.be, dec, &shared_jobs, .{
            .max_num_seqs = c.seqs,
            .max_num_batched_tokens = c.chunk,
            .max_model_len = max_len,
            .kv = .{ .block_size = 4, .prefix_cache = true, .budget = .{ .n_blocks = c.blocks } },
        }, &.{});
        defer run.deinit();
        try expectTraces(want, run.traces, dec.w.n_vocab, t.batchTol());
        preempted += run.stats.preemptions;
        hit += run.stats.prefix_hit_tokens;
    }
    try testing.expect(preempted > 0 and hit > 0);
}

test "concurrent requests and a cache too small for them, with sharing, change nothing" {
    try concurrent(.cpu);
}

test "concurrent requests and a cache too small for them, with sharing, change nothing (GPU)" {
    try concurrent(.metal);
}

fn salts(t: Target) !void {
    const l = try t.load(gpa, base_model, 1);
    defer l.deinit();
    const dec = l.model.decoder();
    const params = [_][]const u8{ "tenant-a", "tenant-b", "tenant-a", "", "" };
    var jobs: [params.len]Job = undefined;
    for (&jobs, params) |*j, salt| j.* = .{ .prompt = &prompt_c, .params = .{ .max_tokens = 3, .cache_salt = salt } };
    const want = try soloAll(l.be, dec, &jobs, max_len, .{});
    defer freeTraces(want);
    const run = try runEngine(l.be, dec, &jobs, .{
        .max_num_seqs = 1,
        .max_model_len = max_len,
        .kv = .{ .block_size = 4, .prefix_cache = true, .budget = .{ .n_blocks = 80 } },
    }, &.{});
    defer run.deinit();
    try expectTraces(want, run.traces, dec.w.n_vocab, t.batchTol());
    // The prompt has 26 tokens: 6 blocks are shared by a request with the same salt. Only the third and the fifth find
    // them; the first, the second and the fourth are the first of their salt.
    try testing.expectEqual(@as(u64, 2), run.stats.prefix_hits);
    try testing.expectEqual(@as(u64, 2 * 24), run.stats.prefix_hit_tokens);
}

test "requests with different cache salts never share blocks" {
    try salts(.cpu);
}

test "requests with different cache salts never share blocks (GPU)" {
    try salts(.metal);
}

fn conversation(t: Target) !void {
    // A second turn: the prompt is the first turn's prompt, its reply and a new question. The blocks of the reply were
    // cached as the first turn generated them.
    const l = try t.load(gpa, base_model, 1);
    defer l.deinit();
    const dec = l.model.decoder();
    const first = [_]Job{.{ .prompt = &prompt_a, .params = .{ .max_tokens = 10 } }};
    const reply = try soloAll(l.be, dec, &first, max_len, .{});
    defer freeTraces(reply);
    var second: [prompt_a.len + 10 + 3]u32 = undefined;
    @memcpy(second[0..prompt_a.len], &prompt_a);
    @memcpy(second[prompt_a.len..][0..10], reply[0].tokens.items);
    @memcpy(second[prompt_a.len + 10 ..], &[_]u32{ 7, 8, 9 });
    const jobs = [_]Job{ first[0], .{ .prompt = &second, .params = .{ .max_tokens = 5 } } };
    const want = try soloAll(l.be, dec, &jobs, max_len, .{});
    defer freeTraces(want);
    const run = try runEngine(l.be, dec, &jobs, .{
        .max_num_seqs = 1,
        .max_model_len = max_len,
        .kv = .{ .block_size = 4, .prefix_cache = true, .budget = .{ .n_blocks = 80 } },
    }, &.{});
    defer run.deinit();
    try expectTraces(want, run.traces, dec.w.n_vocab, t.batchTol());
    // The first turn computed 24 + 9 tokens: 8 full blocks, all of which the second turn (37 tokens) has in common.
    try testing.expectEqual(@as(u64, 32), run.stats.prefix_hit_tokens);
    try testing.expectEqual(@as(u64, expectedHits(4, &jobs, want)), run.stats.prefix_hit_tokens);
}

test "a second turn finds the reply of the first in the cache" {
    try conversation(.cpu);
}

test "a second turn finds the reply of the first in the cache (GPU)" {
    try conversation(.metal);
}

/// A pool that holds one request, and requests that push each other out of it: A, then an unrelated one that takes A's
/// blocks, then A again with a longer prompt.
fn ramTier(t: Target) !void {
    const l = try t.load(gpa, base_model, 1);
    defer l.deinit();
    const dec = l.model.decoder();
    const jobs = [_]Job{
        .{ .prompt = &prompt_a, .params = .{ .max_tokens = new_tokens } },
        .{ .prompt = &prompt_other, .params = .{ .max_tokens = new_tokens } },
        .{ .prompt = &prompt_c, .params = .{ .max_tokens = new_tokens } },
    };
    const want = try soloAll(l.be, dec, &jobs, max_len, .{});
    defer freeTraces(want);
    const kv: lib.kv.KVConfig = .{ .block_size = 4, .prefix_cache = true, .budget = .{ .n_blocks = 10 } };
    // Without a tier the second request has pushed the first one's blocks out for good.
    {
        const run = try runEngine(l.be, dec, &jobs, .{ .max_num_seqs = 1, .max_model_len = max_len, .kv = kv }, &.{});
        defer run.deinit();
        try expectTraces(want, run.traces, dec.w.n_vocab, t.batchTol());
        try testing.expect(run.stats.prefix_hit_tokens < 24);
    }
    var with = kv;
    with.tier = .{ .ram_bytes = 1 << 24 };
    const run = try runEngine(l.be, dec, &jobs, .{ .max_num_seqs = 1, .max_model_len = max_len, .kv = with, .io = testing.io }, &.{});
    defer run.deinit();
    try expectTraces(want, run.traces, dec.w.n_vocab, t.batchTol());
    try testing.expectEqual(@as(u64, expectedHits(4, &jobs, want)), run.stats.prefix_hit_tokens);
    try testing.expect(run.tier.?.ram_hits > 0);
    try testing.expectEqual(@as(u64, 0), run.tier.?.io_errors);
}

test "blocks pushed out of a small pool come back from the RAM tier" {
    try ramTier(.cpu);
}

test "blocks pushed out of a small pool come back from the RAM tier (GPU)" {
    try ramTier(.metal);
}

/// Flip a byte near the end of the payload of every block file under `ssd`, whatever model it belongs to.
fn corruptEveryFile(dir: std.Io.Dir) !void {
    var top = try dir.openDir(testing.io, "ssd", .{ .iterate = true });
    defer top.close(testing.io);
    var models = top.iterate();
    while (try models.next(testing.io)) |m| {
        if (m.kind != .directory) continue;
        var model = try top.openDir(testing.io, m.name, .{ .iterate = true });
        defer model.close(testing.io);
        var prefixes = model.iterate();
        while (try prefixes.next(testing.io)) |p| {
            if (p.kind != .directory) continue;
            var sub = try model.openDir(testing.io, p.name, .{ .iterate = true });
            defer sub.close(testing.io);
            var files = sub.iterate();
            while (try files.next(testing.io)) |f| {
                var file = try sub.openFile(testing.io, f.name, .{ .mode = .read_write });
                defer file.close(testing.io);
                const at = (try file.stat(testing.io)).size - 7;
                try file.writePositionalAll(testing.io, &.{0xA5}, at);
            }
        }
    }
}

fn restart(t: Target) !void {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const ssd = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/ssd", .{tmp.sub_path});
    defer gpa.free(ssd);
    const l = try t.load(gpa, base_model, 1);
    defer l.deinit();
    const dec = l.model.decoder();
    const first = [_]Job{.{ .prompt = &prompt_a, .params = .{ .max_tokens = new_tokens } }};
    const later = [_]Job{.{ .prompt = &prompt_c, .params = .{ .max_tokens = new_tokens } }};
    const want_first = try soloAll(l.be, dec, &first, max_len, .{});
    defer freeTraces(want_first);
    const want_later = try soloAll(l.be, dec, &later, max_len, .{});
    defer freeTraces(want_later);
    const opts: lib.engine.Options = .{
        .max_num_seqs = 1,
        .max_model_len = max_len,
        .io = testing.io,
        .kv = .{ .block_size = 4, .prefix_cache = true, .tier = .{ .ssd_dir = ssd }, .budget = .{ .n_blocks = 40 } },
    };
    {
        // The first process: the cache is empty, and what it computes is written out when it ends.
        const run = try runEngine(l.be, dec, &first, opts, &.{});
        defer run.deinit();
        try expectTraces(want_first, run.traces, dec.w.n_vocab, t.batchTol());
        try testing.expectEqual(@as(u64, 0), run.stats.prefix_hit_tokens);
    }
    {
        // The second process finds the prompt of the first in the files: no step computes it.
        const run = try runEngine(l.be, dec, &later, opts, &.{});
        defer run.deinit();
        try expectTraces(want_later, run.traces, dec.w.n_vocab, t.batchTol());
        try testing.expectEqual(@as(u64, 24), run.stats.prefix_hit_tokens);
        try testing.expectEqual(@as(u64, 6), run.tier.?.ssd_hits);
        try testing.expectEqual(@as(u64, later[0].prompt.len + new_tokens - 1 - 24), run.stats.tokens);
    }
    {
        // Another model never reads them: another fingerprint, so another cache.
        const other = try t.load(gpa, .{ .dtype = .q8_0, .head_dim = 32, .seed = 4242 }, 1);
        defer other.deinit();
        const odec = other.model.decoder();
        const want = try soloAll(other.be, odec, &later, max_len, .{});
        defer freeTraces(want);
        const run = try runEngine(other.be, odec, &later, opts, &.{});
        defer run.deinit();
        try expectTraces(want, run.traces, odec.w.n_vocab, t.batchTol());
        try testing.expectEqual(@as(u64, 0), run.stats.prefix_hit_tokens);
        try testing.expectEqual(@as(u64, 0), run.tier.?.ssd_hits);
    }
    {
        // The other model left the first one's files alone.
        const run = try runEngine(l.be, dec, &later, opts, &.{});
        defer run.deinit();
        try expectTraces(want_later, run.traces, dec.w.n_vocab, t.batchTol());
        try testing.expectEqual(@as(u64, 24), run.stats.prefix_hit_tokens);
    }
    // Files that fail their checksum are dropped and the request just computes everything.
    try corruptEveryFile(tmp.dir);
    {
        const run = try runEngine(l.be, dec, &later, opts, &.{});
        defer run.deinit();
        try expectTraces(want_later, run.traces, dec.w.n_vocab, t.batchTol());
        try testing.expectEqual(@as(u64, 0), run.stats.prefix_hit_tokens);
        try testing.expect(run.tier.?.rejected > 0);
        try testing.expectEqual(@as(u64, 0), run.tier.?.ssd_hits);
    }
}

test "after a restart the blocks come back from files, and only for the same model" {
    try restart(.cpu);
}

test "after a restart the blocks come back from files, and only for the same model (GPU)" {
    try restart(.metal);
}

test "configurations the cache cannot honor are refused without leaking" {
    const l = try Target.cpu.load(gpa, base_model, 1);
    defer l.deinit();
    const dec = l.model.decoder();
    const Engine = lib.engine.Engine;
    // A tier writes files and needs the io for it.
    try testing.expectError(error.InvalidArgument, Engine.create(gpa, l.be, dec, .{
        .max_model_len = 16,
        .kv = .{ .block_size = 4, .prefix_cache = true, .tier = .{ .ram_bytes = 1 << 20 }, .budget = .{ .n_blocks = 20 } },
    }));
    // The prefix cache shares blocks: a contiguous cache has none to share; a tier without the cache has nothing to keep.
    try testing.expectError(error.InvalidArgument, Engine.create(gpa, l.be, dec, .{
        .max_model_len = 16,
        .kv = .{ .layout = .contiguous, .prefix_cache = true, .budget = .{ .bytes = 1 << 20 } },
    }));
    try testing.expectError(error.InvalidArgument, Engine.create(gpa, l.be, dec, .{
        .max_model_len = 16,
        .io = testing.io,
        .kv = .{ .block_size = 4, .tier = .{ .ram_bytes = 1 << 20 }, .budget = .{ .n_blocks = 20 } },
    }));
    // A directory that cannot be made is an error too, and the engine that was half built is released. (The tier says why in
    // a warning, which this log does not need.)
    {
        const level = testing.log_level;
        testing.log_level = .err;
        defer testing.log_level = level;
        try testing.expectError(error.Io, Engine.create(gpa, l.be, dec, .{
            .max_model_len = 16,
            .io = testing.io,
            .kv = .{ .block_size = 4, .prefix_cache = true, .tier = .{ .ssd_dir = "/dev/null/cannot-be-a-directory" }, .budget = .{ .n_blocks = 20 } },
        }));
    }
    // The same engine without the tiers works, and a cache with the RAM tier needs no directory.
    const e = try Engine.create(gpa, l.be, dec, .{
        .max_model_len = 16,
        .io = testing.io,
        .kv = .{ .block_size = 4, .prefix_cache = true, .tier = .{ .ram_bytes = 1 << 20 }, .budget = .{ .n_blocks = 20 } },
    });
    defer e.destroy();
    try testing.expect(e.cache != null and e.tier != null and e.tierStats().?.ssd_files == 0);
}
