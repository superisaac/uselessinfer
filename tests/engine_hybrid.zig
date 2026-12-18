//! A model with sliding and full attention layers in two cache groups (as gemma2 has), on the CPU and on the GPU: its logits
//! against the f64 oracle, and a small cache that preempts in both groups without changing what the requests produce.
const std = @import("std");
const lib = @import("uselessinfer");
const ref_model = @import("ref_model.zig");
const harness = @import("engine_harness.zig");
const Target = @import("target.zig").Target;

const testing = std.testing;
const gpa = testing.allocator;
const fixture = lib.model.fixture;
const Decoder = lib.model.Decoder;

const Job = harness.Job;
const freeTraces = harness.freeTraces;
const soloAll = harness.soloAll;
const runEngine = harness.runEngine;
const expectTraces = harness.expectTraces;
const expectedHits = @import("engine_prefix.zig").expectedHits;
const Script = harness.Script;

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

fn hybridOracle(t: Target) !void {
    const l = try t.load(gpa, hybrid.options, 1);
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
    for (jobs, run.traces) |job, trace| {
        try testing.expectEqual(@as(usize, job.params.max_tokens), trace.tokens.items.len);
        for (0..trace.tokens.items.len) |row| {
            var context: std.ArrayList(u32) = .empty;
            defer context.deinit(gpa);
            try context.appendSlice(gpa, job.prompt);
            try context.appendSlice(gpa, trace.tokens.items[0..row]);
            const got = trace.logits.items[row * n_vocab ..][0..n_vocab];
            const want = try ref_model.lastLogitsWith(gpa, &l.file, context.items, .{ .windows = &hybrid.layer_windows, .quantize_acts = t.quantizeActs() });
            defer gpa.free(want);
            try ref_model.expectLogitsClose(want, got, t.oracleTol());
            const plain = try ref_model.lastLogitsWith(gpa, &l.file, context.items, .{ .quantize_acts = t.quantizeActs() });
            defer gpa.free(plain);
            windowless_gap = @max(windowless_gap, ref_model.maxRelDiff(plain, got));
        }
    }
    try testing.expect(windowless_gap > 1e-2);
}

test "a hybrid model, with sliding and full layers in two cache groups, matches the f64 oracle" {
    try hybridOracle(.cpu);
}

test "a hybrid model, with sliding and full layers in two cache groups, matches the f64 oracle (GPU)" {
    try hybridOracle(.metal);
}

fn hybridPreempts(t: Target) !void {
    const l = try t.load(gpa, hybrid.options, 2);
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
    try expectTraces(want, run.traces, dec.w.n_vocab, t.batchTol());
}

test "a hybrid model squeezed into a small cache preempts in both groups and changes nothing" {
    try hybridPreempts(.cpu);
}

test "a hybrid model squeezed into a small cache preempts in both groups and changes nothing (GPU)" {
    try hybridPreempts(.metal);
}

/// Requests that share a prefix on a model whose sliding group keeps only the blocks inside the window. A block the full
/// group still has may be gone from the window group, and the match then ends at a block whose window is whole: with the
/// small pools the plan sizes, a request that continues the whole sequence of an earlier one (a second turn) finds the
/// blocks at its end, and one that forks off near its start finds none of them.
fn hybridPrefix(t: Target) !void {
    const l = try t.load(gpa, hybrid.options, 1);
    defer l.deinit();
    var arch: lib.model.Arch = undefined;
    const dec = hybrid.decoder(l, &arch);
    const max_len = 48;
    const start = [_]u32{ 3, 17, 5, 5, 39, 0, 12, 8, 21, 30, 2, 11, 1, 6 };
    const first = [_]Job{.{ .prompt = &start, .params = .{ .max_tokens = 9 } }};
    const reply = try soloAll(l.be, dec, &first, max_len, .{});
    defer freeTraces(reply);
    const turn = start ++ reply[0].tokens.items[0..9].* ++ [_]u32{ 4, 5 };
    const forked = start[0..10].* ++ [_]u32{ 25, 26, 27, 28, 29 };
    const jobs = [_]Job{
        first[0],
        .{ .prompt = &turn, .params = .{ .max_tokens = 6 } },
        .{ .prompt = &forked, .params = .{ .max_tokens = 6 } },
        .{ .prompt = &start, .params = .{ .max_tokens = 4 } },
    };
    const want = try soloAll(l.be, dec, &jobs, max_len, .{});
    defer freeTraces(want);
    const ample = expectedHits(3, &jobs, want);
    const Case = struct { seqs: u32, chunk: u32, kv: lib.kv.KVConfig };
    const cases = [_]Case{
        // Pools as the plan sizes them.
        .{ .seqs = 1, .chunk = 4, .kv = .{ .block_size = 3, .prefix_cache = true, .budget = .{ .bytes = 1 << 30 } } },
        // Pools that forget nothing: the same hits as a model without a window.
        .{ .seqs = 1, .chunk = 4, .kv = .{ .block_size = 3, .prefix_cache = true, .budget = .{ .n_blocks = 100 } } },
        .{ .seqs = 1, .chunk = 64, .kv = .{ .block_size = 3, .prefix_cache = true, .budget = .{ .n_blocks = 100 } } },
        // Several at once in a cache too tight for them.
        .{ .seqs = 3, .chunk = 64, .kv = .{ .block_size = 3, .prefix_cache = true, .budget = .{ .n_blocks = 16 } } },
    };
    for (cases, 0..) |c, i| {
        errdefer std.debug.print("case {d}\n", .{i});
        const run = try runEngine(l.be, dec, &jobs, .{
            .max_num_seqs = c.seqs,
            .max_num_batched_tokens = c.chunk,
            .max_model_len = max_len,
            .kv = c.kv,
        }, &.{});
        defer run.deinit();
        try testing.expectEqual(@as(usize, 2), run.n_groups);
        try expectTraces(want, run.traces, dec.w.n_vocab, t.batchTol());
        switch (i) {
            0 => {
                // The second turn takes the 7 full blocks its predecessor computed (22 tokens), 21 of them; the forked
                // request and the repeated one find at most what the window group still has.
                try testing.expect(run.stats.prefix_hit_tokens >= 21);
                try testing.expect(run.stats.prefix_hit_tokens <= ample);
            },
            1, 2 => try testing.expectEqual(@as(u64, ample), run.stats.prefix_hit_tokens),
            else => try testing.expect(run.stats.preemptions > 0),
        }
    }
    try testing.expect(ample > 21);
}

test "a hybrid model shares prefix blocks of both groups, whatever the window group still holds" {
    try hybridPrefix(.cpu);
}

test "a hybrid model shares prefix blocks of both groups, whatever the window group still holds (GPU)" {
    try hybridPrefix(.metal);
}

/// Drafts on a model with a sliding group and a full group: the window group allocates and releases blocks as the window moves,
/// and a draft that is not confirmed must leave neither of them short of a block or holding a wrong one. Pools as the plan
/// sizes them, and the tight pool of the preemption test above (where drafts only ever use blocks that are free).
fn hybridSpec(t: Target) !void {
    const l = try t.load(gpa, hybrid.options, 1);
    defer l.deinit();
    var arch: lib.model.Arch = undefined;
    const dec = hybrid.decoder(l, &arch);
    const max_len = 18;
    const jobs = [_]Job{
        .{ .prompt = &.{ 3, 17, 5, 5, 39, 0, 12, 8 }, .params = .{ .max_tokens = 10 } },
        .{ .prompt = &.{ 30, 2, 11, 1, 6 }, .params = .{ .max_tokens = 12 } },
        .{ .prompt = &.{ 9, 9, 8, 7 }, .params = .{ .max_tokens = 13 } },
    };
    const want = try soloAll(l.be, dec, &jobs, max_len, .{});
    defer freeTraces(want);
    var accepted: u64 = 0;
    var preemptions: u64 = 0;
    for ([_]lib.kv.spec.Budget{ .{ .bytes = 1 << 30 }, .{ .n_blocks = 7 } }) |budget| for ([_]Script.Mode{ .right, .mixed }) |mode| for ([_]u32{ 4, 8 }) |chunk| {
        errdefer std.debug.print("budget {any}, {s}, chunk {d}\n", .{ budget, @tagName(mode), chunk });
        var script = Script.init(&jobs, want, dec.w.n_vocab, chunk, mode);
        const run = try runEngine(l.be, dec, &jobs, .{
            .max_num_seqs = 3,
            .max_num_batched_tokens = chunk,
            .max_model_len = max_len,
            .kv = .{ .block_size = 3, .budget = budget },
            .spec = .{ .max_draft = 4, .source = script.source() },
        }, &.{});
        defer run.deinit();
        try testing.expectEqual(@as(usize, 2), run.n_groups);
        try expectTraces(want, run.traces, dec.w.n_vocab, t.batchTol());
        accepted += run.stats.draft_accepted;
        preemptions += run.stats.preemptions;
    };
    try testing.expect(accepted > 0 and preemptions > 0);
}

test "a hybrid model with drafts gives the same tokens, in a roomy cache and in a tight one" {
    try hybridSpec(.cpu);
}

test "a hybrid model with drafts gives the same tokens, in a roomy cache and in a tight one (GPU)" {
    try hybridSpec(.metal);
}
