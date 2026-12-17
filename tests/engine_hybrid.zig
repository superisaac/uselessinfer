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
