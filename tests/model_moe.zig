//! The mixture-of-experts model stack on the CPU and on the GPU, on generated tiny models: the decoder and the runner against
//! the f64 reference of `ref_model.zig` (the layouts of OLMoE, Qwen3-MoE and Mixtral, shared experts, dense leading layers,
//! every weight type), requests batched together against requests alone, and the thread count.
//!
//! The reference takes the rope style, the qk-norm and the default of the renormalization from the same `Arch` declaration
//! the decoder does, so these tests check that the decoder does what the declaration says; that the declarations are right
//! is checked against real files (`model_e2e.zig`, `tools/compare_generate.py`).
const std = @import("std");
const builtin = @import("builtin");
const lib = @import("uselessinfer");
const ref_model = @import("ref_model.zig");
const harness = @import("engine_harness.zig");
const Target = @import("target.zig").Target;

const gpa = std.testing.allocator;
const Fixture = lib.model.fixture.Options;
const Loaded = lib.model.fixture.Loaded;
const Job = harness.Job;
const Script = harness.Script;

const prompt = [_]u32{ 3, 17, 5, 5, 39, 0, 12, 8, 21, 30, 2, 11, 1 };
/// Two tokens to feed one at a time after the prompt, which is how a request decodes.
const more = [_]u32{ 7, 20 };

/// How far the logits of a model of this weight type may be from the reference's. Where the activations are rounded to a block
/// format before they meet the weights (the CPU, for the types that have an integer kernel), the engine's float sums and the
/// reference's f64 sums, which differ by 1e-7, now and then put one activation on the other side of a rounding boundary.
/// The logits then move for good by up to a few percent (measured over 24 seeds of the largest layout below: a third of the
/// runs, and 2e-2 at most), where the other types stay within 1e-4. An error in the experts is an order of magnitude larger,
/// and the integer kernels of the experts are compared bit for bit with the reference by the conformance suite.
fn tolerance(t: Target, dtype: lib.dtype.DType) f32 {
    const rounds = t.quantizeActs() and lib.quant.get(dtype).dot_type != null;
    return if (rounds) 5e-2 else t.oracleTol();
}

/// Logits of the prompt, then of each of `more` fed alone, against the reference's on every prefix.
fn expectOracle(t: Target, o: Fixture) !void {
    const l = try t.load(gpa, o, 1);
    defer l.deinit();
    var runner = try lib.engine.Runner.init(gpa, l.be, l.model.decoder(), .{ .n_ctx = 32, .max_batch = 5 });
    defer runner.deinit();
    var seq: [prompt.len + more.len]u32 = undefined;
    @memcpy(seq[0..prompt.len], &prompt);
    @memcpy(seq[prompt.len..], &more);
    var got = try runner.eval(seq[0..prompt.len]);
    for (0..more.len + 1) |i| {
        const n = prompt.len + i;
        const want = try ref_model.lastLogitsWith(gpa, &l.file, seq[0..n], .{ .quantize_acts = t.quantizeActs() });
        defer gpa.free(want);
        errdefer std.debug.print("after {d} tokens\n", .{n});
        try ref_model.expectLogitsClose(want, got, tolerance(t, o.dtype));
        if (i < more.len) got = try runner.eval(seq[n..][0..1]);
    }
}

const Layout = struct { name: []const u8, o: Fixture };

/// Every way the feed-forward block of a layer can differ: who normalizes q and k, whether the chosen weights are
/// renormalized (by the architecture or by the file), a shared block, dense layers up front, and how many experts a token uses.
const layouts = [_]Layout{
    .{ .name = "olmoe", .o = .{ .arch = "olmoe", .n_expert = 8, .n_expert_used = 2, .n_ff_exp = 32 } },
    .{ .name = "qwen3moe", .o = .{ .arch = "qwen3moe", .n_expert = 8, .n_expert_used = 3, .n_ff_exp = 32 } },
    .{ .name = "mixtral: a llama with experts as wide as its dense block", .o = .{ .n_expert = 4, .n_expert_used = 2 } },
    .{ .name = "every expert for every token", .o = .{ .n_expert = 4, .n_expert_used = 4, .n_ff_exp = 64 } },
    .{ .name = "a single expert", .o = .{ .arch = "olmoe", .n_expert = 5, .n_expert_used = 1, .n_ff_exp = 32 } },
    .{ .name = "two shared experts", .o = .{ .arch = "qwen3moe", .n_expert = 6, .n_expert_used = 2, .n_ff_exp = 32, .n_expert_shared = 2 } },
    .{ .name = "a shared block of its own width", .o = .{ .n_expert = 4, .n_expert_used = 2, .n_ff_exp = 32, .n_expert_shared = 1, .n_ff_shexp = 96 } },
    .{ .name = "dense leading layer", .o = .{ .arch = "olmoe", .n_layer = 3, .n_dense_leading = 1, .n_expert = 6, .n_expert_used = 2, .n_ff_exp = 32 } },
    .{ .name = "weights renormalized by the file", .o = .{ .arch = "olmoe", .n_expert = 8, .n_expert_used = 2, .n_ff_exp = 32, .expert_weights_norm = true } },
    .{ .name = "weights kept and scaled by the file", .o = .{ .arch = "qwen3moe", .n_expert = 8, .n_expert_used = 2, .n_ff_exp = 32, .expert_weights_norm = false, .expert_weights_scale = 2.5 } },
    .{ .name = "many layers and heads", .o = .{ .arch = "qwen3moe", .n_layer = 4, .n_head = 6, .n_head_kv = 3, .head_dim = 32, .n_expert = 8, .n_expert_used = 2, .n_ff_exp = 32, .n_expert_shared = 1, .n_dense_leading = 1, .rope_dims = 16, .seed = 5 } },
};

fn layoutsMatch(t: Target) !void {
    for (layouts) |layout| for ([_]lib.dtype.DType{ .q8_0, .f32 }) |dtype| {
        errdefer std.debug.print("{s}, {s}\n", .{ layout.name, @tagName(dtype) });
        var o = layout.o;
        o.dtype = dtype;
        try expectOracle(t, o);
    };
}

test "the decoder matches the reference on every layout of the experts, on the CPU" {
    try layoutsMatch(.cpu);
}

test "the decoder matches the reference on every layout of the experts (GPU)" {
    try layoutsMatch(.metal);
}

fn weightTypes(t: Target) !void {
    // K-quants need rows of 256, the experts' down matrices included.
    const big: Fixture = .{ .n_embd = 256, .head_dim = 64, .n_ff = 256, .n_ff_exp = 256, .n_vocab = 64, .n_expert = 4, .n_expert_used = 2 };
    const small: Fixture = .{ .n_expert = 6, .n_expert_used = 2, .n_ff_exp = 32, .n_expert_shared = 1 };
    const configs = [_]Fixture{
        withType(small, .f32, "olmoe"),
        withType(small, .f16, "qwen3moe"),
        withType(small, .bf16, "olmoe"),
        withType(small, .q8_0, "qwen3moe"),
        withType(small, .q4_0, "olmoe"),
        withType(big, .q4_k, "qwen3moe"),
        withType(big, .q5_k, "olmoe"),
        withType(big, .q6_k, "qwen3moe"),
    };
    for (configs) |cfg| {
        errdefer std.debug.print("{s}, {s}\n", .{ cfg.arch, @tagName(cfg.dtype) });
        try expectOracle(t, cfg);
    }
}

fn withType(o: Fixture, dtype: lib.dtype.DType, arch: []const u8) Fixture {
    var c = o;
    c.dtype = dtype;
    c.arch = arch;
    c.untied = dtype == .q4_0 or dtype == .f16;
    return c;
}

test "the experts of every weight type match the reference, on the CPU" {
    try weightTypes(.cpu);
}

test "the experts of every weight type match the reference (GPU)" {
    try weightTypes(.metal);
}

/// The settings that change what the experts add are not ignored: the same weights under another normalization or scale
/// give logits that are far apart, so the reference comparisons above can tell the settings apart.
fn settingsMatter(t: Target) !void {
    const base: Fixture = .{ .arch = "olmoe", .dtype = .q8_0, .n_expert = 8, .n_expert_used = 2, .n_ff_exp = 32 };
    var kept = base;
    kept.expert_weights_norm = false;
    var renormalized = base;
    renormalized.expert_weights_norm = true;
    var scaled = base;
    scaled.expert_weights_scale = 2.5;
    var more_experts = base;
    more_experts.n_expert_used = 3;
    var logits: [5][]f32 = undefined;
    var made: usize = 0;
    defer for (logits[0..made]) |x| gpa.free(x);
    for ([_]Fixture{ base, kept, renormalized, scaled, more_experts }) |o| {
        const l = try t.load(gpa, o, 1);
        defer l.deinit();
        var runner = try lib.engine.Runner.init(gpa, l.be, l.model.decoder(), .{ .n_ctx = 32 });
        defer runner.deinit();
        logits[made] = try gpa.dupe(f32, try runner.eval(&prompt));
        made += 1;
    }
    // The default of OLMoE keeps the softmax weights: stating it in the file changes nothing.
    try harness.expectLogits(logits[0], logits[1], logits[0].len, t.batchTol());
    for (logits[2..]) |other| try std.testing.expect(ref_model.maxRelDiff(logits[0], other) > 1e-2);
}

test "renormalization, scale and the number of experts change the logits" {
    try settingsMatter(.cpu);
}

test "renormalization, scale and the number of experts change the logits (GPU)" {
    try settingsMatter(.metal);
}

const batch_jobs = [_]Job{
    .{ .prompt = &.{ 3, 17, 5, 5, 39, 0, 12, 8, 21, 30 }, .params = .{ .max_tokens = 14 } },
    .{ .prompt = &.{ 30, 2, 11, 1, 1, 7 }, .params = .{ .max_tokens = 16, .sampling = .{ .temp = 0.9, .top_k = 8, .seed = 7 } } },
    .{ .prompt = &.{ 1, 4, 9, 16, 25, 36, 2, 8, 13 }, .params = .{ .max_tokens = 12 } },
    .{ .prompt = &.{ 6, 6, 6 }, .params = .{ .max_tokens = 18, .sampling = .{ .temp = 1, .min_p = 0.05, .seed = 11 } } },
};

/// Batching is invisible with experts too: a token goes through the experts its own scores choose, whichever tokens share
/// its step and whichever experts those use (on the CPU bit for bit, on the GPU to a tolerance).
fn batching(t: Target) !void {
    const models = [_]Fixture{
        .{ .arch = "olmoe", .dtype = .q8_0, .head_dim = 32, .n_expert = 8, .n_expert_used = 2, .n_ff_exp = 32 },
        .{ .arch = "qwen3moe", .dtype = .f32, .head_dim = 32, .n_layer = 3, .n_dense_leading = 1, .n_expert = 6, .n_expert_used = 3, .n_ff_exp = 32, .n_expert_shared = 1 },
    };
    const max_len = 40;
    for (models) |o| for (t.threadCounts()) |threads| {
        errdefer std.debug.print("{s}, {s}, {d} threads\n", .{ o.arch, @tagName(o.dtype), threads });
        const l = try t.load(gpa, o, threads);
        defer l.deinit();
        const dec = l.model.decoder();
        const want = try harness.soloAll(l.be, dec, &batch_jobs, max_len, .{});
        defer harness.freeTraces(want);
        for ([_]u32{ 1, 3, 64 }) |chunk| {
            errdefer std.debug.print("chunks of {d}\n", .{chunk});
            const run = try harness.runEngine(l.be, dec, &batch_jobs, .{
                .max_num_seqs = 3,
                .max_num_batched_tokens = chunk,
                .max_model_len = max_len,
                .kv = .{ .budget = .{ .bytes = 1 << 30 } },
            }, &.{});
            defer run.deinit();
            try std.testing.expectEqual(@as(u64, 0), run.stats.preemptions);
            try harness.expectTraces(want, run.traces, dec.w.n_vocab, t.batchTol());
        }
        // A cache that holds three sequences at most preempts the others and recomputes them, in other chunks.
        const squeezed = try harness.runEngine(l.be, dec, &batch_jobs, .{
            .max_num_seqs = 3,
            .max_num_batched_tokens = 6,
            .max_model_len = max_len,
            .kv = .{ .block_size = 4, .budget = .{ .n_blocks = 10 } },
        }, &.{});
        defer squeezed.deinit();
        try std.testing.expect(squeezed.stats.preemptions > 0);
        try harness.expectTraces(want, squeezed.traces, dec.w.n_vocab, t.batchTol());
    };
}

test "requests with experts that run together give what each gives alone" {
    try batching(.cpu);
}

test "requests with experts that run together give what each gives alone (GPU)" {
    try batching(.metal);
}

test "the thread count never changes the logits of a model with experts, and SIMD on or off agree closely" {
    const configs = [_]lib.cpu.Options{
        .{ .threads = 1, .simd = false },
        .{ .threads = 3, .simd = false },
        .{ .threads = 1, .simd = true },
        .{ .threads = 4, .simd = true },
    };
    const big: Fixture = .{ .n_embd = 256, .head_dim = 64, .n_ff = 256, .n_ff_exp = 256, .n_vocab = 64, .n_expert = 6, .n_expert_used = 2 };
    for ([_]Fixture{
        withType(.{ .n_expert = 8, .n_expert_used = 3, .n_ff_exp = 32, .n_expert_shared = 1 }, .q8_0, "olmoe"),
        withType(.{ .n_expert = 8, .n_expert_used = 3, .n_ff_exp = 32 }, .q4_0, "qwen3moe"),
        withType(.{ .n_expert = 8, .n_expert_used = 3, .n_ff_exp = 32 }, .f16, "qwen3moe"),
        withType(big, .q4_k, "olmoe"),
        withType(big, .q6_k, "qwen3moe"),
    }) |cfg| {
        var logits: [configs.len][]f32 = undefined;
        var made: usize = 0;
        defer for (logits[0..made]) |x| gpa.free(x);
        for (configs) |cpu| {
            const l = try Loaded.init(gpa, cfg, cpu);
            defer l.deinit();
            var runner = try lib.engine.Runner.init(gpa, l.be, l.model.decoder(), .{ .n_ctx = 32, .max_batch = 5 });
            defer runner.deinit();
            logits[made] = try gpa.dupe(f32, try runner.eval(&prompt));
            made += 1;
        }
        errdefer std.debug.print("{s}, {s}\n", .{ cfg.arch, @tagName(cfg.dtype) });
        try std.testing.expectEqualSlices(u32, @ptrCast(logits[0]), @ptrCast(logits[1]));
        try std.testing.expectEqualSlices(u32, @ptrCast(logits[2]), @ptrCast(logits[3]));
        try ref_model.expectLogitsClose(logits[0], logits[2], 1e-4);
    }
}

/// OLMoE-1B-7B-0924-Instruct (Q4_0) against llama.cpp on the same file: the CPU run against its CPU backend, the GPU run against
/// its Metal backend (`tools/compare_generate.py MODEL --direct`, and with `--backend metal --ref-gpu`). The record is what those
/// runs print for the prompt "The capital of France is": the first and last three logits of the last token, and 32 greedy
/// tokens, the same on both. (The other half of the record, the F32 twin of a Q8_0 file, is `model_e2e.zig`'s.)
const olmoe = struct {
    const file = "olmoe-1b-7b-0924-instruct-q4_0.gguf";
    const prompt = [_]u32{ 510, 5347, 273, 6181, 310 };
    const cpu_first = [_]f32{ -7.7164, -7.7246, 2.6338 };
    const cpu_last = [_]f32{ -7.7164, -7.7164, -7.7164 };
    const gpu_first = [_]f32{ -7.7085, -7.7203, 2.7455 };
    const gpu_last = [_]f32{ -7.7085, -7.7085, -7.7085 };
    const greedy = [_]u32{
        7785, 15,  187, 187,  510,  14731, 273, 6181, 310,  14029, 15,
        187,  187, 510, 3072, 273,  6181,  310, 1475, 9963, 3041,  952,
        15,   187, 187, 510,  3565, 3448,  273, 6181, 310,  5112,
    };
};

fn olmoeReproduces(t: Target) !void {
    const dir = std.testing.environ.getAlloc(gpa, "USELESSINFER_MODELS") catch return error.SkipZigTest;
    defer gpa.free(dir);
    const path = try std.fs.path.join(gpa, &.{ dir, olmoe.file });
    defer gpa.free(path);
    var file = lib.gguf.File.open(gpa, std.testing.io, path) catch return error.SkipZigTest;
    defer file.close(std.testing.io);
    const be = try t.open(gpa, 8);
    defer be.deinit();
    var diag: lib.diag.Diag = .{};
    var model = try lib.model.Model.load(gpa, be, &file, &diag);
    defer model.deinit();
    var runner = try lib.engine.Runner.init(gpa, be, model.decoder(), .{ .n_ctx = 64 });
    defer runner.deinit();

    // Both sides round the activations to Q8_0 on the CPU, in another order of float sums, which moves a logit by a few
    // hundredths; the GPU keeps them in f32, as llama.cpp's does, and agrees to 1e-4.
    const tol: f32 = if (t == .cpu) 0.05 else 0.01;
    var logits = try runner.eval(&olmoe.prompt);
    const n = logits.len;
    for (if (t == .cpu) olmoe.cpu_first else olmoe.gpu_first, logits[0..3]) |want, got| try std.testing.expectApproxEqAbs(want, got, tol);
    for (if (t == .cpu) olmoe.cpu_last else olmoe.gpu_last, logits[n - 3 ..]) |want, got| try std.testing.expectApproxEqAbs(want, got, tol);

    // The greedy tokens agree until a near tie (docs/plans/initiative.md section 7). The scalar kernels of the CPU are slow
    // in a Debug build, so it checks fewer tokens there.
    const n_greedy: usize = if (t == .cpu and builtin.mode == .Debug) 3 else olmoe.greedy.len;
    for (olmoe.greedy[0..n_greedy], 0..) |want, i| {
        const got = lib.engine.sampler.argmax(logits);
        if (got != want) {
            errdefer std.debug.print("OLMoE token {d}: llama.cpp chose {d} ({d}), we chose {d} ({d})\n", .{ i, want, logits[want], got, logits[got] });
            try std.testing.expect(logits[want] <= logits[got] and logits[got] - logits[want] < 1e-2);
            break;
        }
        if (i + 1 < n_greedy) logits = try runner.eval(&.{got});
    }
}

test "OLMoE reproduces llama.cpp" {
    try olmoeReproduces(.cpu);
}

test "OLMoE reproduces llama.cpp (GPU)" {
    try olmoeReproduces(.metal);
}

/// Drafts with experts: the tokens of a draft go through the experts their own scores choose, so a confirmed token has the
/// logits it would have alone, and one that is not confirmed leaves nothing behind (on the CPU bit for bit).
fn speculation(t: Target) !void {
    const models = [_]Fixture{
        .{ .arch = "olmoe", .dtype = .q8_0, .head_dim = 32, .n_expert = 8, .n_expert_used = 2, .n_ff_exp = 32 },
        .{ .arch = "qwen3moe", .dtype = .f32, .head_dim = 32, .n_layer = 3, .n_dense_leading = 1, .n_expert = 6, .n_expert_used = 3, .n_ff_exp = 32, .n_expert_shared = 1 },
    };
    const jobs = [_]Job{
        .{ .prompt = &.{ 3, 17, 5, 5, 39, 0, 12, 8, 21, 30 }, .params = .{ .max_tokens = 14 } },
        .{ .prompt = &.{ 30, 2, 11, 1, 1, 7 }, .params = .{ .max_tokens = 16, .sampling = .{ .temp = 0.9, .top_k = 8, .seed = 7 } } },
        .{ .prompt = &.{ 1, 4, 9, 16, 25, 36, 2, 8, 13 }, .params = .{ .max_tokens = 12 } },
        .{ .prompt = &.{ 6, 6, 6 }, .params = .{ .max_tokens = 18 } },
    };
    const max_len = 40;
    var accepted: u64 = 0;
    for (models) |o| for (t.threadCounts()) |threads| {
        errdefer std.debug.print("{s}, {s}, {d} threads\n", .{ o.arch, @tagName(o.dtype), threads });
        const l = try t.load(gpa, o, threads);
        defer l.deinit();
        const dec = l.model.decoder();
        const want = try harness.soloAll(l.be, dec, &jobs, max_len, .{});
        defer harness.freeTraces(want);
        for ([_]Script.Mode{ .right, .mixed }) |mode| for ([_]u32{ 3, 64 }) |chunk| {
            var script = Script.init(&jobs, want, dec.w.n_vocab, chunk, mode);
            const run = try harness.runEngine(l.be, dec, &jobs, .{
                .max_num_seqs = 3,
                .max_num_batched_tokens = chunk,
                .max_model_len = max_len,
                .kv = .{ .block_size = 4, .budget = .{ .n_blocks = 40 } },
                .spec = .{ .max_draft = 6, .source = script.source() },
            }, &.{});
            defer run.deinit();
            try harness.expectTraces(want, run.traces, dec.w.n_vocab, t.batchTol());
            accepted += run.stats.draft_accepted;
        };
    };
    try std.testing.expect(accepted > 0);
}

test "requests with experts that carry drafts give what each gives alone" {
    try speculation(.cpu);
}

test "requests with experts that carry drafts give what each gives alone (GPU)" {
    try speculation(.metal);
}
