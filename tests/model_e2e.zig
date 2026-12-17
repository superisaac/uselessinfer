//! End-to-end checks of the model stack on the CPU and on the GPU: the decoder and runner against a naive
//! reference on generated tiny models of every weight type, and (when model files are available)
//! against values recorded from llama.cpp.
const std = @import("std");
const builtin = @import("builtin");
const lib = @import("uselessinfer");
const ref_model = @import("ref_model.zig");
const harness = @import("engine_harness.zig");
const Target = @import("target.zig").Target;

const gpa = std.testing.allocator;
const Fixture = lib.model.fixture.Options;

const Loaded = lib.model.fixture.Loaded;
const expectLogitsClose = ref_model.expectLogitsClose;

const tokens = [_]u32{ 3, 17, 5, 5, 39, 0, 12, 8, 21, 30, 2, 11, 1 };

fn weightTypes(t: Target) !void {
    const big: Fixture = .{ .n_embd = 256, .head_dim = 64, .n_ff = 256, .n_vocab = 64 }; // rows of 256 for q6_k
    const configs = [_]Fixture{
        .{ .dtype = .f32 },
        .{ .dtype = .f16, .untied = true },
        .{ .dtype = .bf16 },
        .{ .dtype = .q8_0 },
        .{ .dtype = .q4_0, .untied = true },
        .{ .n_embd = big.n_embd, .head_dim = big.head_dim, .n_ff = big.n_ff, .n_vocab = big.n_vocab, .dtype = .q4_k },
        .{ .n_embd = big.n_embd, .head_dim = big.head_dim, .n_ff = big.n_ff, .n_vocab = big.n_vocab, .dtype = .q5_k },
        .{ .n_embd = big.n_embd, .head_dim = big.head_dim, .n_ff = big.n_ff, .n_vocab = big.n_vocab, .dtype = .q6_k },
    };
    for (configs) |cfg| {
        const l = try t.load(gpa, cfg, 1);
        defer l.deinit();
        var runner = try lib.engine.Runner.init(gpa, l.be, l.model.decoder(), .{ .n_ctx = 32, .max_batch = 5 });
        defer runner.deinit();
        const got = try runner.eval(&tokens);
        const want = try ref_model.lastLogitsWith(gpa, &l.file, &tokens, .{ .quantize_acts = t.quantizeActs() });
        defer gpa.free(want);
        // The oracle rounds K and V to f16 like the engine's cache and, on the CPU, quantizes activations like its integer
        // kernels; what is left is the order of the float sums (1e-4 of the largest logit in practice).
        try expectLogitsClose(want, got, t.oracleTol());
    }
}

test "decoder matches the reference on every weight type" {
    try weightTypes(.cpu);
}

test "decoder matches the reference on every weight type (GPU)" {
    try weightTypes(.metal);
}

fn attentionShapes(t: Target) !void {
    const configs = [_]Fixture{
        .{ .n_head = 4, .n_head_kv = 4 },
        .{ .n_head = 6, .n_head_kv = 1, .head_dim = 16 },
        .{ .rope_dims = 16, .head_dim = 32 },
        .{ .rope_base = 500000, .n_layer = 3, .seed = 9 },
        .{ .rope_linear_factor = 4, .rope_dims = 16, .head_dim = 32 },
    };
    for (configs) |cfg| {
        var c = cfg;
        c.dtype = .q8_0;
        const l = try t.load(gpa, c, 1);
        defer l.deinit();
        var runner = try lib.engine.Runner.init(gpa, l.be, l.model.decoder(), .{ .n_ctx = 16 });
        defer runner.deinit();
        const got = try runner.eval(&tokens);
        const want = try ref_model.lastLogitsWith(gpa, &l.file, &tokens, .{ .quantize_acts = t.quantizeActs() });
        defer gpa.free(want);
        try expectLogitsClose(want, got, t.oracleTol());
    }
}

test "attention shapes: multi-head, multi-query, partial rotary, large rope base" {
    try attentionShapes(.cpu);
}

test "attention shapes: multi-head, multi-query, partial rotary, large rope base (GPU)" {
    try attentionShapes(.metal);
}

/// A prompt evaluated in chunks of any size gives the logits of the whole prompt in one step: the chunks differ in how the
/// tokens are grouped (on the GPU, in which kernel multiplies them), not in what is computed.
fn chunkedPrompt(t: Target) !void {
    const long = [_]u32{ 3, 17, 5, 5, 39, 0, 12, 8, 21, 30, 2, 11, 1, 4, 9, 16, 25, 36, 2, 8, 13, 22, 31, 7, 5, 1, 2, 3, 4, 6, 38 };
    for ([_]lib.dtype.DType{ .q8_0, .f32 }) |dtype| {
        const l = try t.load(gpa, .{ .dtype = dtype, .n_ctx = 64 }, 1);
        defer l.deinit();
        var whole = try lib.engine.Runner.init(gpa, l.be, l.model.decoder(), .{ .n_ctx = 64, .max_batch = 64 });
        defer whole.deinit();
        const want = try gpa.dupe(f32, try whole.eval(&long));
        defer gpa.free(want);
        for ([_]u32{ 1, 5, 8, 9, 16, 31 }) |chunk| {
            var r = try lib.engine.Runner.init(gpa, l.be, l.model.decoder(), .{ .n_ctx = 64, .max_batch = chunk });
            defer r.deinit();
            errdefer std.debug.print("{s}, chunks of {d}\n", .{ @tagName(dtype), chunk });
            try harness.expectLogits(want, try r.eval(&long), want.len, t.batchTol());
        }
    }
}

test "a prompt in chunks gives the logits of the prompt in one step" {
    try chunkedPrompt(.cpu);
}

test "a prompt in chunks gives the logits of the prompt in one step (GPU)" {
    try chunkedPrompt(.metal);
}

test "the thread count never changes the logits, and SIMD on or off agree closely" {
    // Within one setting of `simd` the logits are bit-identical for any number of threads: every op gives each
    // output element the same arithmetic wherever it runs. Vectors and scalars differ in the rounding of the ops
    // that sum floats or call `exp`, so across the two settings the logits only agree to rounding.
    const configs = [_]lib.cpu.Options{
        .{ .threads = 1, .simd = false },
        .{ .threads = 3, .simd = false },
        .{ .threads = 1, .simd = true },
        .{ .threads = 4, .simd = true },
    };
    const k_dims: Fixture = .{ .n_embd = 256, .head_dim = 64, .n_ff = 256, .n_vocab = 64 };
    for ([_]Fixture{
        .{ .dtype = .q8_0 },
        .{ .dtype = .q4_0, .untied = true },
        .{ .dtype = .f16 },
        .{ .n_embd = k_dims.n_embd, .head_dim = k_dims.head_dim, .n_ff = k_dims.n_ff, .n_vocab = k_dims.n_vocab, .dtype = .q4_k },
        .{ .n_embd = k_dims.n_embd, .head_dim = k_dims.head_dim, .n_ff = k_dims.n_ff, .n_vocab = k_dims.n_vocab, .dtype = .q5_k },
        .{ .n_embd = k_dims.n_embd, .head_dim = k_dims.head_dim, .n_ff = k_dims.n_ff, .n_vocab = k_dims.n_vocab, .dtype = .q6_k },
    }) |cfg| {
        var logits: [configs.len][]f32 = undefined;
        var made: usize = 0;
        defer for (logits[0..made]) |x| gpa.free(x);
        for (configs) |cpu| {
            const l = try Loaded.init(gpa, cfg, cpu);
            defer l.deinit();
            var runner = try lib.engine.Runner.init(gpa, l.be, l.model.decoder(), .{ .n_ctx = 32, .max_batch = 5 });
            defer runner.deinit();
            logits[made] = try gpa.dupe(f32, try runner.eval(&tokens));
            made += 1;
        }
        try std.testing.expectEqualSlices(u32, @ptrCast(logits[0]), @ptrCast(logits[1]));
        try std.testing.expectEqualSlices(u32, @ptrCast(logits[2]), @ptrCast(logits[3]));
        try expectLogitsClose(logits[0], logits[2], 1e-4);
    }
}

// Values recorded from llama.cpp (llama-eval-callback and llama-completion --temp 0) on the Q8_0 model itself,
// which quantizes activations as our integer kernels do. The per-op arithmetic differs (SIMD sums, flash
// attention, exp), and after 30 layers those rounding differences amplify to a few tenths in the logits; per
// the numerical acceptance in docs/plans/initiative.md section 7, greedy tokens must agree until a near-tie
// divergence whose two candidate logits differ by less than 1e-2.
pub const smollm2 = struct {
    pub const file = "SmolLM2-135M-Instruct-Q8_0.gguf";
    pub const prompt = [_]u32{ 504, 3575, 282, 4649, 314 }; // "The capital of France is"
    pub const first_logits = [_]f32{ 2.5098, -11.5182, -8.2801 };
    pub const last_logits = [_]f32{ -8.5022, -1.0440, -10.4661 };
    pub const greedy = [_]u32{
        7042, 30,  7042,  314,   260,   3995, 2240, 281,  4649, 284,   260,
        1796, 768, 35488, 2240,  281,   260,  3284, 4353, 30,   7042,  314,
        1343, 327, 624,   13329, 22387, 715,  347,  260,  414,  46682,
    };
    /// The first token where our greedy choice differs from llama.cpp's (index 11: 3575 vs 1796).
    pub const first_divergence = 11;

    // The same from llama.cpp on an F32 twin of the model (`llama-quantize --allow-requantize MODEL TWIN F32`, an exact
    // dequantization): the same weights, and no activation quantization, which is what a GPU that keeps activations in f32
    // computes. The two paths differ by that noise (a few tenths in a logit, and the token at index 11, where the exact
    // computation prefers 3575 by 0.16), so each has its own record. llama.cpp's own GPU backend on the Q8_0 file agrees with
    // this one to 6e-3 and gives the same 32 tokens; our Metal backend agrees to 2e-3.
    pub const exact_first_logits = [_]f32{ 2.3277, -11.8359, -8.599 };
    pub const exact_last_logits = [_]f32{ -9.0373, -1.101, -10.6157 };
    pub const exact_greedy = [_]u32{
        7042, 30,  7042, 314,  260,  3995, 2240, 281, 4649,  284,  260,
        3575, 282, 260,  3432, 6151, 282,  6151, 426, 13885, 5628, 30,
        657,  314, 3807, 281,  260,  5761, 599,  282, 260,   1798,
    };

    /// The record of the logits a target must reproduce, and its tolerance.
    pub fn firstLogits(t: Target) [3]f32 {
        return if (t == .cpu) first_logits else exact_first_logits;
    }
    pub fn lastLogits(t: Target) [3]f32 {
        return if (t == .cpu) last_logits else exact_last_logits;
    }
    pub fn logitTol(t: Target) f32 {
        return if (t == .cpu) 0.5 else 0.02;
    }

    /// The greedy tokens a target must reproduce, and how many of them have to agree exactly: the CPU leaves llama.cpp's at
    /// a near tie (index `first_divergence`), the GPU follows the exact computation to the end of the record.
    pub fn greedyFor(t: Target) []const u32 {
        return if (t == .cpu) &greedy else &exact_greedy;
    }
    pub fn agreeing(t: Target) usize {
        return if (t == .cpu) first_divergence else exact_greedy.len;
    }
};

fn smollm2Reproduces(t: Target) !void {
    const dir = std.testing.environ.getAlloc(gpa, "USELESSINFER_MODELS") catch return error.SkipZigTest;
    defer gpa.free(dir);
    const path = try std.fs.path.join(gpa, &.{ dir, smollm2.file });
    defer gpa.free(path);
    var file = lib.gguf.File.open(gpa, std.testing.io, path) catch return error.SkipZigTest;
    defer file.close(std.testing.io);
    const be = try t.open(gpa, 4);
    defer be.deinit();
    var diag: lib.diag.Diag = .{};
    var model = try lib.model.Model.load(gpa, be, &file, &diag);
    defer model.deinit();
    var runner = try lib.engine.Runner.init(gpa, be, model.decoder(), .{ .n_ctx = 64 });
    defer runner.deinit();

    var logits = try runner.eval(&smollm2.prompt);
    const n = logits.len;
    for (smollm2.firstLogits(t), logits[0..3]) |want, got| try std.testing.expectApproxEqAbs(want, got, smollm2.logitTol(t));
    for (smollm2.lastLogits(t), logits[n - 3 ..]) |want, got| try std.testing.expectApproxEqAbs(want, got, smollm2.logitTol(t));

    // The scalar kernels of the CPU are slow in Debug builds, so check fewer tokens there. (The CPU checks the near tie where
    // it leaves llama.cpp's too, hence one token more.)
    const n_greedy: usize = if (t == .cpu and builtin.mode == .Debug) 4 else if (t == .cpu) smollm2.first_divergence + 1 else smollm2.agreeing(t);
    for (smollm2.greedyFor(t)[0..n_greedy], 0..) |want, i| {
        const got = lib.engine.sampler.argmax(logits);
        if (i < smollm2.agreeing(t)) {
            try std.testing.expectEqual(want, got);
        } else {
            // At the divergence both tokens are still near each other: the gap is below 1e-2.
            try std.testing.expect(logits[want] <= logits[got]);
            try std.testing.expect(logits[got] - logits[want] < 1e-2);
        }
        if (i + 1 < n_greedy) logits = try runner.eval(&.{got});
    }
}

test "SmolLM2 reproduces llama.cpp" {
    try smollm2Reproduces(.cpu);
}

test "SmolLM2 reproduces llama.cpp (GPU)" {
    try smollm2Reproduces(.metal);
}
