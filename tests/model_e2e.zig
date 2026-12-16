//! End-to-end checks of the model stack on the CPU backend: the decoder and runner against a naive
//! reference on generated tiny models of every weight type, and (when model files are available)
//! against values recorded from llama.cpp.
const std = @import("std");
const builtin = @import("builtin");
const lib = @import("uselessinfer");
const ref_model = @import("ref_model.zig");

const gpa = std.testing.allocator;
const Fixture = lib.model.fixture.Options;

/// Everything a loaded model needs to stay alive, in one place.
const Loaded = struct {
    bytes: []u8,
    file: lib.gguf.File,
    be: lib.backend.Backend,
    model: lib.model.Model,

    fn init(opts: Fixture) !*Loaded {
        return initWith(opts, .{});
    }

    fn initWith(opts: Fixture, cpu: lib.cpu.Options) !*Loaded {
        const l = try gpa.create(Loaded);
        errdefer gpa.destroy(l);
        l.bytes = try lib.model.fixture.tinyLlama(gpa, opts);
        errdefer gpa.free(l.bytes);
        l.file = try lib.gguf.File.parse(gpa, l.bytes);
        errdefer l.file.close(std.testing.io);
        l.be = try lib.cpu.createWith(gpa, std.testing.io, cpu);
        errdefer l.be.deinit();
        var diag: lib.diag.Diag = .{};
        l.model = lib.model.Model.load(gpa, l.be, &l.file, &diag) catch |err| {
            std.debug.print("load failed: {s}\n", .{diag.text()});
            return err;
        };
        return l;
    }

    fn deinit(l: *Loaded) void {
        l.model.deinit();
        l.be.deinit();
        l.file.close(std.testing.io);
        gpa.free(l.bytes);
        gpa.destroy(l);
    }
};

fn expectLogitsClose(want: []const f32, got: []const f32, tol: f32) !void {
    try std.testing.expectEqual(want.len, got.len);
    var scale: f32 = 1;
    for (want) |x| scale = @max(scale, @abs(x));
    for (want, got, 0..) |a, b, i| {
        if (@abs(a - b) > tol * scale) {
            std.debug.print("logit {d}: want {d}, got {d} (scale {d})\n", .{ i, a, b, scale });
            return error.TestExpectedApproxEqAbs;
        }
    }
}

const tokens = [_]u32{ 3, 17, 5, 5, 39, 0, 12, 8, 21, 30, 2, 11, 1 };

test "decoder matches the reference on every weight type" {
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
        const l = try Loaded.init(cfg);
        defer l.deinit();
        var runner = try lib.engine.Runner.init(gpa, l.be, l.model.decoder(), .{ .n_ctx = 32, .max_batch = 5 });
        defer runner.deinit();
        const got = try runner.eval(&tokens);
        const want = try ref_model.lastLogits(gpa, &l.file, &tokens);
        defer gpa.free(want);
        // The oracle rounds K and V to f16 like the engine's cache and quantizes activations like its integer
        // kernels; what is left is the order of the float sums (1e-4 of the largest logit in practice).
        try expectLogitsClose(want, got, 1e-3);
    }
}

test "attention shapes: multi-head, multi-query, partial rotary, large rope base" {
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
        const l = try Loaded.init(c);
        defer l.deinit();
        var runner = try lib.engine.Runner.init(gpa, l.be, l.model.decoder(), .{ .n_ctx = 16 });
        defer runner.deinit();
        const got = try runner.eval(&tokens);
        const want = try ref_model.lastLogits(gpa, &l.file, &tokens);
        defer gpa.free(want);
        try expectLogitsClose(want, got, 1e-3);
    }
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
            const l = try Loaded.initWith(cfg, cpu);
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
const smollm2 = struct {
    const file = "SmolLM2-135M-Instruct-Q8_0.gguf";
    const prompt = [_]u32{ 504, 3575, 282, 4649, 314 }; // "The capital of France is"
    const first_logits = [_]f32{ 2.5098, -11.5182, -8.2801 };
    const last_logits = [_]f32{ -8.5022, -1.0440, -10.4661 };
    const greedy = [_]u32{
        7042, 30,  7042,  314,   260,   3995, 2240, 281,  4649, 284,   260,
        1796, 768, 35488, 2240,  281,   260,  3284, 4353, 30,   7042,  314,
        1343, 327, 624,   13329, 22387, 715,  347,  260,  414,  46682,
    };
    /// The first token where our greedy choice differs from llama.cpp's (index 11: 3575 vs 1796).
    const first_divergence = 11;
};

test "SmolLM2 reproduces llama.cpp" {
    const dir = std.testing.environ.getAlloc(gpa, "USELESSINFER_MODELS") catch return error.SkipZigTest;
    defer gpa.free(dir);
    const path = try std.fs.path.join(gpa, &.{ dir, smollm2.file });
    defer gpa.free(path);
    var file = lib.gguf.File.open(gpa, std.testing.io, path) catch return error.SkipZigTest;
    defer file.close(std.testing.io);
    const be = try lib.cpu.create(gpa);
    defer be.deinit();
    var diag: lib.diag.Diag = .{};
    var model = try lib.model.Model.load(gpa, be, &file, &diag);
    defer model.deinit();
    var runner = try lib.engine.Runner.init(gpa, be, model.decoder(), .{ .n_ctx = 64 });
    defer runner.deinit();

    var logits = try runner.eval(&smollm2.prompt);
    const n = logits.len;
    for (smollm2.first_logits, logits[0..3]) |want, got| try std.testing.expectApproxEqAbs(want, got, 0.5);
    for (smollm2.last_logits, logits[n - 3 ..]) |want, got| try std.testing.expectApproxEqAbs(want, got, 0.5);

    // The scalar kernels are slow in Debug builds, so check fewer tokens there.
    const n_greedy = if (builtin.mode == .Debug) 4 else smollm2.first_divergence + 1;
    for (smollm2.greedy[0..n_greedy], 0..) |want, i| {
        const got = lib.engine.sampler.argmax(logits);
        if (i < smollm2.first_divergence) {
            try std.testing.expectEqual(want, got);
        } else {
            // At the divergence both tokens are still near each other: the gap is below 1e-2.
            try std.testing.expect(logits[want] <= logits[got]);
            try std.testing.expect(logits[got] - logits[want] < 1e-2);
        }
        if (i + 1 < n_greedy) logits = try runner.eval(&.{got});
    }
}
