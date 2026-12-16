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
        const l = try gpa.create(Loaded);
        errdefer gpa.destroy(l);
        l.bytes = try lib.model.fixture.tinyLlama(gpa, opts);
        errdefer gpa.free(l.bytes);
        l.file = try lib.gguf.File.parse(gpa, l.bytes);
        errdefer l.file.close(std.testing.io);
        l.be = try lib.cpu.create(gpa);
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
        // The engine keeps K and V in f16; everything else agrees to rounding.
        try expectLogitsClose(want, got, 5e-3);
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
        try expectLogitsClose(want, got, 5e-3);
    }
}

// Values recorded from llama.cpp (llama-eval-callback and llama-completion --temp 0) on an F32
// copy of the model, which has exactly the same weights but no activation quantization.
const smollm2 = struct {
    const file = "SmolLM2-135M-Instruct-Q8_0.gguf";
    const prompt = [_]u32{ 504, 3575, 282, 4649, 314 }; // "The capital of France is"
    const first_logits = [_]f32{ 2.3277, -11.8359, -8.5990 };
    const last_logits = [_]f32{ -9.0373, -1.1010, -10.6157 };
    const greedy = [_]u32{
        7042, 30,  7042, 314,  260,  3995, 2240, 281, 4649,  284,  260,
        3575, 282, 260,  3432, 6151, 282,  6151, 426, 13885, 5628, 30,
        657,  314, 3807, 281,  260,  5761, 599,  282, 260,   1798,
    };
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
    for (smollm2.first_logits, logits[0..3]) |want, got| try std.testing.expectApproxEqAbs(want, got, 1e-2);
    for (smollm2.last_logits, logits[n - 3 ..]) |want, got| try std.testing.expectApproxEqAbs(want, got, 1e-2);

    // The scalar kernels are slow in Debug builds, so check fewer tokens there.
    const n_greedy = if (builtin.mode == .Debug) 4 else smollm2.greedy.len;
    for (smollm2.greedy[0..n_greedy], 0..) |want, i| {
        const got = lib.engine.sampler.argmax(logits);
        try std.testing.expectEqual(want, got);
        if (i + 1 < n_greedy) logits = try runner.eval(&.{got});
    }
}
