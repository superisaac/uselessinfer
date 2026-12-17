//! A loaded model: hyperparameters, architecture declaration and weights.
const std = @import("std");
const Allocator = std.mem.Allocator;
const gguf = @import("../gguf/gguf.zig");
const backend = @import("../backend/backend.zig");
const Diag = @import("../core/diag.zig").Diag;

pub const arch = @import("arch.zig");
pub const decoder = @import("decoder.zig");
pub const fixture = @import("fixture.zig");
pub const hparams = @import("hparams.zig");
pub const weights = @import("weights.zig");

pub const Arch = arch.Arch;
pub const Decoder = decoder.Decoder;
pub const HParams = hparams.HParams;
pub const Weights = weights.Weights;

pub const Error = error{UnsupportedArch} || hparams.Error || weights.Error;

/// The file's experts against what its architecture declares: experts under an architecture that has none are refused, and
/// so is a file without experts under one that is made of them.
fn checkExperts(a: *const Arch, hp: HParams, diag: *Diag) Error!void {
    if (hp.n_expert > 0 and a.moe == null)
        return diag.fail(error.UnsupportedArch, "architecture '{s}' has no expert layers, but the file has {s}.expert_count = {d}", .{ a.name, a.name, hp.n_expert });
    if (hp.n_expert == 0) if (a.moe) |m| if (m.required)
        return diag.fail(error.MissingKey, "GGUF key '{s}.expert_count' is missing (or zero)", .{a.name});
}

pub const Model = struct {
    hp: HParams,
    arch: *const Arch,
    weights: Weights,

    /// `f` must outlive the model. On failure `diag` explains what is wrong with the file.
    pub fn load(gpa: Allocator, be: backend.Backend, f: *const gguf.File, diag: *Diag) Error!Model {
        const name = f.getString("general.architecture") orelse
            return diag.fail(error.MissingKey, "GGUF key 'general.architecture' is missing", .{});
        const a = arch.find(name) orelse
            return diag.fail(error.UnsupportedArch, "architecture '{s}' is not supported", .{name});
        const hp = try HParams.fromGguf(f, name, diag);
        try checkExperts(a, hp, diag);
        return .{ .hp = hp, .arch = a, .weights = try Weights.load(gpa, be, f, hp, a, diag) };
    }

    pub fn deinit(m: *Model) void {
        m.weights.deinit();
    }

    /// The forward-pass recorder; it points into the model, which must not move while it is used.
    pub fn decoder(m: *const Model) Decoder {
        return .{ .hp = m.hp, .arch = m.arch, .w = &m.weights };
    }

    pub fn nVocab(m: *const Model) u32 {
        return m.weights.n_vocab;
    }
};

test {
    _ = arch;
    _ = decoder;
    _ = fixture;
    _ = hparams;
    _ = weights;
}

test "load reports unsupported architectures" {
    var w = try gguf.Writer.init(std.testing.allocator, 32);
    defer w.deinit();
    try w.addString("general.architecture", "mamba");
    const bytes = try w.finish();
    defer std.testing.allocator.free(bytes);
    var f = try gguf.File.parse(std.testing.allocator, bytes);
    defer f.close(std.testing.io);
    const be = try @import("../backend/cpu/cpu.zig").create(std.testing.allocator);
    defer be.deinit();
    var diag: Diag = .{};
    try std.testing.expectError(error.UnsupportedArch, Model.load(std.testing.allocator, be, &f, &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag.text(), "mamba") != null);
}

test "corrupted headers load cleanly or fail with an error, never crash or leak" {
    const gpa = std.testing.allocator;
    const bytes = try fixture.tinyLlama(gpa, .{ .dtype = .q8_0, .n_layer = 1 });
    defer gpa.free(bytes);
    var header_len: usize = undefined;
    {
        var f = try gguf.File.parse(gpa, bytes);
        defer f.close(std.testing.io);
        header_len = @intCast(f.data_offset);
    }
    const work = try gpa.dupe(u8, bytes);
    defer gpa.free(work);
    const be = try @import("../backend/cpu/cpu.zig").create(gpa);
    defer be.deinit();
    var prng = std.Random.DefaultPrng.init(1234);
    const rng = prng.random();
    var loaded: usize = 0;
    for (0..3000) |_| {
        @memcpy(work, bytes);
        for (0..1 + rng.uintLessThan(usize, 4)) |_| work[rng.uintLessThan(usize, header_len)] = rng.int(u8);
        var f = gguf.File.parse(gpa, work) catch continue;
        defer f.close(std.testing.io);
        var diag: Diag = .{};
        var m = Model.load(gpa, be, &f, &diag) catch continue;
        m.deinit();
        loaded += 1;
    }
    // Many corruptions hit names, values or padding that do not matter.
    try std.testing.expect(loaded > 100);
}

test "experts need an architecture that declares them, and such an architecture needs experts" {
    const gpa = std.testing.allocator;
    var diag: Diag = .{};
    const be = try @import("../backend/cpu/cpu.zig").create(gpa);
    defer be.deinit();

    // A llama file with experts is a Mixtral and loads; an OLMoE file without any is refused, naming the key.
    const mixtral = try fixture.tinyLlama(gpa, .{ .dtype = .q8_0, .n_expert = 4, .n_expert_used = 2 });
    defer gpa.free(mixtral);
    var f = try gguf.File.parse(gpa, mixtral);
    defer f.close(std.testing.io);
    var m = try Model.load(gpa, be, &f, &diag);
    defer m.deinit();
    try std.testing.expectEqual(@as(u32, 4), m.hp.n_expert);
    try std.testing.expect(m.decoder().w.layers[0].ffn == .moe);

    const dense_olmoe = try fixture.tinyLlama(gpa, .{ .arch = "olmoe", .dtype = .q8_0 });
    defer gpa.free(dense_olmoe);
    var g = try gguf.File.parse(gpa, dense_olmoe);
    defer g.close(std.testing.io);
    try std.testing.expectError(error.MissingKey, Model.load(gpa, be, &g, &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag.text(), "olmoe.expert_count") != null);

    // No architecture of the registry is without experts, so the refusal is checked against one that is.
    const plain: Arch = .{ .name = "plain", .rope = .norm };
    try checkExperts(&plain, try HParams.fromGguf(&g, "olmoe", &diag), &diag);
    try std.testing.expectError(error.UnsupportedArch, checkExperts(&plain, m.hp, &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag.text(), "plain") != null);
    try std.testing.expect(std.mem.indexOf(u8, diag.text(), "expert_count = 4") != null);
}
