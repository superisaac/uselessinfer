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
        return .{ .hp = hp, .arch = a, .weights = try Weights.load(gpa, be, f, hp, diag) };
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
