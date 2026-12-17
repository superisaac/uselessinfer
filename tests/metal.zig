//! The Metal backend: the conformance suite, and the model and the engine running on it. Every test skips on a machine
//! without a GPU and in a build without `-Dmetal`.
const std = @import("std");
const ui = @import("uselessinfer");
const conformance = @import("conformance.zig");

const gpa = std.testing.allocator;

/// A Metal backend, or null where there is none.
fn open(opts: ui.metal.Options) !?ui.backend.Backend {
    return ui.metal.create(gpa, opts) catch |err| switch (err) {
        error.Unsupported => null,
        else => err,
    };
}

fn conform(opts: ui.metal.Options) !void {
    const be = try open(opts) orelse return error.SkipZigTest;
    defer be.deinit();
    // The GPU multiplies f32 activations with dequantized weights: the oracle must not round the activations to Q8.
    try conformance.runWith(gpa, be, .{
        .quantize_acts = false,
        .ops = .initMany(&.{ .get_rows, .rmsnorm, .rope, .kv_write, .attention, .act_mul, .add, .matmul }),
        // Only with matrix units is there a prefill kernel for attention.
        .prefill_attention = opts.simdgroup_matrix != false,
    });
}

test "metal backend conformance" {
    try conform(.{});
}

// What a GPU without matrix units runs: every product on the vector kernel.
test "metal backend conformance without matrix units" {
    try conform(.{ .simdgroup_matrix = false });
}
