//! uselessinfer: a Zig LLM inference engine (library entry point).
//! Design and roadmap: docs/plans/initiative.md.
const std = @import("std");

/// Build-time switches (-Dmetal, -Dsimd, -Dcuda).
pub const build_options = @import("build_options");

pub const version = "0.0.0";

test {
    std.testing.refAllDecls(@This());
}

test "build options are available" {
    try std.testing.expect(version.len > 0);
    _ = build_options.simd;
    _ = build_options.metal;
}
