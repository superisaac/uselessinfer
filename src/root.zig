//! uselessinfer: a Zig LLM inference engine (library entry point).
//! Design and roadmap: docs/plans/initiative.md.
const std = @import("std");

/// Build-time switches (-Dmetal, -Dsimd, -Dcuda).
pub const build_options = @import("build_options");

pub const version = "0.0.0";

pub const dtype = @import("core/dtype.zig");
pub const tensor = @import("core/tensor.zig");
pub const quant = @import("quant/formats.zig");
pub const gguf = @import("gguf/gguf.zig");
pub const tokenizer = @import("tokenizer/tokenizer.zig");
pub const backend = @import("backend/backend.zig");
pub const cpu = @import("backend/cpu/cpu.zig");
/// The Metal backend; a stub that cannot be created in a build without `-Dmetal`.
pub const metal = @import("backend/metal/select.zig").impl;
pub const fallback = @import("backend/fallback.zig");
pub const choose = @import("backend/choose.zig");
pub const diag = @import("core/diag.zig");
pub const model = @import("model/model.zig");
pub const kv = @import("kv/kv.zig");
pub const engine = @import("engine/engine.zig");
pub const server = @import("server/server.zig");

test {
    std.testing.refAllDecls(@This());
}

test "build options are available" {
    try std.testing.expect(version.len > 0);
    _ = build_options.simd;
    _ = build_options.metal;
}
