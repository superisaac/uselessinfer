//! Root of the integration tests (conformance and end-to-end), built against the library module.
test {
    _ = @import("ref_ops.zig");
    _ = @import("conformance.zig");
    _ = @import("conformance_cpu.zig");
    _ = @import("model_e2e.zig");
    _ = @import("model_moe.zig");
    _ = @import("engine_e2e.zig");
    _ = @import("engine_hybrid.zig");
    _ = @import("engine_prefix.zig");
    _ = @import("engine_spec.zig");
    _ = @import("server_e2e.zig");
    _ = @import("chat_models.zig");
    _ = @import("metal.zig");
}
