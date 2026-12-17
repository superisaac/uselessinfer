//! Qwen3-MoE: half-split rope, a normalization of every head's query and key, and a router over 128 experts of which
//! each token uses 8, with the selected weights renormalized.
const Arch = @import("../arch.zig").Arch;

pub const arch: Arch = .{
    .name = "qwen3moe",
    .rope = .neox,
    .qk_norm = .per_head,
    .moe = .{ .norm_topk = true },
};
