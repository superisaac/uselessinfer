//! OLMoE: llama's block with half-split rope, a normalization over the whole query and key projection outputs, and a
//! feed-forward block that is a router over 64 experts of which each token uses 8, weighted by the softmax as it is.
const Arch = @import("../arch.zig").Arch;

pub const arch: Arch = .{
    .name = "olmoe",
    .rope = .neox,
    .qk_norm = .full_width,
    .moe = .{ .norm_topk = false },
};
