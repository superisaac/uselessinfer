//! llama and its relatives with the same tensor set (SmolLM2, Llama 2/3, Mistral): rmsnorm,
//! grouped-query attention with adjacent-pair rope, SwiGLU feed-forward. With `llama.expert_count` in the file it is
//! Mixtral: the same block with a router and experts, whose selected weights are renormalized.
const Arch = @import("../arch.zig").Arch;

pub const arch: Arch = .{
    .name = "llama",
    .rope = .norm,
    .moe = .{ .norm_topk = true, .required = false },
};
