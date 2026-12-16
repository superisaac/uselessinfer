//! llama and its relatives with the same tensor set (SmolLM2, Llama 2/3, Mistral): rmsnorm,
//! grouped-query attention with adjacent-pair rope, SwiGLU feed-forward.
const Arch = @import("../arch.zig").Arch;

pub const arch: Arch = .{
    .name = "llama",
    .rope = .norm,
};
