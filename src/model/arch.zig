//! The Arch seam. An architecture is a declaration of how it differs from the generic decoder
//! (src/model/decoder.zig); adding one is a declaration file under arch/ plus a line in `registry`.
const std = @import("std");
const backend = @import("../backend/backend.zig");

/// Normalization of the query and key projections before the rotary embedding.
pub const QkNorm = enum {
    none,
    /// One weight over the whole projection output of a token (OLMoE): `n_head * head_dim` wide for q.
    full_width,
    /// One weight of `head_dim` shared by every head (Qwen3).
    per_head,
};

/// What a mixture-of-experts feed-forward block does that its metadata may not say.
pub const Moe = struct {
    /// Divide the weights of the selected experts by their sum (Mixtral, Qwen3-MoE) or keep the softmax values (OLMoE).
    /// `{arch}.expert_weights_norm` in the file overrides it.
    norm_topk: bool,
    /// The architecture has no dense form: a file without `{arch}.expert_count` is not a valid one.
    required: bool = true,
};

pub const Arch = struct {
    /// The value of `general.architecture` this declaration handles.
    name: []const u8,
    /// How rotary embedding pairs up the dimensions of a head.
    rope: backend.RopeStyle,
    /// Gate activation of the feed-forward block.
    act: backend.Act = .silu,
    /// Which layers attend through a sliding window of `HParams.sliding_window` positions: 0 none (whatever the file
    /// says), 1 all, `n > 1` every layer except each `n`-th one (layer `i` is full attention when `(i + 1) % n == 0`;
    /// gemma2: 2, gemma3: 6).
    swa_pattern: u32 = 0,
    qk_norm: QkNorm = .none,
    /// Null: the architecture has no experts, and a file that says it has is refused.
    moe: ?Moe = null,
};

pub const registry = [_]*const Arch{
    &@import("arch/llama.zig").arch,
    &@import("arch/olmoe.zig").arch,
    &@import("arch/qwen3moe.zig").arch,
};

pub fn find(name: []const u8) ?*const Arch {
    for (registry) |a| if (std.mem.eql(u8, a.name, name)) return a;
    return null;
}

test "registry lookup" {
    try std.testing.expectEqualStrings("llama", find("llama").?.name);
    try std.testing.expect(find("no-such-arch") == null);
    for (registry) |a| try std.testing.expect(find(a.name) == a);
}
