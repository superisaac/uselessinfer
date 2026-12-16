//! The Arch seam. An architecture is a declaration of how it differs from the generic decoder
//! (src/model/decoder.zig); adding one is a declaration file under arch/ plus a line in `registry`.
const std = @import("std");
const backend = @import("../backend/backend.zig");

pub const Arch = struct {
    /// The value of `general.architecture` this declaration handles.
    name: []const u8,
    /// How rotary embedding pairs up the dimensions of a head.
    rope: backend.RopeStyle,
    /// Gate activation of the feed-forward block.
    act: backend.Act = .silu,
};

pub const registry = [_]*const Arch{
    &@import("arch/llama.zig").arch,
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
