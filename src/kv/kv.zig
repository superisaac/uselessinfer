//! KV cache: device-side storage now; the block pool and manager arrive with M3.
pub const store = @import("store.zig");

test {
    _ = store;
}
