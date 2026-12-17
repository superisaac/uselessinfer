//! The Metal backend of a build without `-Dmetal` (any non-macOS target): the same names as metal.zig, with nothing
//! behind them, so code that picks a backend compiles everywhere and `create` says why there is none.
const std = @import("std");
const backend = @import("../backend.zig");

pub const available = false;

pub const Options = struct {
    max_buffer_bytes: usize = 0,
    simdgroup_matrix: ?bool = null,
    concurrent: ?bool = null,
};

pub fn create(gpa: std.mem.Allocator, opts: Options) backend.Error!backend.Backend {
    _ = gpa;
    _ = opts;
    return error.Unsupported;
}

/// The stats of a Metal backend (there is none in this build).
pub const Stats = struct {
    submits: u64 = 0,
    dispatches: u64 = 0,
    barriers: u64 = 0,
    encode_ns: u64 = 0,
    wait_ns: u64 = 0,
    gpu_ns: u64 = 0,
};

pub fn stats(be: backend.Backend) ?*Stats {
    _ = be;
    return null;
}

pub fn deviceName(be: backend.Backend, out: []u8) ?[]const u8 {
    _ = be;
    _ = out;
    return null;
}

test "a build without Metal cannot create the backend" {
    try std.testing.expectError(error.Unsupported, create(std.testing.allocator, .{}));
}
