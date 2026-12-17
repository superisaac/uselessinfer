//! Picks the backend a command runs on (`--backend auto|cpu|metal`) and builds it. A device backend comes with the
//! CPU behind it (`fallback.zig`), so a model that uses something the device has no kernel for still runs.
const std = @import("std");
const Allocator = std.mem.Allocator;
const backend = @import("backend.zig");
const cpu = @import("cpu/cpu.zig");
const fallback = @import("fallback.zig");
const metal = @import("metal/select.zig").impl;

const Backend = backend.Backend;

pub const Choice = enum {
    /// Metal when this build has it and the machine has a GPU, else the CPU.
    auto,
    cpu,
    metal,
};

pub const Options = struct {
    choice: Choice = .auto,
    /// For the CPU backend, which is also the fallback behind a device.
    cpu: cpu.Options = .{},
    metal: metal.Options = .{},
};

pub const Error = error{
    /// `Choice.metal` was asked for in a build without Metal or on a machine without a GPU.
    MetalUnavailable,
};

pub const Chosen = struct {
    be: Backend,
    kind: backend.Kind,
    /// The device backend inside `be`, borrowed (null for the CPU): to ask it about itself, for instance its stats.
    gpu: ?Backend = null,
    device_buf: [128]u8 = undefined,
    device_len: usize = 0,

    /// The GPU's name; empty for the CPU backend. Valid while this value stays where it is.
    pub fn device(c: *const Chosen) []const u8 {
        return c.device_buf[0..c.device_len];
    }
};

/// Create the backend. The result owns everything behind it: `be.deinit()` releases it.
pub fn create(gpa: Allocator, io: std.Io, opts: Options) !Chosen {
    if (opts.choice != .cpu) {
        if (try createMetal(gpa, io, opts)) |c| return c;
        if (opts.choice == .metal) return error.MetalUnavailable;
    }
    return .{ .be = try cpu.createWith(gpa, io, opts.cpu), .kind = .cpu };
}

/// Null when there is no Metal in this build or no GPU on this machine.
fn createMetal(gpa: Allocator, io: std.Io, opts: Options) !?Chosen {
    const gpu = metal.create(gpa, opts.metal) catch |err| switch (err) {
        error.Unsupported => return null,
        else => |e| return e,
    };
    errdefer gpu.deinit();
    const host = try cpu.createWith(gpa, io, opts.cpu);
    errdefer host.deinit();
    var c: Chosen = .{ .be = try fallback.create(gpa, gpu, host), .kind = .metal, .gpu = gpu };
    if (metal.deviceName(gpu, &c.device_buf)) |name| c.device_len = name.len;
    return c;
}

const testing = std.testing;

test "the CPU can always be chosen" {
    const c = try create(testing.allocator, testing.io, .{ .choice = .cpu });
    defer c.be.deinit();
    try testing.expectEqual(backend.Kind.cpu, c.kind);
    try testing.expectEqualStrings("", c.device());
}

test "auto picks Metal exactly when this machine can run it" {
    const c = try create(testing.allocator, testing.io, .{ .choice = .auto });
    defer c.be.deinit();
    if (metal.available) {
        // A machine without a GPU (a CI virtual machine) gets the CPU.
        const gpu = metal.create(testing.allocator, .{}) catch null;
        defer if (gpu) |g| g.deinit();
        try testing.expectEqual(if (gpu != null) backend.Kind.metal else backend.Kind.cpu, c.kind);
    } else {
        try testing.expectEqual(backend.Kind.cpu, c.kind);
    }
}

test "asking for Metal where there is none is an error, where there is one gives a device" {
    if (create(testing.allocator, testing.io, .{ .choice = .metal })) |c| {
        defer c.be.deinit();
        try testing.expect(metal.available);
        try testing.expectEqual(backend.Kind.metal, c.kind);
        try testing.expect(c.device().len > 0);
        try testing.expect(c.be.caps().wrap_host_ptr);
    } else |err| {
        try testing.expectEqual(error.MetalUnavailable, err);
    }
}
