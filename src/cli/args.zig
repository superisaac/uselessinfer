//! Command-line helpers: walking arguments and parsing option values with readable errors.
const std = @import("std");

pub const Args = struct {
    items: []const [:0]const u8,
    i: usize = 0,

    pub fn next(a: *Args) ?[]const u8 {
        if (a.i >= a.items.len) return null;
        defer a.i += 1;
        return a.items[a.i];
    }

    /// The value following option `flag`, or exit with a message.
    pub fn value(a: *Args, flag: []const u8) []const u8 {
        return a.next() orelse fail("option {s} needs a value", .{flag});
    }

    pub fn int(a: *Args, comptime T: type, flag: []const u8) T {
        const s = a.value(flag);
        return std.fmt.parseInt(T, s, 0) catch fail("option {s}: '{s}' is not a valid number", .{ flag, s });
    }

    /// The value of an option that takes `on` or `off`.
    pub fn onOff(a: *Args, flag: []const u8) bool {
        const s = a.value(flag);
        if (std.mem.eql(u8, s, "on")) return true;
        if (std.mem.eql(u8, s, "off")) return false;
        fail("option {s}: '{s}' must be on or off", .{ flag, s });
    }

    pub fn float(a: *Args, flag: []const u8) f32 {
        const s = a.value(flag);
        return std.fmt.parseFloat(f32, s) catch fail("option {s}: '{s}' is not a valid number", .{ flag, s });
    }
};

pub fn is(arg: []const u8, short: []const u8, long: []const u8) bool {
    return std.mem.eql(u8, arg, long) or (short.len > 0 and std.mem.eql(u8, arg, short));
}

pub fn fail(comptime fmt: []const u8, args: anytype) noreturn {
    std.log.err(fmt, args);
    std.process.exit(2);
}

test "values are consumed in order" {
    var a: Args = .{ .items = &.{ "-n", "12", "--temp", "0.5", "x" } };
    try std.testing.expect(is(a.next().?, "-n", "--n-predict"));
    try std.testing.expectEqual(@as(u32, 12), a.int(u32, "-n"));
    try std.testing.expect(is(a.next().?, "", "--temp"));
    try std.testing.expectEqual(@as(f32, 0.5), a.float("--temp"));
    try std.testing.expectEqualStrings("x", a.next().?);
    try std.testing.expect(a.next() == null);
}

test "on and off" {
    var a: Args = .{ .items = &.{ "on", "off" } };
    try std.testing.expect(a.onOff("--simd"));
    try std.testing.expect(!a.onOff("--simd"));
}
