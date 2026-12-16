//! A small buffer where fallible loaders explain what went wrong ("tensor 'x' has shape ...").
//! Errors stay plain error codes; the caller decides whether and how to print the text. Library
//! code does not log, so negative tests stay quiet.
const std = @import("std");

pub const Diag = struct {
    buf: [256]u8 = undefined,
    len: usize = 0,

    /// Record a message (truncated when it does not fit) and return `err`, so a loader can write
    /// `return diag.fail(error.BadValue, "key '{s}' is odd", .{key})`.
    pub fn fail(d: *Diag, err: anytype, comptime fmt: []const u8, args: anytype) @TypeOf(err) {
        d.len = if (std.fmt.bufPrint(&d.buf, fmt, args)) |s| s.len else |_| d.buf.len;
        return err;
    }

    pub fn text(d: *const Diag) []const u8 {
        return d.buf[0..d.len];
    }
};

test "messages are kept and truncated" {
    var d: Diag = .{};
    try std.testing.expectEqual(error.Boom, d.fail(error.Boom, "bad {s} {d}", .{ "thing", 7 }));
    try std.testing.expectEqualStrings("bad thing 7", d.text());
    try std.testing.expectEqual(error.Boom, d.fail(error.Boom, "{s}", .{"x" ** 400}));
    try std.testing.expectEqual(@as(usize, 256), d.text().len);
}
