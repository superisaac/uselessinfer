//! Stop strings over streamed text. The text of a generation arrives in pieces (a token, or less when a character is
//! split between two tokens), and a stop string may start in one piece and end in a later one, so a piece cannot be
//! shown before it is known that it does not begin a stop string. `Matcher` holds back the longest tail of the text that
//! could still turn into a stop string, shows the rest, and when a stop string completes drops it and everything after.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Matcher = struct {
    gpa: Allocator,
    /// The stop strings (the matcher's own copies), none empty.
    stops: []const []const u8,
    /// Text received and not shown yet: a tail that may begin a stop string.
    pending: std.ArrayList(u8) = .empty,
    stopped: bool = false,

    pub const Error = Allocator.Error || error{EmptyStop};

    pub fn init(gpa: Allocator, stops: []const []const u8) Error!Matcher {
        const owned = try gpa.alloc([]const u8, stops.len);
        var made: usize = 0;
        errdefer {
            for (owned[0..made]) |s| gpa.free(s);
            gpa.free(owned);
        }
        for (stops, owned) |s, *dst| {
            if (s.len == 0) return error.EmptyStop;
            dst.* = try gpa.dupe(u8, s);
            made += 1;
        }
        return .{ .gpa = gpa, .stops = owned };
    }

    pub fn deinit(m: *Matcher) void {
        for (m.stops) |s| m.gpa.free(s);
        m.gpa.free(m.stops);
        m.pending.deinit(m.gpa);
        m.* = undefined;
    }

    /// Feed `text`. What is safe to show is appended to `out`. Returns true when a stop string completed: the text before
    /// it was appended and the matcher takes no more text.
    pub fn push(m: *Matcher, text: []const u8, out: *std.ArrayList(u8)) Allocator.Error!bool {
        if (m.stopped) return true;
        try m.pending.appendSlice(m.gpa, text);
        const p = m.pending.items;
        var first: ?usize = null;
        for (m.stops) |s| {
            if (std.mem.find(u8, p, s)) |at| first = if (first) |f| @min(f, at) else at;
        }
        if (first) |at| {
            try out.appendSlice(m.gpa, p[0..at]);
            m.pending.clearRetainingCapacity();
            m.stopped = true;
            return true;
        }
        const keep = m.heldTail(p);
        try out.appendSlice(m.gpa, p[0 .. p.len - keep]);
        std.mem.copyForwards(u8, m.pending.items[0..keep], p[p.len - keep ..]);
        m.pending.shrinkRetainingCapacity(keep);
        return false;
    }

    /// The end of the text: whatever was held back is not the start of a stop string after all.
    pub fn flush(m: *Matcher, out: *std.ArrayList(u8)) Allocator.Error!void {
        if (!m.stopped) try out.appendSlice(m.gpa, m.pending.items);
        m.pending.clearRetainingCapacity();
    }

    /// Length of the longest tail of `p` that is a proper prefix of some stop string.
    fn heldTail(m: *const Matcher, p: []const u8) usize {
        var longest: usize = 0;
        for (m.stops) |s| {
            var n = @min(s.len - 1, p.len);
            while (n > longest) : (n -= 1) {
                if (std.mem.eql(u8, p[p.len - n ..], s[0..n])) {
                    longest = n;
                    break;
                }
            }
        }
        return longest;
    }
};

const testing = std.testing;

/// Push the pieces one after the other; the text shown and whether (and after which piece) a stop string completed.
fn run(stops: []const []const u8, pieces: []const []const u8, shown: *std.ArrayList(u8)) !?usize {
    var m = try Matcher.init(testing.allocator, stops);
    defer m.deinit();
    for (pieces, 0..) |piece, i| if (try m.push(piece, shown)) return i;
    try m.flush(shown);
    return null;
}

fn expectRun(stops: []const []const u8, pieces: []const []const u8, want_shown: []const u8, want_stop: ?usize) !void {
    var shown: std.ArrayList(u8) = .empty;
    defer shown.deinit(testing.allocator);
    try testing.expectEqual(want_stop, try run(stops, pieces, &shown));
    try testing.expectEqualStrings(want_shown, shown.items);
}

test "text that does not touch a stop string passes through, and what might be one waits" {
    try expectRun(&.{"END"}, &.{ "hello ", "world" }, "hello world", null);
    // "EN" could become "END": it is shown at the end of the text, and not before.
    var shown: std.ArrayList(u8) = .empty;
    defer shown.deinit(testing.allocator);
    var m = try Matcher.init(testing.allocator, &.{"END"});
    defer m.deinit();
    try testing.expect(!try m.push("abc EN", &shown));
    try testing.expectEqualStrings("abc ", shown.items);
    try testing.expect(!try m.push("X", &shown)); // not a stop string after all
    try testing.expectEqualStrings("abc ENX", shown.items);
    try m.flush(&shown);
    try testing.expectEqualStrings("abc ENX", shown.items);
}

test "a stop string ends the text, wherever it starts and ends" {
    try expectRun(&.{"END"}, &.{"one END two"}, "one ", 0);
    try expectRun(&.{"END"}, &.{ "one E", "N", "D two" }, "one ", 2);
    try expectRun(&.{"END"}, &.{ "EN", "D" }, "", 1);
    try expectRun(&.{ "STOP", "END" }, &.{"a END b STOP"}, "a ", 0); // the earlier of two
    try expectRun(&.{ "STOP", "END" }, &.{ "a ST", "OP b END" }, "a ", 1);
    // Overlapping starts: "aab" in "aaab" is found after the first a is shown.
    try expectRun(&.{"aab"}, &.{ "a", "a", "a", "b" }, "a", 3);
    try expectRun(&.{"abab"}, &.{ "ab", "ab" }, "", 1);
    try expectRun(&.{"abab"}, &.{"ababab"}, "", 0);
    // A held tail that is cut short by a mismatch is shown, and a new tail may start in it.
    try expectRun(&.{"abc"}, &.{ "ab", "ab", "c!" }, "ab", 2);
}

test "stop strings can be single characters or whole words, with multi-byte text" {
    try expectRun(&.{"\n\n"}, &.{ "line one\n", "\nline two" }, "line one", 1);
    try expectRun(&.{"。"}, &.{ "你好", "。", "再见" }, "你好", 1);
    try expectRun(&.{"世界"}, &.{ "你好，世", "界！" }, "你好，", 1);
    try expectRun(&.{"x"}, &.{"no stop here"}, "no stop here", null);
    try expectRun(&.{"x"}, &.{ "a", "x", "b" }, "a", 1);
}

test "nothing is shown after a stop, an empty stop string is refused, and no stop strings is a pass-through" {
    var shown: std.ArrayList(u8) = .empty;
    defer shown.deinit(testing.allocator);
    var m = try Matcher.init(testing.allocator, &.{"!"});
    defer m.deinit();
    try testing.expect(try m.push("a!b", &shown));
    try testing.expect(try m.push("more", &shown));
    try m.flush(&shown);
    try testing.expectEqualStrings("a", shown.items);
    try testing.expectError(error.EmptyStop, Matcher.init(testing.allocator, &.{ "a", "" }));
    try expectRun(&.{}, &.{ "any ", "text" }, "any text", null);
}

test "random text against a plain search: the same text before the first stop string, however it is cut" {
    var prng = std.Random.DefaultPrng.init(11);
    const rng = prng.random();
    const stops = [_][]const u8{ "abca", "bb", "cab" };
    for (0..400) |_| {
        var text: [60]u8 = undefined;
        for (&text) |*c| c.* = "abc"[rng.uintLessThan(usize, 3)];
        var want_end: usize = text.len;
        for (stops) |s| if (std.mem.find(u8, &text, s)) |at| {
            want_end = @min(want_end, at);
        };
        var shown: std.ArrayList(u8) = .empty;
        defer shown.deinit(testing.allocator);
        var m = try Matcher.init(testing.allocator, &stops);
        defer m.deinit();
        var at: usize = 0;
        var stopped = false;
        while (at < text.len and !stopped) {
            const n = @min(1 + rng.uintLessThan(usize, 7), text.len - at);
            stopped = try m.push(text[at..][0..n], &shown);
            at += n;
        }
        try m.flush(&shown);
        try testing.expectEqualStrings(text[0..want_end], shown.items);
        try testing.expectEqual(want_end < text.len, stopped);
    }
}
