//! UTF-8 helpers for the tokenizer: the validity rules llama.cpp applies before pre-tokenizing, and the
//! streaming detokenizer helper that holds back an incomplete trailing sequence.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const replacement = "\xEF\xBF\xBD";

/// Length of the well-formed sequence that starts at `s[i]`, or 0 when it is not well-formed.
/// Mirrors llama.cpp: a continuation byte in lead position, a truncated or badly continued sequence,
/// an overlong form and a value above U+10FFFF are invalid. Encoded surrogates are accepted.
pub fn seqLen(s: []const u8, i: usize) u3 {
    const b0 = s[i];
    if (b0 < 0x80) return 1;
    if (b0 < 0xC0) return 0;
    const n: u3 = if (b0 < 0xE0) 2 else if (b0 < 0xF0) 3 else if (b0 < 0xF8) 4 else return 0;
    if (i + n > s.len) return 0;
    var cp: u32 = @as(u32, b0) & (@as(u32, 0xFF) >> (n + 1));
    for (s[i + 1 ..][0 .. n - 1]) |c| {
        if (c & 0xC0 != 0x80) return 0;
        cp = (cp << 6) | (c & 0x3F);
    }
    const min: u32 = switch (n) {
        2 => 0x80,
        3 => 0x800,
        else => 0x10000,
    };
    return if (cp < min or cp > 0x10FFFF) 0 else n;
}

pub const Decoded = struct { cp: u32, len: u3 };

/// Decode the sequence at `s[i]`; a byte that does not start a well-formed sequence is U+FFFD of length 1.
pub fn decode(s: []const u8, i: usize) Decoded {
    const b0 = s[i];
    if (b0 < 0x80) return .{ .cp = b0, .len = 1 };
    const n = seqLen(s, i);
    if (n == 0) return .{ .cp = 0xFFFD, .len = 1 };
    var cp: u32 = @as(u32, b0) & (@as(u32, 0xFF) >> (n + 1));
    for (s[i + 1 ..][0 .. n - 1]) |c| cp = (cp << 6) | (c & 0x3F);
    return .{ .cp = cp, .len = n };
}

/// Returns `text` itself when every byte is part of a well-formed sequence. Otherwise returns a copy
/// held in `buf` with each offending byte replaced by U+FFFD, which is what llama.cpp tokenizes.
pub fn sanitize(gpa: Allocator, text: []const u8, buf: *std.ArrayList(u8)) Allocator.Error![]const u8 {
    var i: usize = 0;
    while (i < text.len) {
        if (text[i] < 0x80) {
            i += 1;
            continue;
        }
        const n = seqLen(text, i);
        if (n == 0) break;
        i += n;
    }
    if (i == text.len) return text;
    buf.clearRetainingCapacity();
    try buf.ensureTotalCapacity(gpa, text.len + 16);
    buf.appendSliceAssumeCapacity(text[0..i]);
    while (i < text.len) {
        const n = seqLen(text, i);
        if (n == 0) {
            try buf.appendSlice(gpa, replacement);
            i += 1;
        } else {
            try buf.appendSlice(gpa, text[i..][0..n]);
            i += n;
        }
    }
    return buf.items;
}

/// Holds back an incomplete UTF-8 sequence at the end of each push, so a character split across two
/// tokens is emitted whole. Bytes that can never become valid are passed through unchanged.
pub const Utf8Stream = struct {
    held: [3]u8 = undefined,
    n: u8 = 0,

    pub fn push(s: *Utf8Stream, gpa: Allocator, bytes: []const u8, out: *std.ArrayList(u8)) Allocator.Error!void {
        const n: usize = s.n;
        const total = n + bytes.len;
        const hold = s.incompleteTail(bytes);
        const emit = total - hold;
        var next: [3]u8 = undefined;
        for (0..hold) |k| next[k] = s.at(bytes, emit + k);
        if (emit <= n) {
            try out.appendSlice(gpa, s.held[0..emit]);
        } else {
            try out.appendSlice(gpa, s.held[0..n]);
            try out.appendSlice(gpa, bytes[0 .. emit - n]);
        }
        s.held = next;
        s.n = @intCast(hold);
    }

    /// Emit whatever is still held (an incomplete sequence at the end of the stream).
    pub fn flush(s: *Utf8Stream, gpa: Allocator, out: *std.ArrayList(u8)) Allocator.Error!void {
        try out.appendSlice(gpa, s.held[0..s.n]);
        s.n = 0;
    }

    /// Byte `k` of the held bytes followed by `bytes`.
    fn at(s: *const Utf8Stream, bytes: []const u8, k: usize) u8 {
        return if (k < s.n) s.held[k] else bytes[k - s.n];
    }

    /// Number of trailing bytes (0..3) of held ++ bytes that start a sequence which is not complete yet.
    fn incompleteTail(s: *const Utf8Stream, bytes: []const u8) usize {
        const total = @as(usize, s.n) + bytes.len;
        var j: usize = 1;
        while (j <= @min(3, total)) : (j += 1) {
            const b = s.at(bytes, total - j);
            if (b & 0xC0 == 0x80) continue; // continuation byte: keep looking for its lead
            const need: usize = if (b >= 0xF8 or b < 0xC0) 0 else if (b >= 0xF0) 4 else if (b >= 0xE0) 3 else 2;
            return if (j < need) j else 0;
        }
        return 0;
    }
};

const testing = std.testing;

test "seqLen follows llama.cpp's validity rules" {
    try testing.expectEqual(@as(u3, 1), seqLen("a", 0));
    try testing.expectEqual(@as(u3, 2), seqLen("\xC3\xA9", 0));
    try testing.expectEqual(@as(u3, 3), seqLen("\xE2\x82\xAC", 0));
    try testing.expectEqual(@as(u3, 4), seqLen("\xF0\x9F\x98\x80", 0));
    try testing.expectEqual(@as(u3, 0), seqLen("\x80", 0)); // continuation byte as lead
    try testing.expectEqual(@as(u3, 0), seqLen("\xC3", 0)); // truncated
    try testing.expectEqual(@as(u3, 0), seqLen("\xC3\x28", 0)); // bad continuation
    try testing.expectEqual(@as(u3, 0), seqLen("\xC0\x80", 0)); // overlong 2-byte
    try testing.expectEqual(@as(u3, 0), seqLen("\xE0\x80\x80", 0)); // overlong 3-byte
    try testing.expectEqual(@as(u3, 0), seqLen("\xF0\x80\x80\x80", 0)); // overlong 4-byte
    try testing.expectEqual(@as(u3, 0), seqLen("\xF4\x90\x80\x80", 0)); // above U+10FFFF
    try testing.expectEqual(@as(u3, 0), seqLen("\xF8\x88\x80\x80\x80", 0)); // 5-byte lead
    try testing.expectEqual(@as(u3, 3), seqLen("\xED\xA0\x80", 0)); // encoded surrogate passes
    const d = decode("\xE2\x82\xAC", 0);
    try testing.expectEqual(@as(u32, 0x20AC), d.cp);
    try testing.expectEqual(@as(u32, 0xFFFD), decode("\xFF", 0).cp);
}

test "sanitize replaces each bad byte and borrows valid text" {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(testing.allocator);
    const ok = "h\xC3\xA9llo \xF0\x9F\x98\x80";
    try testing.expectEqual(ok.ptr, (try sanitize(testing.allocator, ok, &buf)).ptr);
    try testing.expectEqualStrings("a\xEF\xBF\xBDb", try sanitize(testing.allocator, "a\xFFb", &buf));
    // llama.cpp (verified with llama-tokenize): a truncated 4-byte sequence is three bad bytes, not one.
    try testing.expectEqualStrings("\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBDx", try sanitize(testing.allocator, "\xF0\x9F\x98x", &buf));
    try testing.expectEqualStrings("a\xEF\xBF\xBD\xEF\xBF\xBDb", try sanitize(testing.allocator, "a\xC0\x80b", &buf));
    try testing.expectEqualStrings("a\xED\xA0\x80b", try sanitize(testing.allocator, "a\xED\xA0\x80b", &buf));
}

test "Utf8Stream holds back a split character" {
    const gpa = testing.allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    var s: Utf8Stream = .{};
    try s.push(gpa, "ab\xF0\x9F", &out); // first half of a 4-byte emoji
    try testing.expectEqualStrings("ab", out.items);
    try s.push(gpa, "\x98", &out); // still incomplete
    try testing.expectEqualStrings("ab", out.items);
    try s.push(gpa, "\x80!", &out); // completed
    try testing.expectEqualStrings("ab\xF0\x9F\x98\x80!", out.items);
    try s.flush(gpa, &out);
    try testing.expectEqualStrings("ab\xF0\x9F\x98\x80!", out.items);
}

test "Utf8Stream flush emits an incomplete tail and passes invalid bytes through" {
    const gpa = testing.allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    var s: Utf8Stream = .{};
    try s.push(gpa, "x\xE2\x82", &out);
    try testing.expectEqualStrings("x", out.items);
    try s.flush(gpa, &out);
    try testing.expectEqualStrings("x\xE2\x82", out.items);
    out.clearRetainingCapacity();
    try s.push(gpa, "\xFF\x80\xC3", &out); // 0xFF and a stray continuation byte can never become valid
    try testing.expectEqualStrings("\xFF\x80", out.items);
    try s.push(gpa, "y", &out); // the held lead is followed by a non-continuation: pass through
    try testing.expectEqualStrings("\xFF\x80\xC3y", out.items);
    // one byte at a time reproduces the input
    out.clearRetainingCapacity();
    const text = "h\xC3\xA9llo \xE2\x82\xAC \xF0\x9F\x98\x80 end";
    for (text) |b| try s.push(gpa, &.{b}, &out);
    try s.flush(gpa, &out);
    try testing.expectEqualStrings(text, out.items);
}
