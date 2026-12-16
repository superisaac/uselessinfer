//! Pre-tokenizers: hand-coded matchers (no regex engine) for the regular expressions llama.cpp applies
//! before BPE. They run on sanitized UTF-8 (see utf8.zig) and yield slices of the input.
//!
//!   gpt2    's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)
//!   smollm  `\p{N}` first (every digit is its own piece), then the gpt2 regex inside each remaining piece
//!   qwen2   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
//!   llama3  the same with `\p{N}{1,3}`
//!
//! `\s+(?!\S)` takes a whitespace run whole when it ends the piece, otherwise all but its last character
//! (which then starts the next piece, usually glued to the following word); a single whitespace character
//! that matches nothing else becomes a piece of its own. The end of a piece counts as the end of the
//! input, which is how llama.cpp's two-stage splits (smollm) behave.
const std = @import("std");
const tables = @import("unicode_tables.zig");
const utf8 = @import("utf8.zig");

pub const Kind = enum { gpt2, smollm, qwen2, llama3 };

pub const Info = struct {
    kind: Kind,
    /// llama.cpp's `ignore_merges`: a pre-token that already is a vocabulary entry is emitted whole.
    ignore_merges: bool = false,
    /// Default for `tokenizer.ggml.add_bos_token` when the GGUF does not say.
    add_bos: bool = false,
};

const gpt2: Info = .{ .kind = .gpt2 };
const smollm: Info = .{ .kind = .smollm };
const qwen2: Info = .{ .kind = .qwen2 };
const llama3: Info = .{ .kind = .llama3, .ignore_merges = true, .add_bos = true };
const llama3_plain: Info = .{ .kind = .llama3 };

const names = [_]struct { []const u8, Info }{
    .{ "gpt-2", gpt2 },
    .{ "gpt2", gpt2 },
    .{ "olmo", gpt2 },
    .{ "mpt", gpt2 },
    .{ "jais", gpt2 },
    .{ "smollm", smollm },
    .{ "starcoder", smollm },
    .{ "refact", smollm },
    .{ "codeshell", smollm },
    .{ "qwen2", qwen2 },
    .{ "deepseek-r1-qwen", qwen2 },
    .{ "llama3", llama3 },
    .{ "llama-v3", llama3 },
    .{ "llama-bpe", llama3 },
    .{ "falcon3", llama3 },
    .{ "falcon-h1", llama3 },
    .{ "dbrx", llama3_plain },
    .{ "smaug-bpe", llama3_plain },
};

/// The pre-tokenizer for a `tokenizer.ggml.pre` value, or null when it is not supported.
pub fn lookup(name: []const u8) ?Info {
    for (names) |n| if (std.mem.eql(u8, n[0], name)) return n[1];
    return null;
}

const Cls = enum { letter, number, space, other, none };

const Peek = struct { cp: u32, len: u3, cls: Cls };

const ascii_cls: [128]Cls = blk: {
    var t: [128]Cls = undefined;
    for (&t, 0..) |*c, b| {
        const ch: u8 = @intCast(b);
        c.* = if (std.ascii.isAlphabetic(ch)) .letter else if (std.ascii.isDigit(ch)) .number else if (ch == ' ' or (ch >= 9 and ch <= 13)) .space else .other;
    }
    break :blk t;
};

fn classify(cp: u32) Cls {
    if (tables.isLetter(cp)) return .letter;
    if (tables.isNumber(cp)) return .number;
    if (tables.isSpace(cp)) return .space;
    return .other;
}

/// The character at `s[i]` seen from a piece that ends at `end` (`.none` at or past it).
inline fn peek(s: []const u8, i: usize, end: usize) Peek {
    if (i >= end) return .{ .cp = 0, .len = 0, .cls = .none };
    const b = s[i];
    if (b < 0x80) return .{ .cp = b, .len = 1, .cls = ascii_cls[b] };
    const d = utf8.decode(s[0..end], i);
    return .{ .cp = d.cp, .len = d.len, .cls = classify(d.cp) };
}

/// End of the run of characters of class `cls` that starts at `from`.
fn run(s: []const u8, from: usize, end: usize, cls: Cls) usize {
    var i = from;
    while (true) {
        const p = peek(s, i, end);
        if (p.cls != cls) return i;
        i += p.len;
    }
}

/// Length of the contraction ('s 't 'm 'd 're 've 'll) at `pos`, 0 if there is none.
fn contraction(s: []const u8, pos: usize, end: usize, fold_case: bool) usize {
    if (pos + 1 >= end) return 0;
    const a = if (fold_case) std.ascii.toLower(s[pos + 1]) else s[pos + 1];
    if (a == 's' or a == 't' or a == 'm' or a == 'd') return 2;
    if (pos + 2 >= end) return 0;
    const b = if (fold_case) std.ascii.toLower(s[pos + 2]) else s[pos + 2];
    return if ((a == 'r' and b == 'e') or (a == 'v' and b == 'e') or (a == 'l' and b == 'l')) 3 else 0;
}

/// `\s+(?!\S)` falling back to `\s+`, for the whitespace run that starts at `pos`.
fn whitespace(s: []const u8, pos: usize, end: usize) usize {
    var i = pos;
    var last = pos;
    while (true) {
        const p = peek(s, i, end);
        if (p.cls != .space) break;
        last = i;
        i += p.len;
    }
    return if (i < end and last > pos) last else i;
}

/// End of the piece that starts at `pos` under the gpt2 regex.
fn gpt2Next(s: []const u8, pos: usize, end: usize) usize {
    const c = peek(s, pos, end);
    if (c.cp == '\'') {
        const n = contraction(s, pos, end, false);
        if (n != 0) return pos + n;
    }
    var at = pos;
    var d = c;
    if (c.cp == ' ') { // optional single leading space
        at += 1;
        d = peek(s, at, end);
    }
    return switch (d.cls) {
        .letter, .number, .other => run(s, at, end, d.cls),
        .space, .none => @max(whitespace(s, pos, end), pos + c.len),
    };
}

/// End of the piece that starts at `pos` under the qwen2 (`max_digits` = 1) or llama3 (3) regex.
fn llama3Next(s: []const u8, pos: usize, end: usize, max_digits: u8) usize {
    const c = peek(s, pos, end);
    if (c.cp == '\'') {
        const n = contraction(s, pos, end, true);
        if (n != 0) return pos + n;
    }
    // [^\r\n\p{L}\p{N}]?\p{L}+
    if (c.cp != '\r' and c.cp != '\n' and c.cls != .number) {
        if (c.cls == .letter) return run(s, pos, end, .letter);
        if (peek(s, pos + c.len, end).cls == .letter) return run(s, pos + c.len, end, .letter);
    }
    // \p{N}{1,3}
    if (c.cls == .number) {
        var i = pos;
        var k: u8 = 0;
        while (k < max_digits and peek(s, i, end).cls == .number) : (k += 1) i += peek(s, i, end).len;
        return i;
    }
    // ` ?[^\s\p{L}\p{N}]+[\r\n]*`
    var at = pos;
    var d = c;
    if (c.cp == ' ') {
        at += 1;
        d = peek(s, at, end);
    }
    if (d.cls == .other) {
        var i = run(s, at, end, .other);
        while (peek(s, i, end).cp == '\r' or peek(s, i, end).cp == '\n') i += 1;
        return i;
    }
    // \s*[\r\n]+ | \s+(?!\S) | \s+
    var i = pos;
    var last = pos;
    var after_newline: usize = 0;
    while (true) {
        const p = peek(s, i, end);
        if (p.cls != .space) break;
        last = i;
        i += p.len;
        if (p.cp == '\r' or p.cp == '\n') after_newline = i;
    }
    if (after_newline != 0) return after_newline;
    if (i < end and last > pos) return last;
    return @max(i, pos + c.len);
}

/// Iterator over the pre-tokens of a sanitized text.
pub const Splitter = struct {
    kind: Kind,
    text: []const u8,
    pos: usize = 0,
    /// End of the current piece: the whole text, or for smollm the end of the digit / non-digit run.
    end: usize,

    pub fn init(kind: Kind, text: []const u8) Splitter {
        return .{ .kind = kind, .text = text, .end = if (kind == .smollm) 0 else text.len };
    }

    pub fn next(s: *Splitter) ?[]const u8 {
        if (s.pos >= s.text.len) return null;
        if (s.pos >= s.end) s.end = s.pieceEnd();
        const start = s.pos;
        s.pos = switch (s.kind) {
            .gpt2, .smollm => gpt2Next(s.text, start, s.end),
            .qwen2 => llama3Next(s.text, start, s.end, 1),
            .llama3 => llama3Next(s.text, start, s.end, 3),
        };
        return s.text[start..s.pos];
    }

    /// smollm's first stage: one digit, or a maximal run without digits.
    fn pieceEnd(s: *const Splitter) usize {
        const n = s.text.len;
        const first = peek(s.text, s.pos, n);
        if (first.cls == .number) return s.pos + first.len;
        var i = s.pos;
        while (true) {
            const p = peek(s.text, i, n);
            if (p.cls == .none or p.cls == .number) return i;
            i += p.len;
        }
    }
};

const testing = std.testing;

fn expectSplit(kind: Kind, text: []const u8, want: []const []const u8) !void {
    var it = Splitter.init(kind, text);
    var i: usize = 0;
    while (it.next()) |piece| : (i += 1) {
        if (i >= want.len) {
            std.debug.print("extra piece {d}: '{s}' for '{s}'\n", .{ i, piece, text });
            return error.TestExpectedEqual;
        }
        try testing.expectEqualStrings(want[i], piece);
    }
    try testing.expectEqual(want.len, i);
}

test "lookup knows the supported pre-tokenizer names" {
    try testing.expectEqual(Kind.gpt2, lookup("olmo").?.kind);
    try testing.expectEqual(Kind.smollm, lookup("smollm").?.kind);
    try testing.expectEqual(Kind.qwen2, lookup("qwen2").?.kind);
    try testing.expect(lookup("llama-bpe").?.ignore_merges);
    try testing.expect(lookup("llama-bpe").?.add_bos);
    try testing.expect(!lookup("qwen2").?.add_bos);
    try testing.expect(lookup("no-such-pre") == null);
    try testing.expect(lookup("") == null);
}

test "gpt2: words, contractions, punctuation, digits" {
    try expectSplit(.gpt2, "Hello, world!  Hi", &.{ "Hello", ",", " world", "!", " ", " Hi" });
    try expectSplit(.gpt2, "it's 5", &.{ "it", "'s", " 5" });
    try expectSplit(.gpt2, "don't they're we've I'm we'll he'd", &.{ "don", "'t", " they", "'re", " we", "'ve", " I", "'m", " we", "'ll", " he", "'d" });
    try expectSplit(.gpt2, "IT'S", &.{ "IT", "'", "S" }); // contractions are case sensitive here
    try expectSplit(.gpt2, "abc123def", &.{ "abc", "123", "def" });
    try expectSplit(.gpt2, " 123 x", &.{ " 123", " x" });
    try expectSplit(.gpt2, "a...b!?", &.{ "a", "...", "b", "!?" });
    try expectSplit(.gpt2, "x=-1", &.{ "x", "=-", "1" });
    try expectSplit(.gpt2, "", &.{});
}

test "gpt2: whitespace runs" {
    try expectSplit(.gpt2, " ", &.{" "});
    try expectSplit(.gpt2, "   ", &.{"   "});
    try expectSplit(.gpt2, "a  ", &.{ "a", "  " }); // the run ends the text: taken whole
    try expectSplit(.gpt2, "a   b", &.{ "a", "  ", " b" }); // all but the last goes first
    try expectSplit(.gpt2, "a\n\nb", &.{ "a", "\n", "\n", "b" });
    try expectSplit(.gpt2, "a \n", &.{ "a", " \n" });
    try expectSplit(.gpt2, "a\tb", &.{ "a", "\t", "b" }); // only a plain space glues to the next word
    try expectSplit(.gpt2, "a\u{A0}b", &.{ "a", "\u{A0}", "b" });
    try expectSplit(.gpt2, "a\u{3000}\u{2003}b", &.{ "a", "\u{3000}", "\u{2003}", "b" });
    try expectSplit(.gpt2, "\x0Bx\x0C", &.{ "\x0B", "x", "\x0C" });
    try expectSplit(.gpt2, "\x1Fx", &.{ "\x1F", "x" }); // U+001F is not White_Space: an "other" character
}

test "gpt2: unicode classes" {
    try expectSplit(.gpt2, "caf\u{E9} na\u{EF}ve", &.{ "caf\u{E9}", " na\u{EF}ve" });
    try expectSplit(.gpt2, "\u{65E5}\u{672C}\u{8A9E}\u{3067}\u{3059}\u{3002}", &.{ "\u{65E5}\u{672C}\u{8A9E}\u{3067}\u{3059}", "\u{3002}" });
    try expectSplit(.gpt2, "e\u{301}", &.{ "e", "\u{301}" }); // a combining mark is not a letter
    try expectSplit(.gpt2, " \u{1F44D}\u{1F3FD}x", &.{ " \u{1F44D}\u{1F3FD}", "x" });
    try expectSplit(.gpt2, "\u{661}\u{662} \u{BD}", &.{ "\u{661}\u{662}", " \u{BD}" }); // Arabic-Indic digits and a vulgar fraction are numbers
    try expectSplit(.gpt2, "a\u{FFFD}b", &.{ "a", "\u{FFFD}", "b" });
    try expectSplit(.gpt2, "x\u{200B}y", &.{ "x", "\u{200B}", "y" }); // zero-width space is not White_Space
}

test "smollm: digits are split off one by one before the gpt2 regex" {
    try expectSplit(.smollm, "abc 123 d", &.{ "abc", " ", "1", "2", "3", " d" });
    try expectSplit(.smollm, "x  12", &.{ "x", "  ", "1", "2" }); // the piece end is an end of input for \s+(?!\S)
    try expectSplit(.smollm, "a's1", &.{ "a", "'s", "1" });
    try expectSplit(.smollm, "1,000.5", &.{ "1", ",", "0", "0", "0", ".", "5" });
    try expectSplit(.smollm, "year 2024!", &.{ "year", " ", "2", "0", "2", "4", "!" });
    try expectSplit(.smollm, "Hello, world!  Hi", &.{ "Hello", ",", " world", "!", " ", " Hi" });
    try expectSplit(.smollm, "\u{661}b", &.{ "\u{661}", "b" });
}

test "qwen2 and llama3" {
    try expectSplit(.qwen2, "Hello, world!\n\nBye", &.{ "Hello", ",", " world", "!\n\n", "Bye" });
    try expectSplit(.qwen2, "I'M it's", &.{ "I", "'M", " it", "'s" }); // case-insensitive contractions
    try expectSplit(.qwen2, "x 12345", &.{ "x", " ", "1", "2", "3", "4", "5" });
    try expectSplit(.llama3, "x 12345", &.{ "x", " ", "123", "45" });
    try expectSplit(.llama3, "a1b22c333d4444", &.{ "a", "1", "b", "22", "c", "333", "d", "444", "4" });
    try expectSplit(.llama3, "a\r\nb", &.{ "a", "\r\n", "b" });
    try expectSplit(.llama3, "word  \n  x", &.{ "word", "  \n", " ", " x" });
    try expectSplit(.llama3, "\tfoo (bar) 'x", &.{ "\tfoo", " (", "bar", ")", " '", "x" });
    try expectSplit(.llama3, "  foo", &.{ " ", " foo" });
    try expectSplit(.llama3, "a!!\n\nb", &.{ "a", "!!\n\n", "b" });
    try expectSplit(.llama3, "a \n\n b", &.{ "a", " \n\n", " b" });
    try expectSplit(.llama3, "end   ", &.{ "end", "   " });
    try expectSplit(.llama3, "\n", &.{"\n"});
    try expectSplit(.llama3, "\u{3000}x", &.{"\u{3000}x"});
}

test "every kind terminates and the pieces rebuild the text" {
    var prng = std.Random.DefaultPrng.init(0x70726574);
    const rnd = prng.random();
    const alphabet = "aZ 09'\t\r\n!.-_\u{E9}\u{3000}\u{200B}\u{1F600}\u{661}\xEF\xBF\xBD";
    var buf: [128]u8 = undefined;
    for (0..2000) |_| {
        var n: usize = 0;
        const len = rnd.uintLessThan(usize, 30);
        for (0..len) |_| {
            // pick a whole character out of the alphabet so the text stays well-formed
            var at = rnd.uintLessThan(usize, alphabet.len);
            while (alphabet[at] & 0xC0 == 0x80) at -= 1;
            const l = utf8.seqLen(alphabet, at);
            @memcpy(buf[n..][0..l], alphabet[at..][0..l]);
            n += l;
        }
        const text = buf[0..n];
        for ([_]Kind{ .gpt2, .smollm, .qwen2, .llama3 }) |kind| {
            var it = Splitter.init(kind, text);
            var rebuilt: usize = 0;
            while (it.next()) |piece| {
                try testing.expect(piece.len > 0);
                try testing.expectEqualStrings(text[rebuilt..][0..piece.len], piece);
                rebuilt += piece.len;
            }
            try testing.expectEqual(text.len, rebuilt);
        }
    }
}
