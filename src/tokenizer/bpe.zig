//! Byte-level BPE (GPT-2 family): the byte <-> unicode map, the merge table and the merge loop.
//!
//! A pre-token is merged on token ids: every byte starts as the vocabulary id of its mapped character,
//! then the adjacent pair with the lowest merge rank (leftmost on ties) is merged until none is left.
//! A doubly linked list plus a binary heap keep this O(n log n), so a 100 KB word costs milliseconds.
const std = @import("std");
const Allocator = std.mem.Allocator;

/// "No vocabulary entry".
pub const none: u32 = std.math.maxInt(u32);
/// Marks a symbol that was merged into its left neighbour.
const removed: u32 = none - 1;
const nil: u32 = std.math.maxInt(u32);

/// GPT-2 `bytes_to_unicode`: printable Latin-1 bytes map to themselves, the other 68 to U+0100.. in order.
pub const byte_to_cp: [256]u16 = blk: {
    var t: [256]u16 = undefined;
    var next: u16 = 256;
    for (&t, 0..) |*cp, b| {
        const printable = (b >= 33 and b <= 126) or (b >= 161 and b <= 172) or b >= 174;
        cp.* = if (printable) @as(u16, @intCast(b)) else next;
        if (!printable) next += 1;
    }
    break :blk t;
};

const cp_limit = 324; // largest mapped code point is 323

const cp_to_byte: [cp_limit]i16 = blk: {
    var t = [_]i16{-1} ** cp_limit;
    for (byte_to_cp, 0..) |cp, b| t[cp] = @intCast(b);
    break :blk t;
};

/// The byte a mapped code point stands for, or null if `cp` is not one of the 256 mapped characters.
pub fn byteOf(cp: u32) ?u8 {
    if (cp >= cp_limit) return null;
    const b = cp_to_byte[cp];
    return if (b < 0) null else @as(u8, @intCast(b));
}

/// UTF-8 of the mapped character of byte `b` (1 or 2 bytes).
pub fn mappedChar(b: u8, buf: *[2]u8) []const u8 {
    const cp = byte_to_cp[b];
    if (cp < 0x80) {
        buf[0] = @intCast(cp);
        return buf[0..1];
    }
    buf[0] = @intCast(0xC0 | (cp >> 6));
    buf[1] = @intCast(0x80 | (cp & 0x3F));
    return buf[0..2];
}

pub const Merge = struct { rank: u32, result: u32 };

fn pairKey(left: u32, right: u32) u64 {
    return (@as(u64, left) << 32) | right;
}

pub const Merges = struct {
    map: std.AutoHashMapUnmanaged(u64, Merge) = .empty,
    /// Vocabulary id of each byte's mapped character, `none` when the vocabulary lacks it.
    byte_id: [256]u32 = @splat(none),

    pub fn deinit(m: *Merges, gpa: Allocator) void {
        m.map.deinit(gpa);
    }

    /// `lines` yields the `tokenizer.ggml.merges` strings ("left right"; rank = line index) and `n_lines`
    /// is their count. Lines whose parts or concatenation are missing from `vocab` can never fire and
    /// are dropped; for a repeated pair the earliest line wins, as in llama.cpp.
    pub fn init(gpa: Allocator, vocab: *const std.StringHashMapUnmanaged(u32), lines: anytype, n_lines: usize) Allocator.Error!Merges {
        var m: Merges = .{};
        errdefer m.deinit(gpa);
        for (&m.byte_id, 0..) |*id, b| {
            var buf: [2]u8 = undefined;
            id.* = vocab.get(mappedChar(@intCast(b), &buf)) orelse none;
        }
        try m.map.ensureTotalCapacity(gpa, @intCast(n_lines));
        var joined: std.ArrayList(u8) = .empty;
        defer joined.deinit(gpa);
        var it = lines;
        var rank: u32 = 0;
        while (it.next()) |line| : (rank += 1) {
            const sp = std.mem.findScalarPos(u8, line, 1, ' ') orelse continue;
            const left = vocab.get(line[0..sp]) orelse continue;
            const right = vocab.get(line[sp + 1 ..]) orelse continue;
            joined.clearRetainingCapacity();
            try joined.appendSlice(gpa, line[0..sp]);
            try joined.appendSlice(gpa, line[sp + 1 ..]);
            const result = vocab.get(joined.items) orelse continue;
            const slot = m.map.getOrPutAssumeCapacity(pairKey(left, right));
            if (!slot.found_existing) slot.value_ptr.* = .{ .rank = rank, .result = result };
        }
        return m;
    }

    /// Append the tokens of one pre-token (raw bytes, not yet mapped) to `out`. A byte whose mapped
    /// character is not in the vocabulary is dropped, as llama.cpp does.
    pub fn encodeWord(m: *const Merges, gpa: Allocator, sc: *Scratch, word: []const u8, out: *std.ArrayList(u32)) Allocator.Error!void {
        if (word.len == 0) return;
        if (word.len >= removed) return error.OutOfMemory;
        try out.ensureUnusedCapacity(gpa, word.len);
        if (word.len == 1) {
            const id = m.byte_id[word[0]];
            if (id != none) out.appendAssumeCapacity(id);
            return;
        }
        sc.syms.clearRetainingCapacity();
        sc.heap.clearRetainingCapacity();
        try sc.syms.ensureTotalCapacity(gpa, word.len);
        const last = word.len - 1;
        for (word, 0..) |b, i| sc.syms.appendAssumeCapacity(.{
            .id = m.byte_id[b],
            .prev = if (i == 0) nil else @intCast(i - 1),
            .next = if (i == last) nil else @intCast(i + 1),
        });
        const syms = sc.syms.items;
        for (1..word.len) |i| try m.queue(gpa, sc, @intCast(i - 1), @intCast(i));
        while (sc.pop()) |bg| {
            const l = &syms[bg.left];
            const r = &syms[bg.right];
            if (l.id != bg.left_id or r.id != bg.right_id) continue; // stale: one side was merged since
            l.id = bg.result;
            r.id = removed;
            l.next = r.next;
            if (r.next != nil) syms[r.next].prev = bg.left;
            try m.queue(gpa, sc, l.prev, bg.left);
            try m.queue(gpa, sc, bg.left, l.next);
        }
        var i: u32 = 0;
        while (i != nil) : (i = syms[i].next) {
            if (syms[i].id != none) out.appendAssumeCapacity(syms[i].id);
        }
    }

    fn queue(m: *const Merges, gpa: Allocator, sc: *Scratch, left: u32, right: u32) Allocator.Error!void {
        if (left == nil or right == nil) return;
        const lid = sc.syms.items[left].id;
        const rid = sc.syms.items[right].id;
        if (lid >= removed or rid >= removed) return;
        const merge = m.map.get(pairKey(lid, rid)) orelse return;
        try sc.push(gpa, .{ .rank = merge.rank, .left = left, .right = right, .left_id = lid, .right_id = rid, .result = merge.result });
    }
};

const Sym = struct { id: u32, prev: u32, next: u32 };

const Bigram = struct {
    rank: u32,
    left: u32,
    right: u32,
    /// Token ids of both symbols when the pair was queued; the pair is stale once either changed.
    left_id: u32,
    right_id: u32,
    result: u32,

    fn before(a: Bigram, b: Bigram) bool {
        return a.rank < b.rank or (a.rank == b.rank and a.left < b.left);
    }
};

/// Reusable working memory for `encodeWord`.
pub const Scratch = struct {
    syms: std.ArrayList(Sym) = .empty,
    heap: std.ArrayList(Bigram) = .empty,

    pub fn deinit(sc: *Scratch, gpa: Allocator) void {
        sc.syms.deinit(gpa);
        sc.heap.deinit(gpa);
    }

    fn push(sc: *Scratch, gpa: Allocator, x: Bigram) Allocator.Error!void {
        try sc.heap.append(gpa, x);
        const h = sc.heap.items;
        var i = h.len - 1;
        while (i > 0) {
            const parent = (i - 1) / 2;
            if (!h[i].before(h[parent])) break;
            std.mem.swap(Bigram, &h[i], &h[parent]);
            i = parent;
        }
    }

    fn pop(sc: *Scratch) ?Bigram {
        const h = sc.heap.items;
        if (h.len == 0) return null;
        const top = h[0];
        h[0] = h[h.len - 1];
        sc.heap.items.len -= 1;
        const n = sc.heap.items.len;
        var i: usize = 0;
        while (true) {
            var best = i;
            const l = 2 * i + 1;
            if (l < n and h[l].before(h[best])) best = l;
            if (l + 1 < n and h[l + 1].before(h[best])) best = l + 1;
            if (best == i) break;
            std.mem.swap(Bigram, &h[i], &h[best]);
            i = best;
        }
        return top;
    }
};

const testing = std.testing;

test "byte map is a bijection onto 256 distinct code points" {
    var seen = std.StaticBitSet(cp_limit).initEmpty();
    for (byte_to_cp, 0..) |cp, b| {
        try testing.expect(!seen.isSet(cp));
        seen.set(cp);
        try testing.expectEqual(b, @as(usize, byteOf(cp).?));
    }
    try testing.expectEqual(@as(usize, 256), seen.count());
    try testing.expectEqual(@as(u16, 0x120), byte_to_cp[' ']); // Ġ
    try testing.expectEqual(@as(u16, 0x10A), byte_to_cp['\n']); // Ċ
    try testing.expectEqual(@as(u16, 'A'), byte_to_cp['A']);
    try testing.expectEqual(@as(u16, 0xE9), byte_to_cp[0xE9]);
    try testing.expectEqual(@as(u16, 0x143), byte_to_cp[0xAD]); // the last remapped byte
    try testing.expectEqual(@as(?u8, null), byteOf(0x20));
    try testing.expectEqual(@as(?u8, null), byteOf(0x144));
    var buf: [2]u8 = undefined;
    try testing.expectEqualStrings("\xC4\xA0", mappedChar(' ', &buf));
    try testing.expectEqualStrings("a", mappedChar('a', &buf));
}

const Lines = struct {
    items: []const []const u8,
    i: usize = 0,

    fn next(l: *Lines) ?[]const u8 {
        if (l.i == l.items.len) return null;
        l.i += 1;
        return l.items[l.i - 1];
    }
};

/// A vocabulary of the 256 mapped characters (ids 0..255, in byte order) plus `extra` tokens (ids 256..).
fn toyVocab(arena: Allocator, extra: []const []const u8) !std.StringHashMapUnmanaged(u32) {
    var v: std.StringHashMapUnmanaged(u32) = .empty;
    for (0..256) |b| {
        const buf = try arena.alloc(u8, 2);
        try v.put(arena, try arena.dupe(u8, mappedChar(@intCast(b), buf[0..2])), @intCast(b));
    }
    for (extra, 256..) |s, id| try v.put(arena, s, @intCast(id));
    return v;
}

fn expectWord(m: *const Merges, word: []const u8, want: []const u32) !void {
    var sc: Scratch = .{};
    defer sc.deinit(testing.allocator);
    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(testing.allocator);
    try m.encodeWord(testing.allocator, &sc, word, &out);
    try testing.expectEqualSlices(u32, want, out.items);
}

test "merges apply by rank, leftmost first, and skip stale pairs" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    // 256 he, 257 ll, 258 hell, 259 hello, 260 ab, 261 abab, 262 aa
    const vocab = try toyVocab(arena, &.{ "he", "ll", "hell", "hello", "ab", "abab", "aa" });
    const lines: Lines = .{ .items = &.{ "h e", "l l", "he ll", "hell o", "a b", "ab ab", "a a", "a a" } };
    var m = try Merges.init(testing.allocator, &vocab, lines, lines.items.len);
    defer m.deinit(testing.allocator);
    try expectWord(&m, "hello", &.{259});
    try expectWord(&m, "hell", &.{258});
    try expectWord(&m, "help", &.{ 256, 'l', 'p' });
    try expectWord(&m, "abab", &.{261});
    try expectWord(&m, "aaa", &.{ 262, 'a' }); // leftmost pair first; the overlapping pair is stale
    try expectWord(&m, "x", &.{'x'});
    try expectWord(&m, "", &.{});
    try expectWord(&m, "\n ", &.{ '\n', ' ' }); // in this vocabulary a byte's id is its value
}

test "earliest line wins for a repeated pair; unusable lines are dropped" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const vocab = try toyVocab(arena, &.{ "ab", "abc" });
    const lines: Lines = .{ .items = &.{ "a b", "a b", "b c", "ab c", "nospace", "a zz" } };
    var m = try Merges.init(testing.allocator, &vocab, lines, lines.items.len);
    defer m.deinit(testing.allocator);
    try testing.expectEqual(@as(u32, 0), m.map.get(pairKey('a', 'b')).?.rank);
    try testing.expect(m.map.get(pairKey('b', 'c')) == null); // "bc" is not a token
    try testing.expectEqual(@as(u32, 3), m.map.get(pairKey(256, 'c')).?.rank);
    try expectWord(&m, "abc", &.{257});
}

test "a very long word is not quadratic" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const vocab = try toyVocab(arena, &.{ "aa", "aaaa" });
    const lines: Lines = .{ .items = &.{ "a a", "aa aa" } };
    var m = try Merges.init(testing.allocator, &vocab, lines, lines.items.len);
    defer m.deinit(testing.allocator);
    const word = try testing.allocator.alloc(u8, 200_000);
    defer testing.allocator.free(word);
    @memset(word, 'a');
    var sc: Scratch = .{};
    defer sc.deinit(testing.allocator);
    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(testing.allocator);
    try m.encodeWord(testing.allocator, &sc, word, &out);
    try testing.expectEqual(@as(usize, 50_000), out.items.len);
    try testing.expectEqual(@as(u32, 257), out.items[0]);
}
