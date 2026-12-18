//! Byte-level BPE tokenizer built from GGUF metadata (`tokenizer.ggml.*`), following llama.cpp so that its
//! ids can be compared with `llama-tokenize`: special tokens in the text become single ids, the rest is
//! split by a hand-coded pre-tokenizer and merged by BPE. SentencePiece / WordPiece vocabularies are not
//! supported yet (`init` reports `UnsupportedTokenizer`).
//!
//! Deviations from llama.cpp, all for malformed input: merge lines whose operands or result are not in the
//! vocabulary are ignored instead of producing symbols that fall back to bytes, and detokenization passes
//! characters that are not in the byte map through instead of printing `[UNK_BYTE_0x..]`.
const std = @import("std");
const Allocator = std.mem.Allocator;
const gguf = @import("../gguf/gguf.zig");
const bpe = @import("bpe.zig");
const pretok = @import("pretok.zig");
pub const utf8 = @import("utf8.zig");

pub const chat = @import("chat.zig");
pub const stop = @import("stop.zig");
pub const Utf8Stream = utf8.Utf8Stream;

const log = std.log.scoped(.tokenizer);

/// Values of `tokenizer.ggml.token_type`.
const TokenType = enum(u8) { undefined = 0, normal = 1, unknown = 2, control = 3, user_defined = 4, unused = 5, byte = 6, _ };

/// Token texts that end generation (llama.cpp's list). Such a token is treated as a control token.
const eog_texts = [_][]const u8{
    "<|eot_id|>",      "<|eot|>",            "<|im_end|>", "<|end|>",                                         "<|return|>", "<|call|>", "<|flush|>", "<|calls|>",
    "<end_of_turn>",   "<|endoftext|>",      "</s>",       "<|eom_id|>",                                      "<EOT>",      "_<EOT>",   "[EOT]",     "[EOS]",
    "<|end_of_text|>", "<end_of_utterance>", "<eos>",      "<\u{FF5C}end\u{2581}of\u{2581}sentence\u{FF5C}>",
};

pub const Tokenizer = struct {
    n_vocab: u32,
    bos: ?u32,
    eos: ?u32,
    pad: ?u32,
    unk: ?u32,
    /// From `tokenizer.ggml.add_bos_token` / `add_eos_token`; the default is false, except that the
    /// llama3 family adds BOS.
    add_bos: bool,
    add_eos: bool,

    gpa: Allocator,
    pre: pretok.Info,
    /// Token texts as stored (mapped characters, not raw bytes): slices of the GGUF mapping.
    tokens: []const []const u8,
    types: []TokenType,
    eog: []bool,
    token_to_id: std.StringHashMapUnmanaged(u32),
    merges: bpe.Merges,
    /// Unknown / control / user-defined tokens, longest text first: llama.cpp's special-token cache.
    specials: []u32,

    pub const Error = error{ UnsupportedTokenizer, UnsupportedPretokenizer, MissingVocab, OutOfMemory, InvalidToken };

    pub const EncodeOptions = struct {
        /// Add BOS / EOS when the model asks for them.
        add_special: bool = true,
        /// Turn special-token text such as `<|im_start|>` into its id.
        parse_special: bool = true,
    };

    /// `file` must outlive the tokenizer: token texts point into it.
    pub fn init(gpa: Allocator, file: *const gguf.File) Error!Tokenizer {
        const model = file.getString("tokenizer.ggml.model") orelse return error.MissingVocab;
        if (!std.mem.eql(u8, model, "gpt2")) {
            log.warn("unsupported tokenizer model '{s}': only byte-level BPE ('gpt2') is implemented", .{model});
            return error.UnsupportedTokenizer;
        }
        const pre_name = file.getString("tokenizer.ggml.pre") orelse {
            log.warn("the GGUF has no tokenizer.ggml.pre, so the pre-tokenizer is unknown", .{});
            return error.UnsupportedPretokenizer;
        };
        const pre = pretok.lookup(pre_name) orelse {
            log.warn("unsupported pre-tokenizer '{s}'", .{pre_name});
            return error.UnsupportedPretokenizer;
        };
        const tok_arr = file.getArray("tokenizer.ggml.tokens") orelse return error.MissingVocab;
        const merge_arr = file.getArray("tokenizer.ggml.merges") orelse return error.MissingVocab;
        if (tok_arr.elem != .string or merge_arr.elem != .string) return error.MissingVocab;
        if (tok_arr.len == 0 or tok_arr.len >= bpe.none - 1) return error.MissingVocab;
        const n: u32 = @intCast(tok_arr.len);

        const tokens = try gpa.alloc([]const u8, n);
        errdefer gpa.free(tokens);
        const types = try gpa.alloc(TokenType, n);
        errdefer gpa.free(types);
        const eog = try gpa.alloc(bool, n);
        errdefer gpa.free(eog);
        @memset(types, .normal);
        @memset(eog, false);

        var token_to_id: std.StringHashMapUnmanaged(u32) = .empty;
        errdefer token_to_id.deinit(gpa);
        try token_to_id.ensureTotalCapacity(gpa, n);
        var texts = tok_arr.strings();
        for (tokens, 0..) |*slot, id| {
            slot.* = texts.next() orelse return error.MissingVocab;
            if (slot.len > 0) token_to_id.putAssumeCapacity(slot.*, @intCast(id)); // a later duplicate wins
        }
        if (file.getArray("tokenizer.ggml.token_type")) |ta| {
            if (ta.len == n and (ta.elem == .i32 or ta.elem == .u32 or ta.elem == .u8 or ta.elem == .i8)) {
                for (types, 0..) |*ty, i| ty.* = typeAt(ta, i);
            } else log.warn("ignoring tokenizer.ggml.token_type: unexpected length or element type", .{});
        }

        const bos = optionalId(file, "tokenizer.ggml.bos_token_id", n);
        const eos = optionalId(file, "tokenizer.ggml.eos_token_id", n);
        for ([_]?u32{ eos, optionalId(file, "tokenizer.ggml.eot_token_id", n), optionalId(file, "tokenizer.ggml.eom_token_id", n) }) |id| {
            if (id) |i| eog[i] = true;
        }
        // <|end|> ends a turn in most vocabularies but is only a separator in the o200k-harmony ones.
        const harmony = token_to_id.contains("<|end|>") and token_to_id.contains("<|call|>") and
            (token_to_id.contains("<|return|>") or token_to_id.contains("<|flush|>"));
        for (eog_texts) |text| {
            if (harmony and std.mem.eql(u8, text, "<|end|>")) continue;
            const id = token_to_id.get(text) orelse continue;
            eog[id] = true;
            types[id] = .control;
        }

        var special_ids: std.ArrayList(u32) = .empty;
        errdefer special_ids.deinit(gpa);
        for (types, 0..) |ty, id| {
            if ((ty == .unknown or ty == .control or ty == .user_defined) and tokens[id].len > 0) try special_ids.append(gpa, @intCast(id));
        }
        std.mem.sort(u32, special_ids.items, tokens, longerFirst);
        const specials = try special_ids.toOwnedSlice(gpa);
        errdefer gpa.free(specials);

        var merges = try bpe.Merges.init(gpa, &token_to_id, merge_arr.strings(), @intCast(merge_arr.len));
        errdefer merges.deinit(gpa);

        const add_bos = (file.getBool("tokenizer.ggml.add_bos_token") orelse pre.add_bos) and bos != null;
        const add_eos = (file.getBool("tokenizer.ggml.add_eos_token") orelse false) and eos != null;
        return .{
            .n_vocab = n,
            .bos = bos,
            .eos = eos,
            .pad = optionalId(file, "tokenizer.ggml.padding_token_id", n),
            .unk = optionalId(file, "tokenizer.ggml.unknown_token_id", n),
            .add_bos = add_bos,
            .add_eos = add_eos,
            .gpa = gpa,
            .pre = pre,
            .tokens = tokens,
            .types = types,
            .eog = eog,
            .token_to_id = token_to_id,
            .merges = merges,
            .specials = specials,
        };
    }

    pub fn deinit(t: *Tokenizer) void {
        t.merges.deinit(t.gpa);
        t.token_to_id.deinit(t.gpa);
        t.gpa.free(t.specials);
        t.gpa.free(t.eog);
        t.gpa.free(t.types);
        t.gpa.free(t.tokens);
        t.* = undefined;
    }

    /// Append the ids for `text` to `out`: BOS first if `add_special` and `add_bos`, EOS last if
    /// `add_special` and `add_eos`. Invalid UTF-8 is tokenized as U+FFFD per bad byte, like llama.cpp.
    pub fn encode(t: *const Tokenizer, gpa: Allocator, text: []const u8, opts: EncodeOptions, out: *std.ArrayList(u32)) Error!void {
        if (opts.add_special and t.add_bos) if (t.bos) |id| try out.append(gpa, id);
        var w: Work = .{};
        defer w.deinit(gpa);
        try t.partition(gpa, &w, text, opts.parse_special);
        for (w.frags.items) |frag| {
            if (frag.id != bpe.none) {
                try out.append(gpa, frag.id);
                continue;
            }
            const clean = try utf8.sanitize(gpa, text[frag.start..][0..frag.len], &w.clean);
            var pieces = pretok.Splitter.init(t.pre.kind, clean);
            while (pieces.next()) |piece| {
                if (t.pre.ignore_merges) {
                    if (try t.wholeToken(gpa, &w, piece)) |id| {
                        try out.append(gpa, id);
                        continue;
                    }
                }
                try t.merges.encodeWord(gpa, &w.bpe, piece, out);
            }
        }
        if (opts.add_special and t.add_eos) if (t.eos) |id| try out.append(gpa, id);
    }

    /// Append the raw bytes token `id` stands for to `out`: the byte-level mapping is undone for ordinary
    /// tokens, `<0xXX>` byte tokens give their byte, and special tokens give their text.
    pub fn appendTokenBytes(t: *const Tokenizer, gpa: Allocator, id: u32, out: *std.ArrayList(u8)) Error!void {
        if (id >= t.n_vocab) return error.InvalidToken;
        const text = t.tokens[id];
        switch (t.types[id]) {
            .normal, .undefined, _ => {
                var i: usize = 0;
                while (i < text.len) {
                    const c = utf8.decode(text, i);
                    i += c.len;
                    if (bpe.byteOf(c.cp)) |b| {
                        try out.append(gpa, b);
                    } else {
                        try out.appendSlice(gpa, text[i - c.len .. i]); // not a mapped character: keep it
                    }
                }
            },
            .byte => if (byteTokenValue(text)) |b| try out.append(gpa, b) else try out.appendSlice(gpa, text),
            .unknown, .control, .user_defined, .unused => try out.appendSlice(gpa, text),
        }
    }

    /// The vocabulary string of a token, as stored (not un-mapped); empty for an invalid id.
    pub fn tokenText(t: *const Tokenizer, id: u32) []const u8 {
        return if (id < t.n_vocab) t.tokens[id] else "";
    }

    /// True for end-of-generation tokens: the eos / eot / eom ids and the usual end-of-turn token texts.
    pub fn isEog(t: *const Tokenizer, id: u32) bool {
        return id < t.n_vocab and t.eog[id];
    }

    /// True for unknown, control and user-defined tokens (the ones `parse_special` recognises in text).
    pub fn isSpecial(t: *const Tokenizer, id: u32) bool {
        return id < t.n_vocab and (t.types[id] == .unknown or t.types[id] == .control or t.types[id] == .user_defined);
    }

    /// The text of a special token such as BOS or EOS ("" for none): what a chat template writes for `bos_token`.
    pub fn specialText(t: *const Tokenizer, id: ?u32) []const u8 {
        return if (id) |i| t.tokenText(i) else "";
    }

    /// The id whose stored text is exactly `text` (e.g. "<|im_end|>"), if any.
    pub fn tokenId(t: *const Tokenizer, text: []const u8) ?u32 {
        return t.token_to_id.get(text);
    }

    const Frag = struct { start: usize, len: usize, id: u32 };

    /// Working memory of one `encode` call.
    const Work = struct {
        frags: std.ArrayList(Frag) = .empty,
        next: std.ArrayList(Frag) = .empty,
        clean: std.ArrayList(u8) = .empty,
        mapped: std.ArrayList(u8) = .empty,
        bpe: bpe.Scratch = .{},

        fn deinit(w: *Work, gpa: Allocator) void {
            w.frags.deinit(gpa);
            w.next.deinit(gpa);
            w.clean.deinit(gpa);
            w.mapped.deinit(gpa);
            w.bpe.deinit(gpa);
        }
    };

    /// Split `text` into raw fragments and special tokens (llama.cpp's `tokenizer_st_partition`): longer
    /// special tokens claim their occurrences first, and the text around a match is searched again for
    /// the shorter ones.
    fn partition(t: *const Tokenizer, gpa: Allocator, w: *Work, text: []const u8, parse_special: bool) Allocator.Error!void {
        w.frags.clearRetainingCapacity();
        try w.frags.append(gpa, .{ .start = 0, .len = text.len, .id = bpe.none });
        if (text.len == 0 or t.specials.len == 0) return;
        // A token can only occur if every pair of adjacent bytes in it occurs in the text. One pass over
        // the text lets most tokens be rejected without scanning the whole text for each of them.
        var pairs = std.StaticBitSet(1 << 16).initEmpty();
        var prev: usize = text[0];
        for (text[1..]) |c| {
            pairs.set(prev << 8 | c);
            prev = c;
        }
        for (t.specials) |id| {
            const s = t.tokens[id];
            // Control and unknown tokens stay plain text unless the caller asked to parse them.
            if (!parse_special and t.types[id] != .user_defined) continue;
            if (!hasAllPairs(&pairs, s)) continue;
            if (std.mem.find(u8, text, s) == null) continue;
            w.next.clearRetainingCapacity();
            for (w.frags.items) |frag| {
                if (frag.id != bpe.none) {
                    try w.next.append(gpa, frag);
                    continue;
                }
                const end = frag.start + frag.len;
                var off = frag.start;
                while (std.mem.findPos(u8, text[0..end], off, s)) |at| {
                    if (at > off) try w.next.append(gpa, .{ .start = off, .len = at - off, .id = bpe.none });
                    try w.next.append(gpa, .{ .start = at, .len = 0, .id = id });
                    off = at + s.len;
                }
                if (off < end) try w.next.append(gpa, .{ .start = off, .len = end - off, .id = bpe.none });
            }
            std.mem.swap(std.ArrayList(Frag), &w.frags, &w.next);
        }
    }

    /// Whether every pair of adjacent bytes of `s` is set in `pairs`; a necessary condition for `s` to
    /// occur in the text the set was built from.
    fn hasAllPairs(pairs: *const std.StaticBitSet(1 << 16), s: []const u8) bool {
        if (s.len < 2) return true;
        for (s[0 .. s.len - 1], s[1..]) |a, b| {
            if (!pairs.isSet(@as(usize, a) << 8 | b)) return false;
        }
        return true;
    }

    /// For `ignore_merges` vocabularies: the id of the whole pre-token if it is a vocabulary entry.
    fn wholeToken(t: *const Tokenizer, gpa: Allocator, w: *Work, word: []const u8) Allocator.Error!?u32 {
        w.mapped.clearRetainingCapacity();
        for (word) |b| {
            var buf: [2]u8 = undefined;
            try w.mapped.appendSlice(gpa, bpe.mappedChar(b, &buf));
        }
        return t.token_to_id.get(w.mapped.items);
    }
};

fn longerFirst(tokens: []const []const u8, a: u32, b: u32) bool {
    const la = tokens[a].len;
    const lb = tokens[b].len;
    return la > lb or (la == lb and a < b);
}

fn optionalId(file: *const gguf.File, key: []const u8, n_vocab: u32) ?u32 {
    const id = file.getInt(u32, key) orelse return null;
    return if (id < n_vocab) id else null;
}

fn typeAt(a: gguf.Array, i: usize) TokenType {
    const v: i64 = switch (a.elem) {
        .i32 => a.get(i32, i),
        .u32 => a.get(u32, i),
        .u8 => a.get(u8, i),
        else => a.get(i8, i),
    };
    return if (v >= 0 and v <= 255) @enumFromInt(@as(u8, @intCast(v))) else .normal;
}

/// The byte of a `<0xXX>` token text.
fn byteTokenValue(text: []const u8) ?u8 {
    if (text.len != 6 or !std.mem.startsWith(u8, text, "<0x") or text[5] != '>') return null;
    return std.fmt.parseInt(u8, text[3..5], 16) catch null;
}

test {
    _ = bpe;
    _ = chat;
    _ = stop;
    _ = pretok;
    _ = utf8;
    _ = @import("unicode_tables.zig");
    _ = @import("tokenizer_test.zig");
}
