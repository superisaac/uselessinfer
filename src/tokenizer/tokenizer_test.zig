//! Tests for tokenizer.zig: a toy byte-level BPE vocabulary written with `gguf.Writer`, plus (when
//! USELESSINFER_MODELS names a directory with the models) reference ids taken from `llama-tokenize`.
const std = @import("std");
const Allocator = std.mem.Allocator;
const gguf = @import("../gguf/gguf.zig");
const bpe = @import("bpe.zig");
const Tokenizer = @import("tokenizer.zig").Tokenizer;

const testing = std.testing;

const Extra = struct { text: []const u8, ty: i32 = 1 };

const ToyOptions = struct {
    model: []const u8 = "gpt2",
    pre: ?[]const u8 = "gpt2",
    bos: ?u32 = null,
    eos: ?u32 = null,
    add_bos: ?bool = null,
    add_eos: ?bool = null,
};

/// A byte-level BPE vocabulary as GGUF bytes: ids 0..255 are the mapped bytes (a byte's id is its value),
/// the `extra` tokens follow from id 256.
fn toyGguf(gpa: Allocator, extra: []const Extra, merges: []const []const u8, o: ToyOptions) ![]u8 {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const texts = try arena.alloc([]const u8, 256 + extra.len);
    const types = try arena.alloc(i32, 256 + extra.len);
    for (0..256) |b| {
        const buf = try arena.alloc(u8, 2);
        texts[b] = try arena.dupe(u8, bpe.mappedChar(@intCast(b), buf[0..2]));
        types[b] = 1;
    }
    for (extra, 256..) |e, i| {
        texts[i] = e.text;
        types[i] = e.ty;
    }
    var w = try gguf.Writer.init(gpa, 32);
    defer w.deinit();
    try w.addString("general.architecture", "llama");
    try w.addString("tokenizer.ggml.model", o.model);
    if (o.pre) |p| try w.addString("tokenizer.ggml.pre", p);
    try w.addStringArray("tokenizer.ggml.tokens", texts);
    try w.addI32Array("tokenizer.ggml.token_type", types);
    try w.addStringArray("tokenizer.ggml.merges", merges);
    if (o.bos) |v| try w.addU32("tokenizer.ggml.bos_token_id", v);
    if (o.eos) |v| try w.addU32("tokenizer.ggml.eos_token_id", v);
    if (o.add_bos) |v| try w.addBool("tokenizer.ggml.add_bos_token", v);
    if (o.add_eos) |v| try w.addBool("tokenizer.ggml.add_eos_token", v);
    return w.finish();
}

/// A toy GGUF, its parsed file and the tokenizer on top of it, torn down together.
const Toy = struct {
    bytes: []u8,
    file: gguf.File,
    tok: Tokenizer,

    fn init(extra: []const Extra, merges: []const []const u8, o: ToyOptions) !*Toy {
        const toy = try testing.allocator.create(Toy);
        errdefer testing.allocator.destroy(toy);
        toy.bytes = try toyGguf(testing.allocator, extra, merges, o);
        errdefer testing.allocator.free(toy.bytes);
        toy.file = try gguf.File.parse(testing.allocator, toy.bytes);
        errdefer toy.file.close(testing.io);
        toy.tok = try Tokenizer.init(testing.allocator, &toy.file);
        return toy;
    }

    fn deinit(toy: *Toy) void {
        toy.tok.deinit();
        toy.file.close(testing.io);
        testing.allocator.free(toy.bytes);
        testing.allocator.destroy(toy);
    }

    fn expectIds(toy: *const Toy, text: []const u8, opts: Tokenizer.EncodeOptions, want: []const u32) !void {
        var out: std.ArrayList(u32) = .empty;
        defer out.deinit(testing.allocator);
        try toy.tok.encode(testing.allocator, text, opts, &out);
        try testing.expectEqualSlices(u32, want, out.items);
    }

    fn roundTrip(toy: *const Toy, text: []const u8) !void {
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(testing.allocator);
        try toy.tok.encode(testing.allocator, text, .{ .add_special = false }, &ids);
        var bytes: std.ArrayList(u8) = .empty;
        defer bytes.deinit(testing.allocator);
        for (ids.items) |id| try toy.tok.appendTokenBytes(testing.allocator, id, &bytes);
        try testing.expectEqualStrings(text, bytes.items);
    }
};

// ids: he 256, ll 257, hell 258, hello 259, Ġw 260, or 261, Ġwor 262, ld 263, Ġworld 264
const hello_extra = [_]Extra{
    .{ .text = "he" }, .{ .text = "ll" },         .{ .text = "hell" }, .{ .text = "hello" },        .{ .text = "\u{120}w" },
    .{ .text = "or" }, .{ .text = "\u{120}wor" }, .{ .text = "ld" },   .{ .text = "\u{120}world" },
};
const hello_merges = [_][]const u8{ "h e", "l l", "he ll", "hell o", "\u{120} w", "o r", "\u{120}w or", "l d", "\u{120}wor ld" };

test "encode splits into pre-tokens and merges each one" {
    const toy = try Toy.init(&hello_extra, &hello_merges, .{});
    defer toy.deinit();
    try toy.expectIds("hello world", .{}, &.{ 259, 264 });
    try toy.expectIds("hello  world", .{}, &.{ 259, ' ', 264 }); // the double space splits off one space
    try toy.expectIds("hellos", .{}, &.{ 259, 's' });
    try toy.expectIds("", .{}, &.{});
    try toy.expectIds("hi!", .{}, &.{ 'h', 'i', '!' });
}

test "BOS and EOS follow the metadata" {
    const extra = [_]Extra{ .{ .text = "<s>", .ty = 3 }, .{ .text = "</s>", .ty = 3 } };
    {
        const toy = try Toy.init(&extra, &.{}, .{ .bos = 256, .eos = 257, .add_bos = true, .add_eos = true });
        defer toy.deinit();
        try toy.expectIds("a", .{}, &.{ 256, 'a', 257 });
        try toy.expectIds("a", .{ .add_special = false }, &.{'a'});
        try toy.expectIds("", .{}, &.{ 256, 257 });
    }
    {
        const toy = try Toy.init(&extra, &.{}, .{ .bos = 256, .eos = 257 }); // BPE defaults: neither
        defer toy.deinit();
        try toy.expectIds("a", .{}, &.{'a'});
        try testing.expect(!toy.tok.add_bos and !toy.tok.add_eos);
    }
    {
        const toy = try Toy.init(&extra, &.{}, .{ .add_bos = true }); // asked for BOS but there is none
        defer toy.deinit();
        try toy.expectIds("a", .{}, &.{'a'});
    }
}

test "special tokens: longest first, parse_special switch, user-defined always split" {
    const extra = [_]Extra{
        .{ .text = "<|im_start|>", .ty = 3 }, // 256
        .{ .text = "<|im_end|>", .ty = 3 }, // 257
        .{ .text = "<|e|>", .ty = 4 }, // 258
        .{ .text = "<|e|>x", .ty = 4 }, // 259
        .{ .text = "<unk>", .ty = 2 }, // 260
        .{ .text = "<plain>", .ty = 1 }, // 261
    };
    const toy = try Toy.init(&extra, &.{}, .{});
    defer toy.deinit();
    try toy.expectIds("<|im_start|><|im_end|>", .{}, &.{ 256, 257 });
    try toy.expectIds("a<|im_start|>b", .{}, &.{ 'a', 256, 'b' });
    try toy.expectIds("<|e|>xyz", .{}, &.{ 259, 'y', 'z' }); // the longer token wins
    try toy.expectIds("<|e|>yz", .{}, &.{ 258, 'y', 'z' });
    try toy.expectIds("<unk>", .{}, &.{260});
    try toy.expectIds("<plain>", .{}, &.{ '<', 'p', 'l', 'a', 'i', 'n', '>' }); // a normal token is just text
    // without parse_special only user-defined tokens are split off
    try toy.expectIds("<|im_start|>", .{ .parse_special = false }, &.{ '<', '|', 'i', 'm', '_', 's', 't', 'a', 'r', 't', '|', '>' });
    try toy.expectIds("<|e|>", .{ .parse_special = false }, &.{258});
    try testing.expect(toy.tok.isSpecial(256) and toy.tok.isSpecial(258) and !toy.tok.isSpecial(261));
    try testing.expectEqual(@as(?u32, 257), toy.tok.tokenId("<|im_end|>"));
    try testing.expectEqual(@as(?u32, null), toy.tok.tokenId("nope"));
}

test "a special token whose byte pairs all occur in the text, but not the token, stays plain text" {
    const extra = [_]Extra{.{ .text = "<|im_start|>", .ty = 3 }};
    const toy = try Toy.init(&extra, &.{}, .{});
    defer toy.deinit();
    const plain = [_]u32{ '<', '|', 'i', 'm', '_', 's', ' ', 's', 't', 'a', 'r', 't', '|', '>' };
    try toy.expectIds("<|im_s start|>", .{}, &plain);
    try toy.expectIds("<|im_s start|><|im_start|>", .{}, &(plain ++ [_]u32{256}));
    try toy.expectIds("<|im_start|><|im_s start|>", .{}, &([_]u32{256} ++ plain));
}

test "end-of-generation tokens" {
    // <|im_end|> is typed NORMAL here, as some converters do; llama.cpp promotes it to a control token.
    const extra = [_]Extra{ .{ .text = "<|im_end|>" }, .{ .text = "<|endoftext|>", .ty = 3 }, .{ .text = "<other>", .ty = 3 }, .{ .text = "<eosx>", .ty = 3 } };
    const toy = try Toy.init(&extra, &.{}, .{ .eos = 259 });
    defer toy.deinit();
    try testing.expect(toy.tok.isEog(256) and toy.tok.isEog(257));
    try testing.expect(!toy.tok.isEog(258) and toy.tok.isEog(259)); // 259 is eos
    try testing.expect(!toy.tok.isEog('a') and !toy.tok.isEog(100_000));
    try toy.expectIds("<|im_end|>", .{}, &.{256});
    try toy.expectIds("<|im_end|>", .{ .parse_special = false }, &.{ '<', '|', 'i', 'm', '_', 'e', 'n', 'd', '|', '>' });
}

test "the harmony vocabulary does not end a turn at <|end|>" {
    const extra = [_]Extra{ .{ .text = "<|end|>", .ty = 3 }, .{ .text = "<|call|>", .ty = 3 }, .{ .text = "<|return|>", .ty = 3 } };
    const toy = try Toy.init(&extra, &.{}, .{});
    defer toy.deinit();
    try testing.expect(!toy.tok.isEog(256) and toy.tok.isEog(257) and toy.tok.isEog(258));
}

test "invalid UTF-8 is tokenized as U+FFFD per bad byte, like llama.cpp" {
    const toy = try Toy.init(&.{}, &.{}, .{});
    defer toy.deinit();
    // U+FFFD is EF BF BD; every byte has its own token in this vocabulary.
    try toy.expectIds("a\xFFb", .{}, &.{ 'a', 0xEF, 0xBF, 0xBD, 'b' });
    try toy.expectIds("\xF0\x9F\x98x", .{}, &.{ 0xEF, 0xBF, 0xBD, 0xEF, 0xBF, 0xBD, 0xEF, 0xBF, 0xBD, 'x' });
    try toy.expectIds("a\xED\xA0\x80b", .{}, &.{ 'a', 0xED, 0xA0, 0x80, 'b' }); // an encoded surrogate passes
    try toy.expectIds("a\x00b", .{}, &.{ 'a', 0, 'b' });
}

test "ignore_merges (llama3 family) emits a whole pre-token that is a vocabulary entry" {
    const extra = [_]Extra{ .{ .text = "ab" }, .{ .text = "<s>", .ty = 3 } }; // "ab" has no merge line
    {
        const toy = try Toy.init(&extra, &.{}, .{ .pre = "llama-bpe", .bos = 257 });
        defer toy.deinit();
        try toy.expectIds("ab", .{}, &.{ 257, 256 }); // BOS by default for llama3, then the whole word
        try toy.expectIds("ab", .{ .add_special = false }, &.{256});
    }
    {
        const toy = try Toy.init(&extra, &.{}, .{ .pre = "gpt2", .bos = 257 });
        defer toy.deinit();
        try toy.expectIds("ab", .{}, &.{ 'a', 'b' });
    }
}

test "detokenization undoes the byte mapping" {
    const toy = try Toy.init(&hello_extra, &hello_merges, .{});
    defer toy.deinit();
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(testing.allocator);
    try toy.tok.appendTokenBytes(testing.allocator, 264, &out);
    try testing.expectEqualStrings(" world", out.items);
    try testing.expectEqualStrings("\u{120}world", toy.tok.tokenText(264));
    try testing.expectEqual(@as(usize, 0), toy.tok.tokenText(5000).len);
    try testing.expectError(error.InvalidToken, toy.tok.appendTokenBytes(testing.allocator, 5000, &out));
    for ([_][]const u8{ "hello world", "caf\u{E9} \u{65E5}\u{672C}\u{8A9E} \u{1F600}!", "tab\there\r\n\n", "\x00\x01\x7F" }) |text| try toy.roundTrip(text);
}

test "special and byte tokens detokenize to their text or byte" {
    const extra = [_]Extra{ .{ .text = "<|im_end|>", .ty = 3 }, .{ .text = "<0x41>", .ty = 6 }, .{ .text = "<0xZZ>", .ty = 6 } };
    const toy = try Toy.init(&extra, &.{}, .{});
    defer toy.deinit();
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(testing.allocator);
    for ([_]u32{ 256, 257, 258 }) |id| try toy.tok.appendTokenBytes(testing.allocator, id, &out);
    try testing.expectEqualStrings("<|im_end|>A<0xZZ>", out.items);
}

test "init rejects what it cannot tokenize" {
    const old_level = testing.log_level; // init logs which vocabulary it refused; keep the test output clean
    testing.log_level = .err;
    defer testing.log_level = old_level;
    try testing.expectError(error.UnsupportedTokenizer, Toy.init(&.{}, &.{}, .{ .model = "llama" }));
    try testing.expectError(error.UnsupportedPretokenizer, Toy.init(&.{}, &.{}, .{ .pre = "no-such-pre" }));
    try testing.expectError(error.UnsupportedPretokenizer, Toy.init(&.{}, &.{}, .{ .pre = null }));
}

fn openModel(name: []const u8) !gguf.File {
    const dir = testing.environ.getPosix("USELESSINFER_MODELS") orelse return error.SkipZigTest;
    const path = try std.fmt.allocPrint(testing.allocator, "{s}/{s}", .{ dir, name });
    defer testing.allocator.free(path);
    return gguf.File.open(testing.allocator, testing.io, path) catch |err| switch (err) {
        error.FileNotFound => error.SkipZigTest,
        else => err,
    };
}

fn expectModelIds(t: *const Tokenizer, text: []const u8, want: []const u32) !void {
    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(testing.allocator);
    try t.encode(testing.allocator, text, .{}, &out);
    try testing.expectEqualSlices(u32, want, out.items);
}

test "SmolLM2 matches llama-tokenize" {
    var f = try openModel("SmolLM2-135M-Instruct-Q8_0.gguf");
    defer f.close(testing.io);
    var t = try Tokenizer.init(testing.allocator, &f);
    defer t.deinit();
    try testing.expectEqual(@as(u32, 49152), t.n_vocab);
    try expectModelIds(&t, "The capital of France is", &.{ 504, 3575, 282, 4649, 314 });
    try expectModelIds(&t, "Hello <|im_start|>user 1234567", &.{ 19556, 216, 1, 4093, 216, 33, 34, 35, 36, 37, 38, 39 });
    try expectModelIds(&t, "", &.{});
    try testing.expect(t.isEog(2) and t.isEog(0));
}

test "OLMoE matches llama-tokenize" {
    var f = try openModel("olmoe-1b-7b-0924-instruct-q4_0.gguf");
    defer f.close(testing.io);
    var t = try Tokenizer.init(testing.allocator, &f);
    defer t.deinit();
    try expectModelIds(&t, "Hello world", &.{ 12092, 1533 });
}

/// The bytes of one of llama.cpp's public vocab-only files (`ggml-vocab-*.gguf`) from USELESSINFER_MODELS. They
/// have no tensors and end right after the metadata.
fn readVocabFile(name: []const u8) ![]u8 {
    const dir = testing.environ.getPosix("USELESSINFER_MODELS") orelse return error.SkipZigTest;
    const path = try std.fmt.allocPrint(testing.allocator, "{s}/{s}", .{ dir, name });
    defer testing.allocator.free(path);
    return std.Io.Dir.cwd().readFileAlloc(testing.io, path, testing.allocator, .limited(1 << 28)) catch |err| switch (err) {
        error.FileNotFound => error.SkipZigTest,
        else => err,
    };
}

const VocabCase = struct { text: []const u8, ids: []const u32 };

fn expectVocabCases(file_name: []const u8, cases: []const VocabCase) !void {
    const bytes = try readVocabFile(file_name);
    defer testing.allocator.free(bytes);
    var f = try gguf.File.parse(testing.allocator, bytes);
    defer f.close(testing.io);
    var t = try Tokenizer.init(testing.allocator, &f);
    defer t.deinit();
    for (cases) |c| try expectModelIds(&t, c.text, c.ids);
}

const jp_emoji = "\u{65E5}\u{672C}\u{8A9E}\u{306E}\u{30C6}\u{30AD}\u{30B9}\u{30C8} \u{1F600}\u{1F44D}\u{1F3FD}";
const chat_text = "<|im_start|>user\nhi<|im_end|>\n<|begin_of_text|>x<|eot_id|><|endoftext|>";

// The ids below come from llama-tokenize run on llama.cpp's public vocab-only test files.
test "llama3 pre-tokenizer (llama-bpe) matches llama-tokenize" {
    try expectVocabCases("ggml-vocab-llama-bpe.gguf", &.{
        .{ .text = "Hello, world! 12345 it's", .ids = &.{ 128000, 9906, 11, 1917, 0, 220, 4513, 1774, 433, 596 } },
        .{ .text = "  leading spaces and\ttabs\n\nnew  lines  ", .ids = &.{ 128000, 220, 6522, 12908, 323, 3324, 3518, 271, 943, 220, 5238, 256 } },
        .{ .text = "I'M DON'T 1234567890 (foo_bar) \"quoted\"", .ids = &.{ 128000, 40, 28703, 45373, 17773, 220, 4513, 10961, 16474, 15, 320, 8134, 14725, 8, 330, 64825, 1 } },
        .{ .text = jp_emoji, .ids = &.{ 128000, 102433, 102158, 16144, 57933, 62903, 71634, 91416, 9468, 239, 235, 9468, 237, 121 } },
        .{ .text = chat_text, .ids = &.{ 128000, 27, 91, 318, 5011, 91, 29, 882, 198, 6151, 27, 91, 318, 6345, 91, 397, 128000, 87, 128009, 27, 91, 8862, 728, 428, 91, 29 } },
    });
}

test "qwen2 pre-tokenizer matches llama-tokenize" {
    try expectVocabCases("ggml-vocab-qwen2.gguf", &.{
        .{ .text = "Hello, world! 12345 it's", .ids = &.{ 9707, 11, 1879, 0, 220, 16, 17, 18, 19, 20, 432, 594 } },
        .{ .text = "  leading spaces and\ttabs\n\nnew  lines  ", .ids = &.{ 220, 6388, 12621, 323, 3244, 3435, 271, 931, 220, 5128, 256 } },
        .{ .text = "I'M DON'T 1234567890 (foo_bar) \"quoted\"", .ids = &.{ 40, 27603, 44273, 17323, 220, 16, 17, 18, 19, 20, 21, 22, 23, 24, 15, 320, 7975, 14388, 8, 330, 63725, 1 } },
        .{ .text = jp_emoji, .ids = &.{ 101059, 102819, 15767, 56833, 61803, 70534, 90316, 144349, 145375 } },
        .{ .text = chat_text, .ids = &.{ 151644, 872, 198, 6023, 151645, 198, 27, 91, 7265, 3575, 4326, 91, 29, 87, 27, 91, 68, 354, 842, 91, 29, 151643 } },
    });
}

test "starcoder (smollm pre-tokenizer) matches llama-tokenize" {
    try expectVocabCases("ggml-vocab-starcoder.gguf", &.{
        .{ .text = "Hello, world! 12345 it's", .ids = &.{ 8302, 49, 5810, 38, 244, 54, 55, 56, 57, 58, 580, 1200 } },
        .{ .text = "  leading spaces and\ttabs\n\nnew  lines  ", .ids = &.{ 244, 16021, 13950, 480, 221, 10491, 222, 222, 909, 244, 5452, 280 } },
        .{ .text = "I'M DON'T 1234567890 (foo_bar) \"quoted\"", .ids = &.{ 78, 44, 82, 493, 586, 44, 89, 244, 54, 55, 56, 57, 58, 59, 60, 61, 62, 53, 327, 4003, 100, 1652, 46, 332, 38569, 39 } },
        .{ .text = jp_emoji, .ids = &.{ 37357, 32586, 2535, 10404, 14279, 12972, 18445, 246, 25473, 259, 44155, 159 } },
    });
}
