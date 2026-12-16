//! The `tokenize` command: run the tokenizer of a GGUF model on its own. tools/compare_llama.py drives it to
//! diff the ids against llama-tokenize.
const std = @import("std");
const lib = @import("uselessinfer");
const args_util = @import("args.zig");

const Args = args_util.Args;
const fail = args_util.fail;
const Tokenizer = lib.tokenizer.Tokenizer;

pub const usage =
    \\Usage: uselessinfer tokenize -m <model.gguf> [options] <command>
    \\
    \\Commands (give exactly one):
    \\  -p, --prompt <text>     print the ids of the text as [1, 2, 3]
    \\  -f, --file <path>       the same for the raw bytes of a file (NUL and invalid UTF-8 are fine)
    \\      --json <path>       the file is a JSON array of strings; print an array of id arrays
    \\      --decode <a,b,c>    print the text of the token ids
    \\      --bench <path> <n>  tokenize a file n times and report the throughput
    \\      --info              summarize the vocabulary
    \\      --specials          print the texts of the unknown / control / user-defined tokens as a JSON array
    \\
    \\Options:
    \\  -m, --model <path>      GGUF model (required)
    \\      --no-special        do not add the model's BOS / EOS tokens
    \\      --no-parse-special  encode special-token texts such as <|im_end|> as ordinary text
    \\  -h, --help              show this help
    \\
;

const Command = union(enum) {
    none,
    text: []const u8,
    file: []const u8,
    json: []const u8,
    decode: []const u8,
    bench: struct { path: []const u8, runs: usize },
    info,
    specials,
};

const Options = struct {
    model: ?[]const u8 = null,
    encode: Tokenizer.EncodeOptions = .{},
    cmd: Command = .none,

    fn command(o: *Options, cmd: Command) void {
        if (o.cmd != .none) fail("tokenize: give exactly one command (try tokenize --help)", .{});
        o.cmd = cmd;
    }
};

fn parse(argv: []const [:0]const u8, out: *std.Io.Writer) !Options {
    var o: Options = .{};
    var a: Args = .{ .items = argv };
    while (a.next()) |arg| {
        if (args_util.is(arg, "-h", "--help")) {
            try out.writeAll(usage);
            return error.HelpShown;
        } else if (args_util.is(arg, "-m", "--model")) {
            o.model = a.value(arg);
        } else if (args_util.is(arg, "", "--no-special")) {
            o.encode.add_special = false;
        } else if (args_util.is(arg, "", "--no-parse-special")) {
            o.encode.parse_special = false;
        } else if (args_util.is(arg, "-p", "--prompt")) {
            o.command(.{ .text = a.value(arg) });
        } else if (args_util.is(arg, "-f", "--file")) {
            o.command(.{ .file = a.value(arg) });
        } else if (args_util.is(arg, "", "--json")) {
            o.command(.{ .json = a.value(arg) });
        } else if (args_util.is(arg, "", "--decode")) {
            o.command(.{ .decode = a.value(arg) });
        } else if (args_util.is(arg, "", "--bench")) {
            const path = a.value(arg);
            const runs = a.int(usize, arg);
            if (runs == 0) fail("option --bench needs at least one run", .{});
            o.command(.{ .bench = .{ .path = path, .runs = runs } });
        } else if (args_util.is(arg, "", "--info")) {
            o.command(.info);
        } else if (args_util.is(arg, "", "--specials")) {
            o.command(.specials);
        } else {
            fail("tokenize: unknown option '{s}' (try tokenize --help)", .{arg});
        }
    }
    if (o.model == null) fail("tokenize: -m <model.gguf> is required", .{});
    if (o.cmd == .none) fail("tokenize: give a command (try tokenize --help)", .{});
    return o;
}

pub fn main(init: std.process.Init, out: *std.Io.Writer, argv: []const [:0]const u8) !void {
    const o = parse(argv, out) catch |err| switch (err) {
        error.HelpShown => return,
        else => return err,
    };
    const gpa = init.gpa;
    const io = init.io;
    const path = o.model.?;

    var file = lib.gguf.File.open(gpa, io, path) catch |err| fail("cannot read '{s}': {t}", .{ path, err });
    defer file.close(io);
    var tok = Tokenizer.init(gpa, &file) catch |err| fail("cannot load the tokenizer of '{s}': {t}", .{ path, err });
    defer tok.deinit();

    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    switch (o.cmd) {
        .none => unreachable,
        .text => |text| {
            try encode(&tok, gpa, text, o.encode, &ids);
            try printIds(out, ids.items, ", ");
            try out.writeByte('\n');
        },
        .file => |p| {
            const text = readFile(gpa, io, p);
            defer gpa.free(text);
            try encode(&tok, gpa, text, o.encode, &ids);
            try printIds(out, ids.items, ", ");
            try out.writeByte('\n');
        },
        .json => |p| {
            const bytes = readFile(gpa, io, p);
            defer gpa.free(bytes);
            const cases = std.json.parseFromSlice([]const []const u8, gpa, bytes, .{}) catch |err|
                fail("'{s}' is not an array of strings: {t}", .{ p, err });
            defer cases.deinit();
            try out.writeByte('[');
            for (cases.value, 0..) |text, n| {
                try encode(&tok, gpa, text, o.encode, &ids);
                if (n > 0) try out.writeByte(',');
                try printIds(out, ids.items, ",");
            }
            try out.writeAll("]\n");
        },
        .decode => |list| try decode(&tok, gpa, list, out),
        .bench => |b| {
            const text = readFile(gpa, io, b.path);
            defer gpa.free(text);
            const start = std.Io.Timestamp.now(io, .awake);
            for (0..b.runs) |_| try encode(&tok, gpa, text, o.encode, &ids);
            const secs = @as(f64, @floatFromInt(start.durationTo(std.Io.Timestamp.now(io, .awake)).toNanoseconds())) / 1e9;
            const mb = @as(f64, @floatFromInt(text.len * b.runs)) / 1e6;
            const mtok = @as(f64, @floatFromInt(ids.items.len * b.runs)) / 1e6;
            try out.print("{d} bytes, {d} tokens, {d} runs: {d:.3} s, {d:.1} MB/s, {d:.2} Mtok/s\n", .{ text.len, ids.items.len, b.runs, secs, mb / secs, mtok / secs });
        },
        .specials => {
            try out.writeByte('[');
            var first = true;
            for (0..tok.n_vocab) |id| {
                if (!tok.isSpecial(@intCast(id))) continue;
                if (!first) try out.writeByte(',');
                first = false;
                try printJsonString(out, tok.tokenText(@intCast(id)));
            }
            try out.writeAll("]\n");
        },
        .info => {
            try out.print("n_vocab={d} bos={?d} eos={?d} pad={?d} unk={?d} add_bos={} add_eos={}\n", .{ tok.n_vocab, tok.bos, tok.eos, tok.pad, tok.unk, tok.add_bos, tok.add_eos });
            try out.print("pre={t} ignore_merges={} specials={d} merges={d}\n", .{ tok.pre.kind, tok.pre.ignore_merges, tok.specials.len, tok.merges.map.count() });
        },
    }
}

fn encode(tok: *const Tokenizer, gpa: std.mem.Allocator, text: []const u8, opts: Tokenizer.EncodeOptions, ids: *std.ArrayList(u32)) !void {
    ids.clearRetainingCapacity();
    try tok.encode(gpa, text, opts, ids);
}

fn printIds(out: *std.Io.Writer, ids: []const u32, sep: []const u8) !void {
    try out.writeByte('[');
    for (ids, 0..) |id, n| {
        if (n > 0) try out.writeAll(sep);
        try out.print("{d}", .{id});
    }
    try out.writeByte(']');
}

fn printJsonString(out: *std.Io.Writer, s: []const u8) !void {
    try out.writeByte('"');
    for (s) |c| switch (c) {
        '"' => try out.writeAll("\\\""),
        '\\' => try out.writeAll("\\\\"),
        0...0x1F => try out.print("\\u{x:0>4}", .{c}),
        else => try out.writeByte(c),
    };
    try out.writeByte('"');
}

fn decode(tok: *const Tokenizer, gpa: std.mem.Allocator, list: []const u8, out: *std.Io.Writer) !void {
    var stream: lib.tokenizer.Utf8Stream = .{};
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(gpa);
    var bytes: std.ArrayList(u8) = .empty;
    defer bytes.deinit(gpa);
    var parts = std.mem.tokenizeAny(u8, list, ", ");
    while (parts.next()) |part| {
        const id = std.fmt.parseInt(u32, part, 10) catch fail("'{s}' is not a token id", .{part});
        bytes.clearRetainingCapacity();
        tok.appendTokenBytes(gpa, id, &bytes) catch |err| fail("token {d}: {t}", .{ id, err });
        try stream.push(gpa, bytes.items, &text);
    }
    try stream.flush(gpa, &text);
    try out.writeAll(text.items);
}

fn readFile(gpa: std.mem.Allocator, io: std.Io, path: []const u8) []u8 {
    return std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .unlimited) catch |err| fail("cannot read '{s}': {t}", .{ path, err });
}

test "ids print the way llama-tokenize prints them" {
    var aw: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer aw.deinit();
    try printIds(&aw.writer, &.{ 1, 22, 333 }, ", ");
    try std.testing.expectEqualStrings("[1, 22, 333]", aw.written());
    aw.clearRetainingCapacity();
    try printIds(&aw.writer, &.{}, ",");
    try std.testing.expectEqualStrings("[]", aw.written());
}

test "JSON strings escape quotes, backslashes and control characters" {
    var aw: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer aw.deinit();
    try printJsonString(&aw.writer, "a\"b\\c\n\x01\u{e9}");
    try std.testing.expectEqualStrings("\"a\\\"b\\\\c\\u000a\\u0001\u{e9}\"", aw.written());
}
