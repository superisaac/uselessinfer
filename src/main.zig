//! uselessinfer command line interface.
const std = @import("std");
const uselessinfer = @import("uselessinfer");
const bench = @import("cli/bench.zig");
const run = @import("cli/run.zig");
const serve = @import("cli/serve.zig");
const tokenize = @import("cli/tokenize.zig");

const usage =
    \\uselessinfer {s}: a Zig LLM inference engine
    \\
    \\Usage: uselessinfer <command> [options]
    \\
    \\Commands:
    \\  inspect <model.gguf>     print GGUF metadata and the tensor table
    \\  run -m <model.gguf> ...  generate text from a prompt
    \\  tokenize -m <model> ...  encode and decode text with the model's tokenizer
    \\  bench -m <model.gguf>    measure prompt and generation throughput
    \\  serve -m <model.gguf>    OpenAI-compatible HTTP server
    \\
    \\Options:
    \\  -h, --help               show this help
    \\      --version            print the version
    \\
;

const Command = enum { inspect, run, tokenize, bench, serve };

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    var buf: [4096]u8 = undefined;
    // Streaming, not positional: `init` writes from offset 0, which overwrites earlier output when stdout is a
    // file shared with other processes (`>>`, or a harness capturing several commands).
    var stdout: std.Io.File.Writer = .initStreaming(.stdout(), init.io, &buf);
    const out = &stdout.interface;
    defer out.flush() catch {};

    if (args.len < 2 or isFlag(args[1], "-h", "--help")) return out.print(usage, .{uselessinfer.version});
    if (isFlag(args[1], "", "--version")) return out.print("{s}\n", .{uselessinfer.version});

    const cmd = std.meta.stringToEnum(Command, args[1]) orelse fail("unknown command '{s}' (try --help)", .{args[1]}, 2);
    switch (cmd) {
        .inspect => try inspect(init, out, args[2..]),
        .run => try run.main(init, out, args[2..]),
        .tokenize => try tokenize.main(init, out, args[2..]),
        .bench => try bench.main(init, out, args[2..]),
        .serve => try serve.main(init, out, args[2..]),
    }
}

fn inspect(init: std.process.Init, out: *std.Io.Writer, args: []const [:0]const u8) !void {
    if (args.len != 1) fail("usage: uselessinfer inspect <model.gguf>", .{}, 2);
    var f = uselessinfer.gguf.File.open(init.gpa, init.io, args[0]) catch |err|
        fail("cannot read '{s}': {t}", .{ args[0], err }, 1);
    defer f.close(init.io);
    try uselessinfer.gguf.inspect.print(out, &f, args[0]);
}

fn fail(comptime fmt: []const u8, args: anytype, code: u8) noreturn {
    std.log.err(fmt, args);
    std.process.exit(code);
}

fn isFlag(arg: []const u8, short: []const u8, long: []const u8) bool {
    return std.mem.eql(u8, arg, long) or (short.len > 0 and std.mem.eql(u8, arg, short));
}

test {
    _ = @import("cli/args.zig");
    _ = bench;
    _ = run;
    _ = tokenize;
    _ = serve;
}

test "isFlag matches short and long forms" {
    try std.testing.expect(isFlag("-h", "-h", "--help"));
    try std.testing.expect(isFlag("--help", "-h", "--help"));
    try std.testing.expect(!isFlag("help", "-h", "--help"));
    try std.testing.expect(!isFlag("", "", "--version"));
}
