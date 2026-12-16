//! uselessinfer command line interface.
const std = @import("std");
const uselessinfer = @import("uselessinfer");

const usage =
    \\uselessinfer {s}: a Zig LLM inference engine
    \\
    \\Usage: uselessinfer <command> [options]
    \\
    \\Commands:
    \\  inspect <model.gguf>     print GGUF metadata and the tensor table
    \\  run -m <model.gguf> ...  generate text from a prompt
    \\  bench -m <model.gguf>    measure prompt and generation throughput
    \\  serve -m <model.gguf>    OpenAI-compatible HTTP server
    \\
    \\Options:
    \\  -h, --help               show this help
    \\      --version            print the version
    \\
;

const Command = enum { inspect, run, bench, serve };

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    var buf: [4096]u8 = undefined;
    var stdout: std.Io.File.Writer = .init(.stdout(), init.io, &buf);
    const out = &stdout.interface;
    defer out.flush() catch {};

    if (args.len < 2 or isFlag(args[1], "-h", "--help")) return out.print(usage, .{uselessinfer.version});
    if (isFlag(args[1], "", "--version")) return out.print("{s}\n", .{uselessinfer.version});

    const cmd = std.meta.stringToEnum(Command, args[1]) orelse {
        std.log.err("unknown command '{s}' (try --help)", .{args[1]});
        std.process.exit(2);
    };
    std.log.err("'{s}' is not implemented yet (see docs/plans/initiative.md)", .{@tagName(cmd)});
    std.process.exit(1);
}

fn isFlag(arg: []const u8, short: []const u8, long: []const u8) bool {
    return std.mem.eql(u8, arg, long) or (short.len > 0 and std.mem.eql(u8, arg, short));
}

test "isFlag matches short and long forms" {
    try std.testing.expect(isFlag("-h", "-h", "--help"));
    try std.testing.expect(isFlag("--help", "-h", "--help"));
    try std.testing.expect(!isFlag("help", "-h", "--help"));
    try std.testing.expect(!isFlag("", "", "--version"));
}
