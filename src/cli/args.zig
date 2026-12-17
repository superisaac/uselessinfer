//! Command-line helpers: walking arguments and parsing option values with readable errors.
const std = @import("std");
const lib = @import("uselessinfer");

pub const Args = struct {
    items: []const [:0]const u8,
    i: usize = 0,

    pub fn next(a: *Args) ?[]const u8 {
        if (a.i >= a.items.len) return null;
        defer a.i += 1;
        return a.items[a.i];
    }

    /// The value following option `flag`, or exit with a message.
    pub fn value(a: *Args, flag: []const u8) []const u8 {
        return a.next() orelse fail("option {s} needs a value", .{flag});
    }

    pub fn int(a: *Args, comptime T: type, flag: []const u8) T {
        const s = a.value(flag);
        return std.fmt.parseInt(T, s, 0) catch fail("option {s}: '{s}' is not a valid number", .{ flag, s });
    }

    /// The value of an option that takes `on` or `off`.
    pub fn onOff(a: *Args, flag: []const u8) bool {
        const s = a.value(flag);
        if (std.mem.eql(u8, s, "on")) return true;
        if (std.mem.eql(u8, s, "off")) return false;
        fail("option {s}: '{s}' must be on or off", .{ flag, s });
    }

    /// An element type of the KV cache.
    pub fn cacheType(a: *Args, flag: []const u8) lib.dtype.DType {
        const s = a.value(flag);
        if (std.meta.stringToEnum(lib.dtype.DType, s)) |t| if (lib.kv.KVConfig.validDType(t)) return t;
        fail("option {s}: '{s}' must be f32, f16, bf16, q8_0 or q4_0", .{ flag, s });
    }

    /// The value of `--backend`.
    pub fn backendChoice(a: *Args, flag: []const u8) lib.choose.Choice {
        const s = a.value(flag);
        return std.meta.stringToEnum(lib.choose.Choice, s) orelse fail("option {s}: '{s}' must be auto, cpu or metal", .{ flag, s });
    }

    pub fn float(a: *Args, flag: []const u8) f32 {
        const s = a.value(flag);
        return std.fmt.parseFloat(f32, s) catch fail("option {s}: '{s}' is not a valid number", .{ flag, s });
    }
};

/// The KV cache options `run` and `bench` share.
pub const KvOptions = struct {
    /// Null: the command's own default.
    layout: ?lib.kv.spec.Layout = null,
    dtype_k: lib.dtype.DType = .f16,
    dtype_v: lib.dtype.DType = .f16,
    block_size: u32 = 16,
    window: u32 = 0,
    /// Blocks per group; null sizes the cache for the sequences that can run at once.
    blocks: ?u32 = null,

    pub const usage =
        \\      --kv-layout <l>      paged (default) or contiguous: one block holding the whole context per sequence
        \\      --kv-dtype-k <t>     element type of the K cache: f16 (default), f32, bf16, q8_0 or q4_0
        \\      --kv-dtype-v <t>     element type of the V cache (same choices)
        \\      --kv-block-size <n>  tokens per block of a paged cache (default 16)
        \\      --kv-blocks <n>      blocks per group: fixes the size of the cache (default: what the sequences can use)
        \\      --kv-window <n>      lossy: attend to the last n tokens in every layer and keep no more (0 disables)
        \\
    ;

    /// If `arg` is one of the `--kv-*` options, read its value from `a` and return true.
    pub fn parse(o: *KvOptions, a: *Args, arg: []const u8) bool {
        if (is(arg, "", "--kv-layout")) {
            const s = a.value(arg);
            o.layout = std.meta.stringToEnum(lib.kv.spec.Layout, s) orelse fail("option {s}: '{s}' must be paged or contiguous", .{ arg, s });
        } else if (is(arg, "", "--kv-dtype-k")) {
            o.dtype_k = a.cacheType(arg);
        } else if (is(arg, "", "--kv-dtype-v")) {
            o.dtype_v = a.cacheType(arg);
        } else if (is(arg, "", "--kv-block-size")) {
            o.block_size = a.int(u32, arg);
        } else if (is(arg, "", "--kv-blocks")) {
            o.blocks = a.int(u32, arg);
        } else if (is(arg, "", "--kv-window")) {
            o.window = a.int(u32, arg);
        } else return false;
        return true;
    }

    /// The cache configuration; a cache without `--kv-blocks` is sized for the sequences that can run at once, as far as
    /// half the memory of the machine allows.
    pub fn config(o: KvOptions, default_layout: lib.kv.spec.Layout) lib.kv.KVConfig {
        return .{
            .layout = o.layout orelse default_layout,
            .block_size = o.block_size,
            .dtype_k = o.dtype_k,
            .dtype_v = o.dtype_v,
            .window = o.window,
            .budget = if (o.blocks) |n| .{ .n_blocks = n } else .{ .fraction = 0.5 },
        };
    }
};

/// Create the backend a command asked for with `--backend`, or exit with a message. The CPU options also configure the
/// CPU that stands behind a device.
pub fn openBackend(gpa: std.mem.Allocator, io: std.Io, choice: lib.choose.Choice, cpu_opts: lib.cpu.Options) lib.choose.Chosen {
    return lib.choose.create(gpa, io, .{ .choice = choice, .cpu = cpu_opts }) catch |err| switch (err) {
        error.MetalUnavailable => if (lib.metal.available)
            fail("--backend metal: no Metal GPU is available on this machine", .{})
        else
            fail("--backend metal: this build has no Metal support (it needs macOS and -Dmetal)", .{}),
        else => fail("cannot create the {t} backend: {t}", .{ choice, err }),
    };
}

pub fn is(arg: []const u8, short: []const u8, long: []const u8) bool {
    return std.mem.eql(u8, arg, long) or (short.len > 0 and std.mem.eql(u8, arg, short));
}

pub fn fail(comptime fmt: []const u8, args: anytype) noreturn {
    std.log.err(fmt, args);
    std.process.exit(2);
}

test "values are consumed in order" {
    var a: Args = .{ .items = &.{ "-n", "12", "--temp", "0.5", "x" } };
    try std.testing.expect(is(a.next().?, "-n", "--n-predict"));
    try std.testing.expectEqual(@as(u32, 12), a.int(u32, "-n"));
    try std.testing.expect(is(a.next().?, "", "--temp"));
    try std.testing.expectEqual(@as(f32, 0.5), a.float("--temp"));
    try std.testing.expectEqualStrings("x", a.next().?);
    try std.testing.expect(a.next() == null);
}

test "the backend choice" {
    var a: Args = .{ .items = &.{ "auto", "cpu", "metal" } };
    try std.testing.expectEqual(lib.choose.Choice.auto, a.backendChoice("--backend"));
    try std.testing.expectEqual(lib.choose.Choice.cpu, a.backendChoice("--backend"));
    try std.testing.expectEqual(lib.choose.Choice.metal, a.backendChoice("--backend"));
}

test "on and off" {
    var a: Args = .{ .items = &.{ "on", "off" } };
    try std.testing.expect(a.onOff("--simd"));
    try std.testing.expect(!a.onOff("--simd"));
}

test "the cache options" {
    var a: Args = .{ .items = &.{ "--kv-layout", "contiguous", "--kv-dtype-k", "q8_0", "--kv-dtype-v", "bf16", "--kv-block-size", "32", "--kv-window", "256", "--kv-blocks", "99", "--simd" } };
    var o: KvOptions = .{};
    while (a.next()) |arg| {
        if (!o.parse(&a, arg)) try std.testing.expectEqualStrings("--simd", arg);
    }
    const c = o.config(.paged);
    try std.testing.expectEqual(lib.kv.spec.Layout.contiguous, c.layout);
    try std.testing.expectEqual(lib.dtype.DType.q8_0, c.dtype_k);
    try std.testing.expectEqual(lib.dtype.DType.bf16, c.dtype_v);
    try std.testing.expectEqual(@as(u32, 32), c.block_size);
    try std.testing.expectEqual(@as(u32, 256), c.window);
    try std.testing.expectEqual(@as(u32, 99), c.budget.n_blocks);
    // The defaults: a paged f16 cache sized by the sequences that can run.
    const d = (KvOptions{}).config(.paged);
    try std.testing.expectEqual(lib.kv.spec.Layout.paged, d.layout);
    try std.testing.expectEqual(@as(f32, 0.5), d.budget.fraction);
}
