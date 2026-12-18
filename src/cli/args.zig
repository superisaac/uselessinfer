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

    /// A size in bytes: a number with an optional K, M, G or T (powers of 1024), as in 20G.
    pub fn size(a: *Args, flag: []const u8) usize {
        const s = a.value(flag);
        return parseSize(s) orelse fail("option {s}: '{s}' is not a size (a number with an optional K, M, G or T)", .{ flag, s });
    }

    pub fn float(a: *Args, flag: []const u8) f32 {
        const s = a.value(flag);
        return std.fmt.parseFloat(f32, s) catch fail("option {s}: '{s}' is not a valid number", .{ flag, s });
    }
};

/// `20G`, `512m`, `4096`: bytes, with powers of 1024 for the suffixes.
pub fn parseSize(s: []const u8) ?usize {
    if (s.len == 0) return null;
    const unit: usize = switch (std.ascii.toLower(s[s.len - 1])) {
        'k' => 1 << 10,
        'm' => 1 << 20,
        'g' => 1 << 30,
        't' => 1 << 40,
        else => 1,
    };
    const digits = if (unit == 1) s else s[0 .. s.len - 1];
    const n = std.fmt.parseInt(usize, digits, 10) catch return null;
    return std.math.mul(usize, n, unit) catch null;
}

/// The KV cache options `run`, `bench` and `serve` share.
pub const KvOptions = struct {
    /// Null: the command's own default.
    layout: ?lib.kv.spec.Layout = null,
    dtype_k: lib.dtype.DType = .f16,
    dtype_v: lib.dtype.DType = .f16,
    block_size: u32 = 16,
    window: u32 = 0,
    /// Blocks per group; null sizes the cache for the sequences that can run at once.
    blocks: ?u32 = null,
    prefix_cache: bool = false,
    ram_tier: usize = 0,
    ssd_dir: ?[]const u8 = null,
    ssd_max_bytes: usize = 0,

    pub const usage =
        \\      --kv-layout <l>      paged (default) or contiguous: one block holding the whole context per sequence
        \\      --kv-dtype-k <t>     element type of the K cache: f16 (default), f32, bf16, q8_0 or q4_0
        \\      --kv-dtype-v <t>     element type of the V cache (same choices)
        \\      --kv-block-size <n>  tokens per block of a paged cache (default 16)
        \\      --kv-blocks <n>      blocks per group: fixes the size of the cache (default: what the sequences can use)
        \\      --kv-window <n>      lossy: attend to the last n tokens in every layer and keep no more (0 disables)
        \\      --prefix-cache       let requests whose tokens start the same share the cache blocks of that start
        \\      --kv-ram-tier <n>    keep cached blocks the cache has no room for in host memory, up to n bytes (K, M, G;
        \\                           implies --prefix-cache)
        \\      --kv-ssd-dir <dir>   keep them in files under this directory too, which survive a restart (implies --prefix-cache)
        \\      --kv-ssd-max-size <n>  most bytes of files kept for this model (K, M, G; default: no limit)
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
        } else if (is(arg, "", "--prefix-cache")) {
            o.prefix_cache = true;
        } else if (is(arg, "", "--kv-ram-tier")) {
            o.ram_tier = a.size(arg);
        } else if (is(arg, "", "--kv-ssd-dir")) {
            o.ssd_dir = a.value(arg);
        } else if (is(arg, "", "--kv-ssd-max-size")) {
            o.ssd_max_bytes = a.size(arg);
        } else return false;
        return true;
    }

    /// The cache configuration; a cache without `--kv-blocks` is sized for the sequences that can run at once, as far as
    /// half the memory of the machine allows.
    pub fn config(o: KvOptions, default_layout: lib.kv.spec.Layout) lib.kv.KVConfig {
        const tiers = o.ram_tier > 0 or o.ssd_dir != null;
        return .{
            .layout = o.layout orelse default_layout,
            .block_size = o.block_size,
            .dtype_k = o.dtype_k,
            .dtype_v = o.dtype_v,
            .window = o.window,
            .prefix_cache = o.prefix_cache or tiers,
            .tier = if (tiers) .{ .ram_bytes = o.ram_tier, .ssd_dir = o.ssd_dir, .ssd_max_bytes = o.ssd_max_bytes } else null,
            .budget = if (o.blocks) |n| .{ .n_blocks = n } else .{ .fraction = 0.5 },
        };
    }

    /// The cache options need a paged layout: say so rather than let the engine refuse.
    pub fn check(o: KvOptions, command: []const u8) void {
        const wants_cache = o.prefix_cache or o.ram_tier > 0 or o.ssd_dir != null;
        if (wants_cache and o.layout != null and o.layout.? != .paged)
            fail("{s}: the prefix cache and its tiers need the paged cache layout", .{command});
        if (o.ssd_max_bytes > 0 and o.ssd_dir == null) fail("{s}: --kv-ssd-max-size needs --kv-ssd-dir", .{command});
    }
};

/// The speculative-decoding options `run` and `serve` share.
pub const SpecOptions = struct {
    /// 0: off.
    draft: u32 = 0,
    /// 0: by model (`engine.spec.Config.resolved`).
    ngram_max: u32 = 0,
    ngram_min: u32 = 0,

    pub const usage =
        \\      --spec-draft <n>     speculative decoding: guess up to n tokens per step from the text so far (prompt lookup)
        \\                           and verify them in the same step; the output does not change; 0 is off (default)
        \\      --spec-ngram-max <n> longest tail of the text to look for earlier in it (default 3; 6 for models with experts)
        \\      --spec-ngram-min <n> shortest tail (default 2; 4 for models with experts, where a wrong guess costs more)
        \\
    ;

    /// If `arg` is one of the `--spec-*` options, read its value from `a` and return true.
    pub fn parse(o: *SpecOptions, a: *Args, arg: []const u8) bool {
        if (is(arg, "", "--spec-draft")) {
            o.draft = a.int(u32, arg);
        } else if (is(arg, "", "--spec-ngram-max")) {
            o.ngram_max = a.int(u32, arg);
        } else if (is(arg, "", "--spec-ngram-min")) {
            o.ngram_min = a.int(u32, arg);
        } else return false;
        return true;
    }

    pub fn config(o: SpecOptions) lib.engine.spec.Config {
        return .{ .max_draft = o.draft, .ngram_max = o.ngram_max, .ngram_min = o.ngram_min };
    }

    /// The settings must make sense: say what is wrong rather than let the engine refuse.
    pub fn check(o: SpecOptions, command: []const u8) void {
        o.config().validate() catch fail("{s}: --spec-draft is at most {d}, and --spec-ngram-min <= --spec-ngram-max <= {d}", .{
            command, lib.engine.spec.max_draft_limit, lib.engine.spec.max_ngram_limit,
        });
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

test "sizes take the usual suffixes" {
    try std.testing.expectEqual(@as(?usize, 4096), parseSize("4096"));
    try std.testing.expectEqual(@as(?usize, 3 << 10), parseSize("3k"));
    try std.testing.expectEqual(@as(?usize, 512 << 20), parseSize("512M"));
    try std.testing.expectEqual(@as(?usize, 20 << 30), parseSize("20g"));
    try std.testing.expectEqual(@as(?usize, 0), parseSize("0"));
    try std.testing.expectEqual(@as(?usize, null), parseSize(""));
    try std.testing.expectEqual(@as(?usize, null), parseSize("G"));
    try std.testing.expectEqual(@as(?usize, null), parseSize("1.5G"));
    try std.testing.expectEqual(@as(?usize, null), parseSize("-3"));
    try std.testing.expectEqual(@as(?usize, null), parseSize("99999999999999999999T"));
}

test "the prefix cache and tier options" {
    var a: Args = .{ .items = &.{ "--prefix-cache", "--kv-ram-tier", "2G", "--kv-ssd-dir", "/tmp/kv", "--kv-ssd-max-size", "20G" } };
    var o: KvOptions = .{};
    while (a.next()) |arg| try std.testing.expect(o.parse(&a, arg));
    const c = o.config(.paged);
    try std.testing.expect(c.prefix_cache);
    try std.testing.expectEqual(@as(usize, 2 << 30), c.tier.?.ram_bytes);
    try std.testing.expectEqualStrings("/tmp/kv", c.tier.?.ssd_dir.?);
    try std.testing.expectEqual(@as(usize, 20 << 30), c.tier.?.ssd_max_bytes);
    // A tier alone turns the cache on; with none of the options there is neither.
    var t: KvOptions = .{ .ssd_dir = "/tmp/x" };
    try std.testing.expect(t.config(.paged).prefix_cache);
    const none = (KvOptions{}).config(.paged);
    try std.testing.expect(!none.prefix_cache and none.tier == null);
    _ = &t;
}

test "the speculation options" {
    var a: Args = .{ .items = &.{ "--spec-draft", "6", "--spec-ngram-max", "4", "--spec-ngram-min", "1", "--other" } };
    var o: SpecOptions = .{};
    while (a.next()) |arg| {
        if (!o.parse(&a, arg)) try std.testing.expectEqualStrings("--other", arg);
    }
    const c = o.config();
    try std.testing.expectEqual(@as(u32, 6), c.max_draft);
    try std.testing.expectEqual(@as(u32, 4), c.ngram_max);
    try std.testing.expectEqual(@as(u32, 1), c.ngram_min);
    try c.validate();
    try std.testing.expectEqual(@as(u32, 0), (SpecOptions{}).config().max_draft); // off by default
    try std.testing.expectError(error.InvalidArgument, (SpecOptions{ .draft = 99 }).config().validate());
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
