//! Hyperparameters read from GGUF metadata. Keys are prefixed with the architecture name
//! (`general.architecture`), for example `llama.block_count`.
const std = @import("std");
const gguf = @import("../gguf/gguf.zig");
const Diag = @import("../core/diag.zig").Diag;

pub const Error = error{
    /// A required metadata key is missing.
    MissingKey,
    /// A key has an unusable value, or the values do not fit together.
    BadValue,
};

pub const HParams = struct {
    n_layer: u32,
    /// Context length the model was trained for; 0 when the file does not say.
    n_ctx_train: u32,
    n_embd: u32,
    n_ff: u32,
    n_head: u32,
    n_head_kv: u32,
    /// Per-head key and value widths.
    head_dim: u32,
    head_dim_v: u32,
    rms_eps: f32,
    /// Leading dimensions of each head that rotary embedding rotates.
    rope_dims: u32,
    rope_base: f32,
    /// Position multiplier of linear rope scaling (1 = no scaling).
    rope_freq_scale: f32,
    /// Attention window of the sliding-window layers (`{arch}.attention.sliding_window`); 0 when the file has none.
    /// Which layers slide is up to the architecture (`Arch.swa_pattern`).
    sliding_window: u32 = 0,

    /// On failure `diag` says which key is at fault.
    pub fn fromGguf(f: *const gguf.File, arch: []const u8, diag: *Diag) Error!HParams {
        var k: Keys = .{ .f = f, .arch = arch, .diag = diag };
        const n_head = try k.requireU32("attention.head_count");
        const n_embd = try k.requireU32("embedding_length");
        const head_dim = try k.optU32("attention.key_length") orelse blk: {
            if (n_head == 0 or n_embd % n_head != 0) return k.bad("embedding_length", "is not divisible by attention.head_count");
            break :blk n_embd / n_head;
        };
        const hp: HParams = .{
            .n_layer = try k.requireU32("block_count"),
            .n_ctx_train = try k.optU32("context_length") orelse 0,
            .n_embd = n_embd,
            .n_ff = try k.requireU32("feed_forward_length"),
            .n_head = n_head,
            .n_head_kv = try k.optU32("attention.head_count_kv") orelse n_head,
            .head_dim = head_dim,
            .head_dim_v = try k.optU32("attention.value_length") orelse head_dim,
            .rms_eps = try k.requireFloat("attention.layer_norm_rms_epsilon"),
            .rope_dims = try k.optU32("rope.dimension_count") orelse head_dim,
            .rope_base = try k.optFloat("rope.freq_base") orelse 10000,
            .rope_freq_scale = try k.ropeScale(),
            .sliding_window = try k.optU32("attention.sliding_window") orelse 0,
        };
        try hp.validate(&k);
        return hp;
    }

    /// Sanity bounds: far above any real model, and low enough that products of dimensions
    /// computed later cannot overflow.
    pub const max_layers = 1 << 12;
    pub const max_width = 1 << 22;
    pub const max_heads = 1 << 12;
    pub const max_head_dim = 1 << 14;

    fn validate(hp: HParams, k: *Keys) Error!void {
        if (hp.n_layer == 0) return k.bad("block_count", "is zero");
        if (hp.n_layer > max_layers) return k.bad("block_count", "is implausibly large");
        if (hp.n_embd > max_width or hp.n_ff > max_width) return k.bad("embedding_length", "or feed_forward_length is implausibly large");
        if (hp.n_head > max_heads) return k.bad("attention.head_count", "is implausibly large");
        if (hp.head_dim > max_head_dim or hp.head_dim_v > max_head_dim)
            return k.bad("attention.key_length", "or value_length is implausibly large");
        if (hp.n_embd == 0 or hp.n_ff == 0) return k.bad("embedding_length", "or feed_forward_length is zero");
        if (hp.n_head == 0 or hp.n_head_kv == 0 or hp.n_head % hp.n_head_kv != 0)
            return k.bad("attention.head_count_kv", "must divide attention.head_count");
        if (hp.head_dim == 0 or hp.head_dim_v == 0) return k.bad("attention.key_length", "is zero");
        if (hp.rope_dims > hp.head_dim or hp.rope_dims % 2 != 0)
            return k.bad("rope.dimension_count", "must be even and at most the head size");
        if (!(hp.rms_eps > 0)) return k.bad("attention.layer_norm_rms_epsilon", "must be positive");
        if (!(hp.rope_base > 0)) return k.bad("rope.freq_base", "must be positive");
    }

    /// Width of the query projection output.
    pub fn qDim(hp: HParams) u32 {
        return hp.n_head * hp.head_dim;
    }

    pub fn kDim(hp: HParams) u32 {
        return hp.n_head_kv * hp.head_dim;
    }

    pub fn vDim(hp: HParams) u32 {
        return hp.n_head_kv * hp.head_dim_v;
    }
};

/// Looks up `{arch}.{suffix}` keys and explains failures through `diag`.
const Keys = struct {
    f: *const gguf.File,
    arch: []const u8,
    diag: *Diag,
    buf: [128]u8 = undefined,

    fn name(k: *Keys, suffix: []const u8) []const u8 {
        return std.fmt.bufPrint(&k.buf, "{s}.{s}", .{ k.arch, suffix }) catch "?";
    }

    fn bad(k: *Keys, suffix: []const u8, why: []const u8) Error {
        return k.diag.fail(error.BadValue, "GGUF key '{s}' {s}", .{ k.name(suffix), why });
    }

    fn missing(k: *Keys, suffix: []const u8) Error {
        return k.diag.fail(error.MissingKey, "GGUF key '{s}' is missing", .{k.name(suffix)});
    }

    fn optU32(k: *Keys, suffix: []const u8) Error!?u32 {
        const key = k.name(suffix);
        if (k.f.get(key) == null) return null;
        // Arrays (per-layer values, as in some hybrid models) are rejected here too.
        return k.f.getInt(u32, key) orelse return k.bad(suffix, "is not an unsigned 32-bit integer");
    }

    fn requireU32(k: *Keys, suffix: []const u8) Error!u32 {
        return try k.optU32(suffix) orelse return k.missing(suffix);
    }

    fn optFloat(k: *Keys, suffix: []const u8) Error!?f32 {
        const key = k.name(suffix);
        if (k.f.get(key) == null) return null;
        return k.f.getFloat(key) orelse return k.bad(suffix, "is not a number");
    }

    fn requireFloat(k: *Keys, suffix: []const u8) Error!f32 {
        return try k.optFloat(suffix) orelse return k.missing(suffix);
    }

    /// Only "none" and "linear" scaling are supported; the others change the attention math.
    fn ropeScale(k: *Keys) Error!f32 {
        const kind = k.f.getString(k.name("rope.scaling.type")) orelse return 1;
        if (std.mem.eql(u8, kind, "none")) return 1;
        if (!std.mem.eql(u8, kind, "linear")) return k.bad("rope.scaling.type", "is not 'none' or 'linear' (unsupported)");
        const factor = try k.optFloat("rope.scaling.factor") orelse return k.missing("rope.scaling.factor");
        if (!(factor >= 1)) return k.bad("rope.scaling.factor", "must be at least 1");
        return 1 / factor;
    }
};

const testing = std.testing;

/// Metadata of a small valid llama model, plus whatever `extra` adds.
fn sample(extra: anytype) ![]u8 {
    var w = try gguf.Writer.init(testing.allocator, 32);
    defer w.deinit();
    try w.addString("general.architecture", "llama");
    try w.addU32("llama.block_count", 2);
    try w.addU32("llama.embedding_length", 64);
    try w.addU32("llama.feed_forward_length", 128);
    try w.addU32("llama.attention.head_count", 8);
    try w.addF32("llama.attention.layer_norm_rms_epsilon", 1e-5);
    inline for (extra) |kv| {
        switch (@typeInfo(@TypeOf(kv[1]))) {
            .float, .comptime_float => try w.addF32(kv[0], kv[1]),
            .comptime_int, .int => try w.addU32(kv[0], kv[1]),
            else => try w.addString(kv[0], kv[1]),
        }
    }
    return w.finish();
}

test "the sliding window is optional" {
    const bytes = try sample(.{.{ "llama.attention.sliding_window", 4096 }});
    defer testing.allocator.free(bytes);
    var f = try gguf.File.parse(testing.allocator, bytes);
    defer f.close(testing.io);
    var diag: Diag = .{};
    try testing.expectEqual(@as(u32, 4096), (try HParams.fromGguf(&f, "llama", &diag)).sliding_window);
    const plain = try sample(.{});
    defer testing.allocator.free(plain);
    var g = try gguf.File.parse(testing.allocator, plain);
    defer g.close(testing.io);
    try testing.expectEqual(@as(u32, 0), (try HParams.fromGguf(&g, "llama", &diag)).sliding_window);
}

test "defaults follow the llama conventions" {
    const bytes = try sample(.{});
    defer testing.allocator.free(bytes);
    var f = try gguf.File.parse(testing.allocator, bytes);
    defer f.close(testing.io);
    var diag: Diag = .{};
    const hp = try HParams.fromGguf(&f, "llama", &diag);
    try testing.expectEqual(@as(u32, 8), hp.head_dim);
    try testing.expectEqual(@as(u32, 8), hp.n_head_kv);
    try testing.expectEqual(@as(u32, 8), hp.head_dim_v);
    try testing.expectEqual(@as(u32, 8), hp.rope_dims);
    try testing.expectEqual(@as(f32, 10000), hp.rope_base);
    try testing.expectEqual(@as(f32, 1), hp.rope_freq_scale);
    try testing.expectEqual(@as(u32, 0), hp.n_ctx_train);
    try testing.expectEqual(@as(u32, 64), hp.qDim());
}

test "explicit values, linear rope scaling and missing keys" {
    const bytes = try sample(.{
        .{ "llama.attention.head_count_kv", 2 },
        .{ "llama.attention.key_length", 16 },
        .{ "llama.rope.dimension_count", 8 },
        .{ "llama.rope.freq_base", 500000.0 },
        .{ "llama.rope.scaling.type", "linear" },
        .{ "llama.rope.scaling.factor", 4.0 },
    });
    defer testing.allocator.free(bytes);
    var f = try gguf.File.parse(testing.allocator, bytes);
    defer f.close(testing.io);
    var diag: Diag = .{};
    const hp = try HParams.fromGguf(&f, "llama", &diag);
    try testing.expectEqual(@as(u32, 2), hp.n_head_kv);
    try testing.expectEqual(@as(u32, 16), hp.head_dim);
    try testing.expectEqual(@as(u32, 32), hp.kDim());
    try testing.expectEqual(@as(f32, 0.25), hp.rope_freq_scale);
    try testing.expectEqual(@as(f32, 500000), hp.rope_base);
    // Read as another architecture, the first required key is reported by name.
    try testing.expectError(error.MissingKey, HParams.fromGguf(&f, "qwen2", &diag));
    try testing.expect(std.mem.indexOf(u8, diag.text(), "qwen2.attention.head_count") != null);
}

test "bad combinations are rejected and named" {
    inline for (.{
        .{ .{.{ "llama.attention.head_count_kv", 3 }}, "llama.attention.head_count_kv" }, // 8 % 3 != 0
        .{ .{.{ "llama.rope.dimension_count", 7 }}, "llama.rope.dimension_count" }, // odd
        .{ .{.{ "llama.rope.dimension_count", 16 }}, "llama.rope.dimension_count" }, // wider than the head
        .{ .{.{ "llama.rope.scaling.type", "yarn" }}, "llama.rope.scaling.type" },
        .{ .{ .{ "llama.rope.scaling.type", "linear" }, .{ "llama.rope.scaling.factor", 0.5 } }, "llama.rope.scaling.factor" },
        .{ .{.{ "llama.attention.key_length", 1 << 20 }}, "llama.attention.key_length" },
        .{ .{.{ "llama.attention.value_length", 1 << 20 }}, "llama.attention.key_length" },
    }) |case| {
        const bytes = try sample(case[0]);
        defer testing.allocator.free(bytes);
        var f = try gguf.File.parse(testing.allocator, bytes);
        defer f.close(testing.io);
        var diag: Diag = .{};
        try testing.expectError(error.BadValue, HParams.fromGguf(&f, "llama", &diag));
        try testing.expect(std.mem.indexOf(u8, diag.text(), case[1]) != null);
    }
}
