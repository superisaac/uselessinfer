//! A deterministic tiny llama model as GGUF bytes, so tests need no model files. The weights are
//! random but scaled so activations stay of order one; they carry no tokenizer.
const std = @import("std");
const Allocator = std.mem.Allocator;
const gguf = @import("../gguf/gguf.zig");
const quant = @import("../quant/formats.zig");
const backend = @import("../backend/backend.zig");
const cpu = @import("../backend/cpu/cpu.zig");
const Diag = @import("../core/diag.zig").Diag;
const DType = @import("../core/dtype.zig").DType;

pub const Options = struct {
    n_layer: u32 = 2,
    n_embd: u32 = 64,
    n_head: u32 = 4,
    n_head_kv: u32 = 2,
    head_dim: u32 = 24,
    n_ff: u32 = 96,
    n_vocab: u32 = 40,
    n_ctx: u32 = 64,
    /// Rotated dimensions per head; 0 means all of them.
    rope_dims: u32 = 0,
    rope_base: f32 = 10000,
    /// Linear rope scaling: positions are divided by this (1 writes no scaling keys).
    rope_linear_factor: f32 = 1,
    /// Type of the matrices (norms are f32). Every row length must be a multiple of its block
    /// size: 32 for q8_0 and q4_0, 256 for q6_k.
    dtype: DType = .f32,
    /// Give the model its own `output.weight` instead of tying it to the embedding.
    untied: bool = false,
    /// Written as `llama.attention.sliding_window` when not 0 (whether any layer slides is up to the `Arch`).
    sliding_window: u32 = 0,
    seed: u64 = 1,
};

pub fn tinyLlama(gpa: Allocator, o: Options) ![]u8 {
    var w = try gguf.Writer.init(gpa, 32);
    defer w.deinit();
    try w.addString("general.architecture", "llama");
    try w.addU32("llama.block_count", o.n_layer);
    try w.addU32("llama.context_length", o.n_ctx);
    try w.addU32("llama.embedding_length", o.n_embd);
    try w.addU32("llama.feed_forward_length", o.n_ff);
    try w.addU32("llama.attention.head_count", o.n_head);
    try w.addU32("llama.attention.head_count_kv", o.n_head_kv);
    try w.addU32("llama.attention.key_length", o.head_dim);
    try w.addU32("llama.attention.value_length", o.head_dim);
    try w.addF32("llama.attention.layer_norm_rms_epsilon", 1e-5);
    try w.addU32("llama.rope.dimension_count", if (o.rope_dims == 0) o.head_dim else o.rope_dims);
    try w.addF32("llama.rope.freq_base", o.rope_base);
    if (o.sliding_window != 0) try w.addU32("llama.attention.sliding_window", o.sliding_window);
    if (o.rope_linear_factor != 1) {
        try w.addString("llama.rope.scaling.type", "linear");
        try w.addF32("llama.rope.scaling.factor", o.rope_linear_factor);
    }

    var prng = std.Random.DefaultPrng.init(o.seed);
    var m: Maker = .{ .w = &w, .gpa = gpa, .rng = prng.random(), .dtype = o.dtype };
    defer m.deinit();

    try m.matrix("token_embd.weight", o.n_embd, o.n_vocab, 0.5);
    try m.norm("output_norm.weight", o.n_embd);
    if (o.untied) try m.matrix("output.weight", o.n_embd, o.n_vocab, 1 / @sqrt(@as(f32, @floatFromInt(o.n_embd))));
    const q_dim = o.n_head * o.head_dim;
    const kv_dim = o.n_head_kv * o.head_dim;
    for (0..o.n_layer) |l| {
        try m.layerNorm(l, "attn_norm", o.n_embd);
        try m.layerMatrix(l, "attn_q", o.n_embd, q_dim);
        try m.layerMatrix(l, "attn_k", o.n_embd, kv_dim);
        try m.layerMatrix(l, "attn_v", o.n_embd, kv_dim);
        try m.layerMatrix(l, "attn_output", q_dim, o.n_embd);
        try m.layerNorm(l, "ffn_norm", o.n_embd);
        try m.layerMatrix(l, "ffn_gate", o.n_embd, o.n_ff);
        try m.layerMatrix(l, "ffn_up", o.n_embd, o.n_ff);
        try m.layerMatrix(l, "ffn_down", o.n_ff, o.n_embd);
    }
    return w.finish();
}

/// A generated model loaded on a backend, with everything it needs to stay alive in one place (for tests).
pub const Loaded = struct {
    gpa: Allocator,
    bytes: []u8,
    file: gguf.File,
    be: backend.Backend,
    model: @import("model.zig").Model,

    /// On a CPU backend made from `cpu_opts`.
    pub fn init(gpa: Allocator, opts: Options, cpu_opts: cpu.Options) !*Loaded {
        return initOn(gpa, opts, try cpu.createWith(gpa, std.testing.io, cpu_opts));
    }

    /// On `be`, which the result owns from here on: `deinit` releases it, and so does a failure of this function.
    pub fn initOn(gpa: Allocator, opts: Options, be: backend.Backend) !*Loaded {
        errdefer be.deinit();
        const l = try gpa.create(Loaded);
        errdefer gpa.destroy(l);
        l.gpa = gpa;
        l.be = be;
        l.bytes = try tinyLlama(gpa, opts);
        errdefer gpa.free(l.bytes);
        l.file = try gguf.File.parse(gpa, l.bytes);
        errdefer l.file.close(std.testing.io);
        var diag: Diag = .{};
        l.model = @TypeOf(l.model).load(gpa, l.be, &l.file, &diag) catch |err| {
            std.debug.print("load failed: {s}\n", .{diag.text()});
            return err;
        };
        return l;
    }

    pub fn deinit(l: *Loaded) void {
        l.model.deinit();
        l.be.deinit();
        l.file.close(std.testing.io);
        l.gpa.free(l.bytes);
        l.gpa.destroy(l);
    }
};

const Maker = struct {
    w: *gguf.Writer,
    gpa: Allocator,
    rng: std.Random,
    dtype: DType,
    scratch: std.ArrayList(u8) = .empty,

    fn deinit(m: *Maker) void {
        m.scratch.deinit(m.gpa);
    }

    fn layerName(buf: []u8, l: usize, part: []const u8) []const u8 {
        return std.fmt.bufPrint(buf, "blk.{d}.{s}.weight", .{ l, part }) catch unreachable;
    }

    fn layerNorm(m: *Maker, l: usize, part: []const u8, n: u32) !void {
        var buf: [64]u8 = undefined;
        try m.norm(layerName(&buf, l, part), n);
    }

    fn layerMatrix(m: *Maker, l: usize, part: []const u8, n_in: u32, n_out: u32) !void {
        var buf: [64]u8 = undefined;
        try m.matrix(layerName(&buf, l, part), n_in, n_out, 1 / @sqrt(@as(f32, @floatFromInt(n_in))));
    }

    /// Norm weights are near one so they neither silence nor blow up the stream.
    fn norm(m: *Maker, name: []const u8, n: u32) !void {
        const vals = try m.gpa.alloc(f32, n);
        defer m.gpa.free(vals);
        for (vals) |*v| v.* = 1 + 0.1 * m.rng.floatNorm(f32);
        try m.w.addTensor(name, DType.f32.ggml(), &.{n}, std.mem.sliceAsBytes(vals));
    }

    /// `[n_in, n_out]`: one encoded row of `n_in` values per output.
    fn matrix(m: *Maker, name: []const u8, n_in: u32, n_out: u32, std_dev: f32) !void {
        const row_bytes = m.dtype.rowBytes(n_in);
        try m.scratch.resize(m.gpa, row_bytes * n_out + 64);
        // Rows must be aligned for the f32/f16 encoders.
        const base = std.mem.alignForward(usize, @intFromPtr(m.scratch.items.ptr), 64) - @intFromPtr(m.scratch.items.ptr);
        const bytes = m.scratch.items[base..][0 .. row_bytes * n_out];
        for (0..n_out) |r| fillRow(m.dtype, m.rng, std_dev, bytes[r * row_bytes ..][0..row_bytes], n_in);
        try m.w.addTensor(name, m.dtype.ggml(), &.{ n_in, n_out }, bytes);
    }
};

/// Largest row the float encoders below stage on the stack.
const max_row = 2048;

fn fillRow(dtype: DType, rng: std.Random, std_dev: f32, row: []u8, n: usize) void {
    std.debug.assert(n <= max_row);
    switch (dtype) {
        .f32, .f16, .bf16, .q8_0 => {
            var vals: [max_row]f32 = undefined;
            for (vals[0..n]) |*v| v.* = rng.floatNorm(f32) * std_dev;
            quant.get(dtype).quantizeRow.?(&vals, row.ptr, n);
        },
        // Formats we can only decode: random bits under a small scale are valid blocks.
        .q4_0 => {
            const block = 18;
            var i: usize = 0;
            while (i < row.len) : (i += block) {
                putF16(row[i..], std_dev / 4);
                rng.bytes(row[i + 2 ..][0 .. block - 2]);
            }
        },
        .q4_k => {
            const block = 144;
            var i: usize = 0;
            while (i < row.len) : (i += block) {
                putF16(row[i..], std_dev / 16);
                putF16(row[i + 2 ..], std_dev / 32);
                rng.bytes(row[i + 4 ..][0 .. block - 4]); // scales and quants
            }
        },
        .q5_k => {
            const block = 176;
            var i: usize = 0;
            while (i < row.len) : (i += block) {
                putF16(row[i..], std_dev / 16);
                putF16(row[i + 2 ..], std_dev / 32);
                rng.bytes(row[i + 4 ..][0 .. block - 4]); // scales, qh and quants
            }
        },
        .q6_k => {
            const block = 210;
            var i: usize = 0;
            while (i < row.len) : (i += block) {
                rng.bytes(row[i..][0..192]); // ql and qh
                for (row[i + 192 ..][0..16]) |*s| s.* = @bitCast(rng.intRangeAtMost(i8, -8, 8));
                putF16(row[i + 208 ..], std_dev / 64);
            }
        },
        .i32, .q8_k => unreachable,
    }
}

fn putF16(dst: []u8, v: f32) void {
    std.mem.writeInt(u16, dst[0..2], @bitCast(@as(f16, @floatCast(v))), .little);
}

test "the fixture parses and has the expected tensors" {
    inline for (.{ DType.f32, DType.f16, DType.q8_0, DType.q4_0 }) |dt| {
        const untied = dt == .q8_0;
        const bytes = try tinyLlama(std.testing.allocator, .{ .dtype = dt, .untied = untied });
        defer std.testing.allocator.free(bytes);
        var f = try gguf.File.parse(std.testing.allocator, bytes);
        defer f.close(std.testing.io);
        // token_embd + output_norm + 9 per layer (+ output when untied)
        try std.testing.expectEqual(@as(usize, 2 + 2 * 9) + @intFromBool(untied), f.tensors.len);
        const wq = f.tensor("blk.1.attn_q.weight").?;
        try std.testing.expectEqual(dt.ggml(), wq.type);
        try std.testing.expectEqual(@as(u64, 64), wq.ne[0]);
        try std.testing.expectEqual(@as(u64, 96), wq.ne[1]);
        try std.testing.expectEqual(DType.f32.ggml(), f.tensor("blk.0.ffn_norm.weight").?.type);
    }
}

test "the fixture is deterministic and seeded" {
    const a = try tinyLlama(std.testing.allocator, .{});
    defer std.testing.allocator.free(a);
    const b = try tinyLlama(std.testing.allocator, .{});
    defer std.testing.allocator.free(b);
    const c = try tinyLlama(std.testing.allocator, .{ .seed = 2 });
    defer std.testing.allocator.free(c);
    try std.testing.expectEqualSlices(u8, a, b);
    try std.testing.expect(!std.mem.eql(u8, a, c));
}

test "the K-quant fixture has one tensor per weight with the block size" {
    inline for (.{ DType.q4_k, DType.q5_k, DType.q6_k }) |dt| {
        const bytes = try tinyLlama(std.testing.allocator, .{ .n_embd = 256, .head_dim = 64, .n_ff = 256, .n_vocab = 64, .dtype = dt });
        defer std.testing.allocator.free(bytes);
        var f = try gguf.File.parse(std.testing.allocator, bytes);
        defer f.close(std.testing.io);
        const wq = f.tensor("blk.1.attn_q.weight").?;
        try std.testing.expectEqual(dt.ggml(), wq.type);
        try std.testing.expectEqual(@as(u64, 256), wq.ne[0]);
        try std.testing.expectEqual(@as(u64, 256), wq.ne[1]);
    }
}
