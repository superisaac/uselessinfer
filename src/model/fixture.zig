//! A deterministic tiny model as GGUF bytes, so tests need no model files: llama by default, any architecture of the
//! registry through `Options.arch` (with its qk-norm weights), and a mixture-of-experts feed-forward block when `n_expert`
//! is set. The weights are random but scaled so activations stay of order one; they carry no tokenizer.
const std = @import("std");
const Allocator = std.mem.Allocator;
const gguf = @import("../gguf/gguf.zig");
const quant = @import("../quant/formats.zig");
const backend = @import("../backend/backend.zig");
const cpu = @import("../backend/cpu/cpu.zig");
const bpe = @import("../tokenizer/bpe.zig");
const Diag = @import("../core/diag.zig").Diag;
const DType = @import("../core/dtype.zig").DType;
const arch_mod = @import("arch.zig");

pub const Options = struct {
    /// `general.architecture`, which names the keys and says which tensors the model has (qk-norm, experts).
    arch: []const u8 = "llama",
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
    /// Experts per feed-forward block and how many a token uses; 0 experts is a dense model.
    n_expert: u32 = 0,
    n_expert_used: u32 = 0,
    /// Feed-forward width of an expert; 0 means `n_ff`.
    n_ff_exp: u32 = 0,
    /// A block every token goes through besides the experts: how many of them, and the total width (0: `n_ff_exp` each).
    n_expert_shared: u32 = 0,
    n_ff_shexp: u32 = 0,
    /// The first layers keep a dense feed-forward block.
    n_dense_leading: u32 = 0,
    /// Written as `{arch}.expert_weights_norm` when not null, and as `expert_weights_scale` when not 1.
    expert_weights_norm: ?bool = null,
    expert_weights_scale: f32 = 1,
    seed: u64 = 1,
    /// Give the file a byte-level BPE tokenizer (`tokenizer_vocab` entries: the 256 bytes, three special tokens and two
    /// merges; the vocabulary of the model grows to at least that), and this chat template when it is not empty.
    tokenizer: bool = false,
    chat_template: []const u8 = "",
};

/// Entries of the fixture tokenizer: ids 0 .. 255 are the bytes, then these.
pub const tokenizer_vocab = 261;
pub const tok_eot = 256; // <|endoftext|>, BOS
pub const tok_im_start = 257;
pub const tok_im_end = 258; // EOS
pub const tok_th = 259; // merge of "t" and "h"
pub const tok_the = 260; // merge of "th" and "e"

fn addTokenizer(gpa: Allocator, w: *gguf.Writer, n_vocab: u32, chat_template: []const u8) !void {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const texts = try arena.alloc([]const u8, n_vocab);
    const types = try arena.alloc(i32, n_vocab);
    for (0..256) |b| {
        const buf = try arena.create([2]u8);
        texts[b] = bpe.mappedChar(@intCast(b), buf);
        types[b] = 1;
    }
    const specials = [_]struct { text: []const u8, ty: i32 }{
        .{ .text = "<|endoftext|>", .ty = 3 },
        .{ .text = "<|im_start|>", .ty = 3 },
        .{ .text = "<|im_end|>", .ty = 3 },
        .{ .text = "th", .ty = 1 },
        .{ .text = "the", .ty = 1 },
    };
    for (specials, 256..) |sp, i| {
        texts[i] = sp.text;
        types[i] = sp.ty;
    }
    for (tokenizer_vocab..n_vocab) |i| {
        texts[i] = try std.fmt.allocPrint(arena, "<unused{d}>", .{i});
        types[i] = 5;
    }
    try w.addString("tokenizer.ggml.model", "gpt2");
    try w.addString("tokenizer.ggml.pre", "gpt2");
    try w.addStringArray("tokenizer.ggml.tokens", texts);
    try w.addI32Array("tokenizer.ggml.token_type", types);
    try w.addStringArray("tokenizer.ggml.merges", &.{ "t h", "th e" });
    try w.addU32("tokenizer.ggml.bos_token_id", tok_eot);
    try w.addU32("tokenizer.ggml.eos_token_id", tok_im_end);
    try w.addBool("tokenizer.ggml.add_bos_token", false);
    if (chat_template.len > 0) try w.addString("tokenizer.chat_template", chat_template);
}

/// The `{arch}.{suffix}` key.
fn key(buf: []u8, arch: []const u8, suffix: []const u8) []const u8 {
    return std.fmt.bufPrint(buf, "{s}.{s}", .{ arch, suffix }) catch unreachable;
}

pub fn tinyLlama(gpa: Allocator, o: Options) ![]u8 {
    const arch = arch_mod.find(o.arch).?;
    var w = try gguf.Writer.init(gpa, 32);
    defer w.deinit();
    var kb: [64]u8 = undefined;
    try w.addString("general.architecture", o.arch);
    try w.addU32(key(&kb, o.arch, "block_count"), o.n_layer);
    try w.addU32(key(&kb, o.arch, "context_length"), o.n_ctx);
    try w.addU32(key(&kb, o.arch, "embedding_length"), o.n_embd);
    try w.addU32(key(&kb, o.arch, "feed_forward_length"), o.n_ff);
    try w.addU32(key(&kb, o.arch, "attention.head_count"), o.n_head);
    try w.addU32(key(&kb, o.arch, "attention.head_count_kv"), o.n_head_kv);
    try w.addU32(key(&kb, o.arch, "attention.key_length"), o.head_dim);
    try w.addU32(key(&kb, o.arch, "attention.value_length"), o.head_dim);
    try w.addF32(key(&kb, o.arch, "attention.layer_norm_rms_epsilon"), 1e-5);
    try w.addU32(key(&kb, o.arch, "rope.dimension_count"), if (o.rope_dims == 0) o.head_dim else o.rope_dims);
    try w.addF32(key(&kb, o.arch, "rope.freq_base"), o.rope_base);
    if (o.sliding_window != 0) try w.addU32(key(&kb, o.arch, "attention.sliding_window"), o.sliding_window);
    if (o.rope_linear_factor != 1) {
        try w.addString(key(&kb, o.arch, "rope.scaling.type"), "linear");
        try w.addF32(key(&kb, o.arch, "rope.scaling.factor"), o.rope_linear_factor);
    }
    const n_ff_exp = if (o.n_ff_exp == 0) o.n_ff else o.n_ff_exp;
    const n_ff_shexp = if (o.n_ff_shexp == 0) n_ff_exp * o.n_expert_shared else o.n_ff_shexp;
    if (o.n_expert > 0) {
        try w.addU32(key(&kb, o.arch, "expert_count"), o.n_expert);
        try w.addU32(key(&kb, o.arch, "expert_used_count"), o.n_expert_used);
        if (o.n_ff_exp != 0) try w.addU32(key(&kb, o.arch, "expert_feed_forward_length"), o.n_ff_exp);
        if (o.n_expert_shared > 0) {
            try w.addU32(key(&kb, o.arch, "expert_shared_count"), o.n_expert_shared);
            if (o.n_ff_shexp != 0) try w.addU32(key(&kb, o.arch, "expert_shared_feed_forward_length"), o.n_ff_shexp);
        }
        if (o.n_dense_leading > 0) try w.addU32(key(&kb, o.arch, "leading_dense_block_count"), o.n_dense_leading);
        if (o.expert_weights_norm) |v| try w.addBool(key(&kb, o.arch, "expert_weights_norm"), v);
        if (o.expert_weights_scale != 1) try w.addF32(key(&kb, o.arch, "expert_weights_scale"), o.expert_weights_scale);
    }

    const n_vocab = if (o.tokenizer) @max(o.n_vocab, tokenizer_vocab) else o.n_vocab;
    if (o.tokenizer) try addTokenizer(gpa, &w, n_vocab, o.chat_template);

    var prng = std.Random.DefaultPrng.init(o.seed);
    var m: Maker = .{ .w = &w, .gpa = gpa, .rng = prng.random(), .dtype = o.dtype };
    defer m.deinit();

    try m.matrix("token_embd.weight", o.n_embd, n_vocab, 0.5);
    try m.norm("output_norm.weight", o.n_embd);
    if (o.untied) try m.matrix("output.weight", o.n_embd, n_vocab, 1 / @sqrt(@as(f32, @floatFromInt(o.n_embd))));
    const q_dim = o.n_head * o.head_dim;
    const kv_dim = o.n_head_kv * o.head_dim;
    for (0..o.n_layer) |l| {
        try m.layerNorm(l, "attn_norm", o.n_embd);
        try m.layerMatrix(l, "attn_q", o.n_embd, q_dim);
        try m.layerMatrix(l, "attn_k", o.n_embd, kv_dim);
        try m.layerMatrix(l, "attn_v", o.n_embd, kv_dim);
        try m.layerMatrix(l, "attn_output", q_dim, o.n_embd);
        switch (arch.qk_norm) {
            .none => {},
            .full_width => {
                try m.layerNorm(l, "attn_q_norm", q_dim);
                try m.layerNorm(l, "attn_k_norm", kv_dim);
            },
            .per_head => {
                try m.layerNorm(l, "attn_q_norm", o.head_dim);
                try m.layerNorm(l, "attn_k_norm", o.head_dim);
            },
        }
        try m.layerNorm(l, "ffn_norm", o.n_embd);
        if (o.n_expert > 0 and l >= o.n_dense_leading) {
            try m.layerTensor(l, "ffn_gate_inp", .f32, &.{ o.n_embd, o.n_expert }, 1 / @sqrt(@as(f32, @floatFromInt(o.n_embd))));
            try m.layerExperts(l, "ffn_gate_exps", o.n_embd, n_ff_exp, o.n_expert);
            try m.layerExperts(l, "ffn_up_exps", o.n_embd, n_ff_exp, o.n_expert);
            try m.layerExperts(l, "ffn_down_exps", n_ff_exp, o.n_embd, o.n_expert);
            if (o.n_expert_shared > 0) {
                try m.layerMatrix(l, "ffn_gate_shexp", o.n_embd, n_ff_shexp);
                try m.layerMatrix(l, "ffn_up_shexp", o.n_embd, n_ff_shexp);
                try m.layerMatrix(l, "ffn_down_shexp", n_ff_shexp, o.n_embd);
            }
        } else {
            try m.layerMatrix(l, "ffn_gate", o.n_embd, o.n_ff);
            try m.layerMatrix(l, "ffn_up", o.n_embd, o.n_ff);
            try m.layerMatrix(l, "ffn_down", o.n_ff, o.n_embd);
        }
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

    /// `n_expert` matrices of `[n_in, n_out]`, stacked into one 3-D tensor.
    fn layerExperts(m: *Maker, l: usize, part: []const u8, n_in: u32, n_out: u32, n_expert: u32) !void {
        try m.layerTensor(l, part, m.dtype, &.{ n_in, n_out, n_expert }, 1 / @sqrt(@as(f32, @floatFromInt(n_in))));
    }

    /// A tensor of any shape whose rows are `dims[0]` long, of type `dtype`.
    fn layerTensor(m: *Maker, l: usize, part: []const u8, dtype: DType, dims: []const u32, std_dev: f32) !void {
        var buf: [64]u8 = undefined;
        try m.rows(layerName(&buf, l, part), dtype, dims, std_dev);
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
        try m.rows(name, m.dtype, &.{ n_in, n_out }, std_dev);
    }

    /// A tensor of `dims` (the first is a row's length) with random rows of `dtype`.
    fn rows(m: *Maker, name: []const u8, dtype: DType, dims: []const u32, std_dev: f32) !void {
        const n_in = dims[0];
        var n_rows: usize = 1;
        for (dims[1..]) |d| n_rows *= d;
        const row_bytes = dtype.rowBytes(n_in);
        try m.scratch.resize(m.gpa, row_bytes * n_rows + 64);
        // Rows must be aligned for the f32/f16 encoders.
        const base = std.mem.alignForward(usize, @intFromPtr(m.scratch.items.ptr), 64) - @intFromPtr(m.scratch.items.ptr);
        const bytes = m.scratch.items[base..][0 .. row_bytes * n_rows];
        for (0..n_rows) |r| fillRow(dtype, m.rng, std_dev, bytes[r * row_bytes ..][0..row_bytes], n_in);
        var ne: [4]u64 = undefined;
        for (dims, 0..) |d, i| ne[i] = d;
        try m.w.addTensor(name, dtype.ggml(), ne[0..dims.len], bytes);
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

test "the mixture-of-experts fixture stacks the experts of a layer into one tensor" {
    const gpa = std.testing.allocator;
    const bytes = try tinyLlama(gpa, .{ .arch = "olmoe", .n_expert = 6, .n_expert_used = 2, .n_ff_exp = 32, .dtype = .q8_0 });
    defer gpa.free(bytes);
    var f = try gguf.File.parse(gpa, bytes);
    defer f.close(std.testing.io);
    // token_embd and output_norm; per layer the attention norm, q, k, v, output, q and k norms, the feed-forward norm,
    // the router and the three stacked expert matrices.
    try std.testing.expectEqual(@as(usize, 2 + 2 * 12), f.tensors.len);
    const gate = f.tensor("blk.1.ffn_gate_exps.weight").?;
    try std.testing.expectEqual(DType.q8_0.ggml(), gate.type);
    try std.testing.expectEqualSlices(u64, &.{ 64, 32, 6, 1 }, &gate.ne);
    try std.testing.expectEqualSlices(u64, &.{ 32, 64, 6, 1 }, &f.tensor("blk.1.ffn_down_exps.weight").?.ne);
    // The router is f32 whatever the type of the matrices, as in the files of llama.cpp.
    const router = f.tensor("blk.0.ffn_gate_inp.weight").?;
    try std.testing.expectEqual(DType.f32.ggml(), router.type);
    try std.testing.expectEqualSlices(u64, &.{ 64, 6, 1, 1 }, &router.ne);
    // OLMoE normalizes q and k over their whole width, and its layers have no dense feed-forward block.
    try std.testing.expectEqual(@as(u64, 4 * 24), f.tensor("blk.0.attn_q_norm.weight").?.ne[0]);
    try std.testing.expectEqual(@as(u64, 2 * 24), f.tensor("blk.0.attn_k_norm.weight").?.ne[0]);
    try std.testing.expect(f.tensor("blk.0.ffn_gate.weight") == null);
    try std.testing.expectEqual(@as(u32, 6), f.getInt(u32, "olmoe.expert_count").?);
    try std.testing.expectEqual(@as(u32, 2), f.getInt(u32, "olmoe.expert_used_count").?);
    try std.testing.expectEqual(@as(u32, 32), f.getInt(u32, "olmoe.expert_feed_forward_length").?);
    try std.testing.expect(f.get("olmoe.expert_weights_norm") == null);
}

test "the fixture can have shared experts, dense leading layers, and a per-head qk-norm" {
    const gpa = std.testing.allocator;
    const bytes = try tinyLlama(gpa, .{
        .arch = "qwen3moe",
        .n_layer = 3,
        .n_dense_leading = 1,
        .n_expert = 4,
        .n_expert_used = 2,
        .n_ff_exp = 32,
        .n_expert_shared = 2,
        .expert_weights_norm = false,
        .expert_weights_scale = 2.5,
    });
    defer gpa.free(bytes);
    var f = try gguf.File.parse(gpa, bytes);
    defer f.close(std.testing.io);
    try std.testing.expect(f.tensor("blk.0.ffn_gate.weight") != null);
    try std.testing.expect(f.tensor("blk.0.ffn_gate_exps.weight") == null);
    try std.testing.expect(f.tensor("blk.2.ffn_gate_exps.weight") != null);
    try std.testing.expect(f.tensor("blk.2.ffn_gate.weight") == null);
    // Two shared experts of an expert's width make one block of twice that width.
    try std.testing.expectEqualSlices(u64, &.{ 64, 64, 1, 1 }, &f.tensor("blk.1.ffn_gate_shexp.weight").?.ne);
    try std.testing.expectEqualSlices(u64, &.{ 64, 64, 1, 1 }, &f.tensor("blk.1.ffn_down_shexp.weight").?.ne);
    try std.testing.expect(f.tensor("blk.0.ffn_gate_shexp.weight") == null);
    // Qwen3 normalizes each head with one weight of the head's width.
    try std.testing.expectEqual(@as(u64, 24), f.tensor("blk.0.attn_q_norm.weight").?.ne[0]);
    try std.testing.expectEqual(@as(u64, 24), f.tensor("blk.0.attn_k_norm.weight").?.ne[0]);
    try std.testing.expectEqual(@as(u32, 1), f.getInt(u32, "qwen3moe.leading_dense_block_count").?);
    try std.testing.expectEqual(@as(u32, 2), f.getInt(u32, "qwen3moe.expert_shared_count").?);
    try std.testing.expectEqual(false, f.getBool("qwen3moe.expert_weights_norm").?);
    try std.testing.expectEqual(@as(f32, 2.5), f.getFloat("qwen3moe.expert_weights_scale").?);
}

test "the fixture can carry a tokenizer that encodes, merges and decodes bytes" {
    const tokenizer = @import("../tokenizer/tokenizer.zig");
    const l = try Loaded.init(std.testing.allocator, .{ .tokenizer = true, .chat_template = "<|im_start|>{{ x }}" }, .{});
    defer l.deinit();
    try std.testing.expectEqual(@as(u32, tokenizer_vocab), l.model.nVocab());
    var tok = try tokenizer.Tokenizer.init(std.testing.allocator, &l.file);
    defer tok.deinit();
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(std.testing.allocator);
    try tok.encode(std.testing.allocator, "the hat<|im_end|>", .{}, &ids);
    // The id of a byte is the byte: "the" merges into one token, " hat" stays four (no merge applies to "h", "a", "t").
    try std.testing.expectEqualSlices(u32, &.{ tok_the, ' ', 'h', 'a', 't', tok_im_end }, ids.items);
    var bytes: std.ArrayList(u8) = .empty;
    defer bytes.deinit(std.testing.allocator);
    for (ids.items) |id| try tok.appendTokenBytes(std.testing.allocator, id, &bytes);
    try std.testing.expectEqualStrings("the hat<|im_end|>", bytes.items);
    try std.testing.expect(tok.isEog(tok_im_end) and !tok.isEog(tok_the));
    try std.testing.expectEqualStrings("<|im_start|>{{ x }}", l.file.getString("tokenizer.chat_template").?);
}
