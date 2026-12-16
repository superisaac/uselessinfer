//! Maps GGUF tensors to the roles the decoder needs, checks their types and shapes, and exposes
//! them as tensors over the file's memory. Nothing is copied when the file is memory-mapped.
const std = @import("std");
const Allocator = std.mem.Allocator;
const gguf = @import("../gguf/gguf.zig");
const backend = @import("../backend/backend.zig");
const DType = @import("../core/dtype.zig").DType;
const Diag = @import("../core/diag.zig").Diag;
const HParams = @import("hparams.zig").HParams;

const Backend = backend.Backend;
const Buffer = backend.Buffer;
const Tensor = backend.Tensor;

pub const Error = error{
    /// A tensor the architecture needs is not in the file.
    MissingTensor,
    /// A tensor has a type the backend cannot use or a shape that contradicts the metadata.
    BadTensor,
} || Allocator.Error || backend.Error;

/// Upper bound on the vocabulary, far above any real model.
const max_vocab = 1 << 24;

pub const Layer = struct {
    attn_norm: Tensor,
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    wo: Tensor,
    ffn_norm: Tensor,
    ffn_gate: Tensor,
    ffn_up: Tensor,
    ffn_down: Tensor,
};

pub const Weights = struct {
    gpa: Allocator,
    be: Backend,
    /// The memory the tensors below point into (see `Buffer.host_off`).
    bufs: []Buffer,
    /// True when `bufs` were allocated here and are freed on `deinit`; wrapped mappings are not.
    owns_bufs: bool,
    n_vocab: u32,
    token_embd: Tensor,
    output_norm: Tensor,
    /// The logits projection; the same tensor as `token_embd` when the model ties them.
    output: Tensor,
    /// Optional per-pair rope frequency divisors (Llama 3).
    rope_freqs: ?Tensor,
    layers: []Layer,

    /// `f` must outlive the result. On failure `diag` names the offending tensor.
    pub fn load(gpa: Allocator, be: Backend, f: *const gguf.File, hp: HParams, diag: *Diag) Error!Weights {
        var w: Weights = .{
            .gpa = gpa,
            .be = be,
            .bufs = &.{},
            .owns_bufs = false,
            .n_vocab = 0,
            .token_embd = undefined,
            .output_norm = undefined,
            .output = undefined,
            .rope_freqs = null,
            .layers = &.{},
        };
        if (f.hostMemory()) |mem| {
            w.bufs = try be.wrapHost(gpa, mem);
        } else {
            // A file parsed from memory (tests, fixtures): give the backend its own copy.
            w.bufs = try gpa.alloc(Buffer, 1);
            errdefer gpa.free(w.bufs);
            w.bufs[0] = try be.alloc(f.bytes.len, .weights);
            errdefer be.free(w.bufs[0]);
            try be.upload(w.bufs[0], 0, f.bytes);
            w.owns_bufs = true;
        }
        errdefer w.deinit();

        var l: Loader = .{ .f = f, .be = be, .bufs = w.bufs, .diag = diag };
        const embd = f.tensor("token_embd.weight") orelse return l.missing("token_embd.weight");
        if (embd.ne[1] == 0 or embd.ne[1] > max_vocab)
            return diag.fail(error.BadTensor, "token_embd.weight has an implausible vocabulary size {d}", .{embd.ne[1]});
        w.n_vocab = @intCast(embd.ne[1]);
        w.token_embd = try l.tensor("token_embd.weight", .matrix, &.{ hp.n_embd, w.n_vocab });
        w.output_norm = try l.tensor("output_norm.weight", .norm, &.{hp.n_embd});
        w.output = if (f.tensor("output.weight") != null)
            try l.tensor("output.weight", .matrix, &.{ hp.n_embd, w.n_vocab })
        else
            w.token_embd;
        if (f.tensor("rope_freqs.weight") != null) w.rope_freqs = try l.tensor("rope_freqs.weight", .norm, &.{hp.rope_dims / 2});

        w.layers = try gpa.alloc(Layer, hp.n_layer);
        for (w.layers, 0..) |*layer, i| {
            var name: Name = .{ .layer = i };
            layer.* = .{
                .attn_norm = try l.tensor(name.get("attn_norm"), .norm, &.{hp.n_embd}),
                .wq = try l.tensor(name.get("attn_q"), .matrix, &.{ hp.n_embd, hp.qDim() }),
                .wk = try l.tensor(name.get("attn_k"), .matrix, &.{ hp.n_embd, hp.kDim() }),
                .wv = try l.tensor(name.get("attn_v"), .matrix, &.{ hp.n_embd, hp.vDim() }),
                .wo = try l.tensor(name.get("attn_output"), .matrix, &.{ hp.n_head * hp.head_dim_v, hp.n_embd }),
                .ffn_norm = try l.tensor(name.get("ffn_norm"), .norm, &.{hp.n_embd}),
                .ffn_gate = try l.tensor(name.get("ffn_gate"), .matrix, &.{ hp.n_embd, hp.n_ff }),
                .ffn_up = try l.tensor(name.get("ffn_up"), .matrix, &.{ hp.n_embd, hp.n_ff }),
                .ffn_down = try l.tensor(name.get("ffn_down"), .matrix, &.{ hp.n_ff, hp.n_embd }),
            };
        }
        return w;
    }

    pub fn deinit(w: *Weights) void {
        w.gpa.free(w.layers);
        if (w.owns_bufs) for (w.bufs) |b| w.be.free(b);
        w.gpa.free(w.bufs);
        w.* = undefined;
    }

    /// Bytes of weights that stay mapped (what a run keeps resident at most).
    pub fn nbytes(w: *const Weights) usize {
        var n = w.token_embd.nbytes() + w.output_norm.nbytes();
        if (w.output.buf != w.token_embd.buf or w.output.off != w.token_embd.off) n += w.output.nbytes();
        for (w.layers) |l| {
            inline for (std.meta.fields(Layer)) |field| n += @field(l, field.name).nbytes();
        }
        return n;
    }
};

const Kind = enum {
    /// Any weight type the backend supports.
    matrix,
    /// Always f32 (the normalization kernels read f32 weights).
    norm,
};

/// `blk.{layer}.{part}.weight` without allocating.
const Name = struct {
    layer: usize,
    buf: [64]u8 = undefined,

    fn get(n: *Name, part: []const u8) []const u8 {
        return std.fmt.bufPrint(&n.buf, "blk.{d}.{s}.weight", .{ n.layer, part }) catch "?";
    }
};

const Loader = struct {
    f: *const gguf.File,
    be: Backend,
    bufs: []const Buffer,
    diag: *Diag,

    fn missing(l: *Loader, name: []const u8) Error {
        return l.diag.fail(error.MissingTensor, "tensor '{s}' is missing", .{name});
    }

    /// The tensor `name`, checked against the expected dims (`ne[0]` innermost).
    fn tensor(l: *Loader, name: []const u8, kind: Kind, ne: []const u32) Error!Tensor {
        const info = l.f.tensor(name) orelse return l.missing(name);
        const dtype = DType.fromGgml(info.type) orelse
            return l.diag.fail(error.BadTensor, "tensor '{s}' has unsupported type {s}", .{ name, info.type.name() });
        if (dtype == .i32) return l.diag.fail(error.BadTensor, "tensor '{s}' is an integer tensor", .{name});
        if (kind == .norm and dtype != .f32)
            return l.diag.fail(error.BadTensor, "tensor '{s}' must be f32 but is {s}", .{ name, dtype.name() });
        if (!l.be.caps().weight_dtypes.contains(dtype))
            return l.diag.fail(error.BadTensor, "tensor '{s}': the backend cannot use {s} weights", .{ name, dtype.name() });

        var want: [4]u64 = .{ 1, 1, 1, 1 };
        for (ne, 0..) |n, i| want[i] = n;
        if (!std.mem.eql(u64, &want, &info.ne)) return l.diag.fail(
            error.BadTensor,
            "tensor '{s}' has shape {d}x{d}x{d}x{d} but the metadata implies {d}x{d}x{d}x{d}",
            .{ name, info.ne[0], info.ne[1], info.ne[2], info.ne[3], want[0], want[1], want[2], want[3] },
        );
        if (info.ne[0] % dtype.blockElems() != 0)
            return l.diag.fail(error.BadTensor, "tensor '{s}': row length {d} is not a multiple of the {s} block size", .{ name, info.ne[0], dtype.name() });

        const abs = std.math.cast(usize, l.f.tensorFileOffset(info)) orelse return l.diag.fail(error.BadTensor, "tensor '{s}' is out of range", .{name});
        for (l.bufs) |*b| {
            if (abs < b.host_off or abs - b.host_off > b.len) continue;
            const t = Tensor.init(b, abs - b.host_off, dtype, ne);
            if (t.fits()) {
                if (t.nbytes() != info.nbytes) break;
                return t;
            }
        }
        return l.diag.fail(error.BadTensor, "tensor '{s}' does not lie inside the mapped file", .{name});
    }
};

const testing = std.testing;
const fixture = @import("fixture.zig");
const cpu = @import("../backend/cpu/cpu.zig");

fn loadFixture(o: fixture.Options, hp_override: ?HParams, diag: *Diag) !struct { bytes: []u8, f: gguf.File, w: Weights, be: Backend } {
    const bytes = try fixture.tinyLlama(testing.allocator, o);
    errdefer testing.allocator.free(bytes);
    var f = try gguf.File.parse(testing.allocator, bytes);
    errdefer f.close(testing.io);
    const be = try cpu.create(testing.allocator);
    errdefer be.deinit();
    const hp = hp_override orelse try HParams.fromGguf(&f, "llama", diag);
    const w = try Weights.load(testing.allocator, be, &f, hp, diag);
    return .{ .bytes = bytes, .f = f, .w = w, .be = be };
}

fn release(r: anytype) void {
    var w = r.w;
    w.deinit();
    r.be.deinit();
    var f = r.f;
    f.close(testing.io);
    testing.allocator.free(r.bytes);
}

test "a fixture loads, with tied and untied outputs" {
    inline for (.{ false, true }) |untied| {
        var diag: Diag = .{};
        const r = try loadFixture(.{ .dtype = .q8_0, .untied = untied }, null, &diag);
        defer release(r);
        const w = r.w;
        try testing.expectEqual(@as(u32, 40), w.n_vocab);
        try testing.expectEqual(@as(usize, 2), w.layers.len);
        try testing.expectEqual(DType.q8_0, w.layers[1].wq.dtype);
        try testing.expectEqual(@as(u32, 96), w.layers[0].wq.ne[1]); // 4 heads x 24
        try testing.expectEqual(@as(u32, 48), w.layers[0].wk.ne[1]); // 2 kv heads x 24
        try testing.expectEqual(DType.f32, w.layers[0].attn_norm.dtype);
        try testing.expectEqual(untied, w.output.off != w.token_embd.off);
        try testing.expect(w.rope_freqs == null);
        // Every tensor lies inside the copied file.
        for (w.layers) |l| try testing.expect(l.ffn_down.fits() and l.attn_norm.fits());
        try testing.expect(w.nbytes() < r.bytes.len);
    }
}

test "problems are reported with the tensor name" {
    var diag: Diag = .{};
    const r = try loadFixture(.{}, null, &diag);
    defer release(r);
    var hp = try HParams.fromGguf(&r.f, "llama", &diag);

    hp.n_layer = 3; // the file has two layers
    try testing.expectError(error.MissingTensor, Weights.load(testing.allocator, r.be, &r.f, hp, &diag));
    try testing.expect(std.mem.indexOf(u8, diag.text(), "blk.2.attn_norm.weight") != null);

    hp.n_layer = 2;
    hp.n_ff = 64; // the file has 96
    try testing.expectError(error.BadTensor, Weights.load(testing.allocator, r.be, &r.f, hp, &diag));
    try testing.expect(std.mem.indexOf(u8, diag.text(), "blk.0.ffn_gate.weight") != null);
    try testing.expect(std.mem.indexOf(u8, diag.text(), "64") != null);
}

test "norm weights must be f32" {
    var gw = try gguf.Writer.init(testing.allocator, 32);
    defer gw.deinit();
    const zeros = [_]u8{0} ** (64 * 40 * 4);
    try gw.addTensor("token_embd.weight", .f32, &.{ 64, 40 }, &zeros);
    try gw.addTensor("output_norm.weight", .q8_0, &.{64}, zeros[0..68]); // two q8_0 blocks
    const bytes = try gw.finish();
    defer testing.allocator.free(bytes);
    var f = try gguf.File.parse(testing.allocator, bytes);
    defer f.close(testing.io);
    const be = try cpu.create(testing.allocator);
    defer be.deinit();
    const hp: HParams = .{
        .n_layer = 1,
        .n_ctx_train = 0,
        .n_embd = 64,
        .n_ff = 96,
        .n_head = 4,
        .n_head_kv = 2,
        .head_dim = 24,
        .head_dim_v = 24,
        .rms_eps = 1e-5,
        .rope_dims = 24,
        .rope_base = 1e4,
        .rope_freq_scale = 1,
    };
    var diag: Diag = .{};
    try testing.expectError(error.BadTensor, Weights.load(testing.allocator, be, &f, hp, &diag));
    try testing.expect(std.mem.indexOf(u8, diag.text(), "output_norm.weight") != null);
    try testing.expect(std.mem.indexOf(u8, diag.text(), "must be f32") != null);
}
