//! What a cached block is valid for: the architecture, its hyperparameters, the type and shape of every weight tensor
//! plus a sample of their bytes, and the layout of the KV cache (groups, block size, element types). Blocks saved on
//! disk carry this fingerprint, and a block of another model or another quantization is never read back as a hit.
//! The sample (a few KiB from the start, the middle and the end of each tensor) tells fine-tunes of one architecture
//! apart, which the shapes alone cannot.
const std = @import("std");
const decoder = @import("../model/decoder.zig");
const kv_spec = @import("../kv/spec.zig");
const tensor = @import("../core/tensor.zig");

const Sha256 = std.crypto.hash.sha2.Sha256;
const Tensor = tensor.Tensor;

/// Bytes sampled at each of three places of a tensor; a tensor of up to three times this is hashed whole.
const sample_bytes = 4096;

pub const length = Sha256.digest_length;

/// Feed a plain value (integers, floats, bools, enums, optionals, arrays, structs and unions of those) to the hash.
fn feed(h: *Sha256, v: anytype) void {
    const T = @TypeOf(v);
    switch (@typeInfo(T)) {
        .int => h.update(&std.mem.toBytes(std.mem.nativeToLittle(T, v))),
        .float => feed(h, @as(std.meta.Int(.unsigned, @bitSizeOf(T)), @bitCast(v))),
        .bool => feed(h, @as(u8, @intFromBool(v))),
        .@"enum" => feed(h, @as(u32, @intFromEnum(v))),
        .optional => if (v) |x| {
            feed(h, @as(u8, 1));
            feed(h, x);
        } else feed(h, @as(u8, 0)),
        .array => for (v) |x| feed(h, x),
        .pointer => |p| if (p.size == .slice) {
            feed(h, @as(u64, v.len));
            for (v) |x| feed(h, x);
        } else @compileError("cannot fingerprint " ++ @typeName(T)),
        .@"struct" => |s| inline for (s.fields) |f| feed(h, @field(v, f.name)),
        .@"union" => {
            feed(h, @as(u32, @intFromEnum(std.meta.activeTag(v))));
            switch (v) {
                inline else => |x| feed(h, x),
            }
        },
        else => @compileError("cannot fingerprint " ++ @typeName(T)),
    }
}

fn feedTensor(h: *Sha256, t: Tensor) void {
    feed(h, t.dtype);
    feed(h, t.ne);
    if (t.buf.host == null) return;
    const n = t.nbytes();
    const bytes = t.data()[0..n];
    if (n <= 3 * sample_bytes) return h.update(bytes);
    h.update(bytes[0..sample_bytes]);
    h.update(bytes[n / 2 - sample_bytes / 2 ..][0..sample_bytes]);
    h.update(bytes[n - sample_bytes ..]);
}

/// Every tensor reachable from `v` (a layer of the weights: tensors, optional tensors, structs and unions of them).
fn feedTensors(h: *Sha256, v: anytype) void {
    const T = @TypeOf(v);
    if (T == Tensor) return feedTensor(h, v);
    switch (@typeInfo(T)) {
        .optional => if (v) |x| feedTensors(h, x),
        .@"struct" => |s| inline for (s.fields) |f| feedTensors(h, @field(v, f.name)),
        .@"union" => {
            feed(h, @as(u32, @intFromEnum(std.meta.activeTag(v))));
            switch (v) {
                inline else => |x| feedTensors(h, x),
            }
        },
        else => {},
    }
}

pub fn compute(dec: decoder.Decoder, plan: *const kv_spec.Plan) [length]u8 {
    var h = Sha256.init(.{});
    h.update("uselessinfer kv blocks, format 1\x00");
    h.update(dec.arch.name);
    feed(&h, dec.hp);
    feed(&h, dec.w.n_vocab);
    feedTensor(&h, dec.w.token_embd);
    feedTensor(&h, dec.w.output_norm);
    feedTensor(&h, dec.w.output);
    if (dec.w.rope_freqs) |t| feedTensor(&h, t);
    for (dec.w.layers) |l| feedTensors(&h, l);
    feed(&h, plan.dtype_k);
    feed(&h, plan.dtype_v);
    for (plan.groups) |g| {
        feed(&h, g.spec);
        feed(&h, g.block_size);
        feed(&h, g.layers);
    }
    var out: [length]u8 = undefined;
    h.final(&out);
    return out;
}

const testing = std.testing;
const fixture = @import("../model/fixture.zig");

fn fingerprintOf(opts: fixture.Options, cfg: kv_spec.KVConfig) ![length]u8 {
    const l = try fixture.Loaded.init(testing.allocator, opts, .{});
    defer l.deinit();
    const dec = l.model.decoder();
    const specs = try testing.allocator.alloc(kv_spec.KVSpec, dec.hp.n_layer);
    defer testing.allocator.free(specs);
    dec.kvSpecs(specs);
    var plan = try kv_spec.plan(testing.allocator, specs, cfg, .{ .max_num_seqs = 2, .max_model_len = 32, .max_num_batched_tokens = 8 }, 0);
    defer plan.deinit();
    return compute(dec, &plan);
}

test "the fingerprint follows the model and the cache layout, not the size of the cache" {
    const cfg: kv_spec.KVConfig = .{ .block_size = 4, .budget = .{ .n_blocks = 20 } };
    const model: fixture.Options = .{ .head_dim = 32 }; // a head of 32 lets every cache type through
    const base = try fingerprintOf(model, cfg);
    try testing.expectEqualSlices(u8, &base, &(try fingerprintOf(model, cfg)));
    // The same model with a bigger cache is the same fingerprint.
    try testing.expectEqualSlices(u8, &base, &(try fingerprintOf(model, .{ .block_size = 4, .budget = .{ .n_blocks = 30 } })));
    // Another weight type, other weights of the same shape, another block size or cache type: all different.
    const others = [_][length]u8{
        try fingerprintOf(.{ .dtype = .q8_0, .head_dim = 32 }, cfg),
        try fingerprintOf(.{ .seed = 12345, .head_dim = 32 }, cfg),
        try fingerprintOf(model, .{ .block_size = 8, .budget = .{ .n_blocks = 20 } }),
        try fingerprintOf(model, .{ .block_size = 4, .dtype_k = .q8_0, .budget = .{ .n_blocks = 20 } }),
        try fingerprintOf(model, .{ .block_size = 4, .window = 6, .budget = .{ .n_blocks = 20 } }),
    };
    for (others, 0..) |o, i| {
        try testing.expect(!std.mem.eql(u8, &base, &o));
        for (others[i + 1 ..]) |p| try testing.expect(!std.mem.eql(u8, &o, &p));
    }
}
