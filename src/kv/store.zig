//! Device-side K/V storage: one backend buffer per layer for keys and one for values, viewed as
//! `KVLayer`s. Slot `s` lives in block `s / block_size`; a contiguous cache is the one-block case
//! (`block_size == n_slots`). Who owns which slot is the KV manager's business, not the store's.
const std = @import("std");
const Allocator = std.mem.Allocator;
const backend = @import("../backend/backend.zig");
const DType = @import("../core/dtype.zig").DType;

const Backend = backend.Backend;
const Buffer = backend.Buffer;
const KVLayer = backend.KVLayer;
const Tensor = backend.Tensor;

pub const Config = struct {
    n_layer: u32,
    n_kv_heads: u32,
    /// Key and value widths per head.
    dk: u32,
    dv: u32,
    /// Total token slots per layer.
    n_slots: u32,
    block_size: u32,
    dtype_k: DType = .f16,
    dtype_v: DType = .f16,

    /// Bytes the whole store occupies.
    pub fn nbytes(c: Config) usize {
        const per_slot = c.n_kv_heads * (c.dtype_k.rowBytes(c.dk) + c.dtype_v.rowBytes(c.dv));
        return @as(usize, c.n_layer) * c.n_slots * per_slot;
    }
};

pub const Store = struct {
    gpa: Allocator,
    be: Backend,
    /// K then V of each layer; the layer tensors point into this slice, which never moves.
    bufs: []Buffer,
    layers: []KVLayer,

    pub fn init(gpa: Allocator, be: Backend, c: Config) !Store {
        if (c.n_layer == 0 or c.n_kv_heads == 0 or c.dk == 0 or c.dv == 0 or c.n_slots == 0 or c.block_size == 0)
            return error.InvalidArgument;
        if (c.n_slots % c.block_size != 0) return error.InvalidArgument;
        inline for (.{ .{ c.dtype_k, c.dk }, .{ c.dtype_v, c.dv } }) |e| {
            if (e[0] == .i32 or e[1] % e[0].blockElems() != 0) return error.InvalidArgument;
        }
        const layers = try gpa.alloc(KVLayer, c.n_layer);
        errdefer gpa.free(layers);
        const bufs = try gpa.alloc(Buffer, 2 * @as(usize, c.n_layer));
        errdefer gpa.free(bufs);
        var made: usize = 0;
        errdefer for (bufs[0..made]) |b| be.free(b);
        for (layers, 0..) |*layer, i| {
            const k_ne = [_]u32{ c.dk, c.n_kv_heads, c.n_slots };
            const v_ne = [_]u32{ c.dv, c.n_kv_heads, c.n_slots };
            bufs[2 * i] = try be.alloc(c.dtype_k.rowBytes(c.dk) * c.n_kv_heads * c.n_slots, .kv);
            made += 1;
            bufs[2 * i + 1] = try be.alloc(c.dtype_v.rowBytes(c.dv) * c.n_kv_heads * c.n_slots, .kv);
            made += 1;
            layer.* = .{
                .k = Tensor.init(&bufs[2 * i], 0, c.dtype_k, &k_ne),
                .v = Tensor.init(&bufs[2 * i + 1], 0, c.dtype_v, &v_ne),
                .block_size = c.block_size,
            };
        }
        return .{ .gpa = gpa, .be = be, .bufs = bufs, .layers = layers };
    }

    /// Bytes of device memory held by the cache.
    pub fn nbytes(s: *const Store) usize {
        var n: usize = 0;
        for (s.bufs) |b| n += b.len;
        return n;
    }

    pub fn deinit(s: *Store) void {
        for (s.bufs) |b| s.be.free(b);
        s.gpa.free(s.bufs);
        s.gpa.free(s.layers);
        s.* = undefined;
    }
};

test "layers get separate buffers of the right size" {
    const cpu = @import("../backend/cpu/cpu.zig");
    const be = try cpu.create(std.testing.allocator);
    defer be.deinit();
    const c: Config = .{ .n_layer = 3, .n_kv_heads = 2, .dk = 32, .dv = 64, .n_slots = 16, .block_size = 16, .dtype_v = .q8_0 };
    var s = try Store.init(std.testing.allocator, be, c);
    defer s.deinit();
    try std.testing.expectEqual(@as(usize, 3), s.layers.len);
    try std.testing.expectEqual(DType.f16, s.layers[0].k.dtype);
    try std.testing.expectEqual(DType.q8_0, s.layers[2].v.dtype);
    try std.testing.expectEqual(@as(u32, 16), s.layers[1].k.ne[2]);
    try std.testing.expectEqual(c.nbytes(), s.nbytes());
    try std.testing.expect(s.layers[0].k.fits() and s.layers[2].v.fits());
    try std.testing.expect(s.layers[0].k.buf != s.layers[0].v.buf);
}

test "bad configurations are rejected" {
    const cpu = @import("../backend/cpu/cpu.zig");
    const be = try cpu.create(std.testing.allocator);
    defer be.deinit();
    const ok: Config = .{ .n_layer = 1, .n_kv_heads = 1, .dk = 32, .dv = 32, .n_slots = 8, .block_size = 4 };
    var s = try Store.init(std.testing.allocator, be, ok);
    s.deinit();
    var bad = ok;
    bad.block_size = 3; // does not divide the slots
    try std.testing.expectError(error.InvalidArgument, Store.init(std.testing.allocator, be, bad));
    bad = ok;
    bad.dtype_k = .q8_0;
    bad.dk = 48; // not a multiple of the q8_0 block
    try std.testing.expectError(error.InvalidArgument, Store.init(std.testing.allocator, be, bad));
    bad = ok;
    bad.n_layer = 0;
    try std.testing.expectError(error.InvalidArgument, Store.init(std.testing.allocator, be, bad));
}
