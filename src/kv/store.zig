//! Device-side K/V storage: one backend buffer per layer for keys and one for values, viewed as `KVLayer`s. A layer
//! has as many slots as its KV group's pool has blocks times the block size; slot `s` lives in block `s / block_size`
//! (a contiguous cache is the one-block-per-sequence case). Who owns which slot is the manager's business.
const std = @import("std");
const Allocator = std.mem.Allocator;
const backend = @import("../backend/backend.zig");
const spec = @import("spec.zig");
const DType = @import("../core/dtype.zig").DType;

const Backend = backend.Backend;
const Buffer = backend.Buffer;
const KVLayer = backend.KVLayer;
const Tensor = backend.Tensor;

pub const Store = struct {
    gpa: Allocator,
    be: Backend,
    /// K then V of each layer; the layer tensors point into this slice, which never moves.
    bufs: []Buffer,
    /// Indexed by model layer.
    layers: []KVLayer,

    /// Allocate the buffers of `plan` (which stays owned by the caller and is only read here).
    pub fn init(gpa: Allocator, be: Backend, plan: *const spec.Plan) backend.Error!Store {
        const n_layer = plan.layer_group.len;
        const layers = try gpa.alloc(KVLayer, n_layer);
        errdefer gpa.free(layers);
        const bufs = try gpa.alloc(Buffer, 2 * n_layer);
        errdefer gpa.free(bufs);
        var made: usize = 0;
        errdefer for (bufs[0..made]) |b| be.free(b);
        for (layers, plan.layer_group, 0..) |*layer, gi, i| {
            const g = plan.groups[gi];
            const sh = g.spec.shape();
            const n_slots = g.nSlots();
            const k_ne = [_]u32{ sh.dk, sh.n_kv_heads, n_slots };
            const v_ne = [_]u32{ sh.dv, sh.n_kv_heads, n_slots };
            bufs[2 * i] = try be.alloc(plan.dtype_k.rowBytes(sh.dk) * sh.n_kv_heads * n_slots, .kv);
            made += 1;
            bufs[2 * i + 1] = try be.alloc(plan.dtype_v.rowBytes(sh.dv) * sh.n_kv_heads * n_slots, .kv);
            made += 1;
            layer.* = .{
                .k = Tensor.init(&bufs[2 * i], 0, plan.dtype_k, &k_ne),
                .v = Tensor.init(&bufs[2 * i + 1], 0, plan.dtype_v, &v_ne),
                .block_size = g.block_size,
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

    /// Where block `block` lives in a K or V tensor of a layer: `block_size` consecutive slots.
    fn blockSpan(t: Tensor, block_size: u32, block: u32) struct { off: usize, len: usize } {
        const len = @as(usize, block_size) * t.nb[2];
        return .{ .off = t.off + @as(usize, block) * len, .len = len };
    }

    /// Bytes of one block across `layers` (model layer indices, as in `Plan.groups[g].layers`).
    pub fn blockBytes(s: *const Store, layers: []const u32) usize {
        var n: usize = 0;
        for (layers) |l| {
            const kv = s.layers[l];
            n += blockSpan(kv.k, kv.block_size, 0).len + blockSpan(kv.v, kv.block_size, 0).len;
        }
        return n;
    }

    /// Copy block `block` of the given layers (K, then V, layer after layer) into `out`, which must hold `blockBytes`.
    pub fn readBlock(s: *const Store, layers: []const u32, block: u32, out: []u8) backend.Error!void {
        var at: usize = 0;
        for (layers) |l| {
            const kv = s.layers[l];
            for ([_]Tensor{ kv.k, kv.v }) |t| {
                const sp = blockSpan(t, kv.block_size, block);
                try s.be.download(t.buf.*, sp.off, out[at..][0..sp.len]);
                at += sp.len;
            }
        }
        std.debug.assert(at == out.len);
    }

    /// The inverse of `readBlock`.
    pub fn writeBlock(s: *const Store, layers: []const u32, block: u32, data: []const u8) backend.Error!void {
        var at: usize = 0;
        for (layers) |l| {
            const kv = s.layers[l];
            for ([_]Tensor{ kv.k, kv.v }) |t| {
                const sp = blockSpan(t, kv.block_size, block);
                try s.be.upload(t.buf.*, sp.off, data[at..][0..sp.len]);
                at += sp.len;
            }
        }
        std.debug.assert(at == data.len);
    }

    pub fn deinit(s: *Store) void {
        for (s.bufs) |b| s.be.free(b);
        s.gpa.free(s.bufs);
        s.gpa.free(s.layers);
        s.* = undefined;
    }
};

const testing = std.testing;
const KVSpec = spec.KVSpec;

test "layers get separate buffers sized by their group" {
    const cpu = @import("../backend/cpu/cpu.zig");
    const be = try cpu.create(testing.allocator);
    defer be.deinit();
    const specs = [_]KVSpec{
        .{ .sliding = .{ .n_kv_heads = 2, .dk = 32, .dv = 64, .window = 8 } },
        .{ .full = .{ .n_kv_heads = 2, .dk = 32, .dv = 64 } },
        .{ .sliding = .{ .n_kv_heads = 2, .dk = 32, .dv = 64, .window = 8 } },
    };
    var plan = try spec.plan(testing.allocator, &specs, .{ .block_size = 16, .dtype_v = .q8_0, .budget = .{ .n_blocks = 4 } }, .{
        .max_num_seqs = 2,
        .max_model_len = 40,
        .max_num_batched_tokens = 8,
    }, 0);
    defer plan.deinit();
    var s = try Store.init(testing.allocator, be, &plan);
    defer s.deinit();
    try testing.expectEqual(@as(usize, 3), s.layers.len);
    try testing.expectEqual(DType.f16, s.layers[0].k.dtype);
    try testing.expectEqual(DType.q8_0, s.layers[2].v.dtype);
    // Every group has 4 blocks of 16 slots, whatever its kind.
    try testing.expectEqual(@as(u32, 64), s.layers[1].k.ne[2]);
    try testing.expectEqual(@as(u32, 16), s.layers[1].block_size);
    try testing.expectEqual(@as(usize, plan.nBytes()), s.nbytes());
    for (s.layers) |l| try testing.expect(l.k.fits() and l.v.fits());
    try testing.expect(s.layers[0].k.buf != s.layers[0].v.buf);
    try testing.expect(s.layers[0].k.buf != s.layers[2].k.buf);
}

test "a block moves out of one slot of the cache and into another, whatever the types" {
    const cpu = @import("../backend/cpu/cpu.zig");
    const be = try cpu.create(testing.allocator);
    defer be.deinit();
    const specs = [_]KVSpec{
        .{ .full = .{ .n_kv_heads = 2, .dk = 32, .dv = 64 } },
        .{ .sliding = .{ .n_kv_heads = 2, .dk = 32, .dv = 64, .window = 8 } },
        .{ .full = .{ .n_kv_heads = 2, .dk = 32, .dv = 64 } },
    };
    var plan = try spec.plan(testing.allocator, &specs, .{ .block_size = 4, .dtype_k = .q8_0, .dtype_v = .q4_0, .budget = .{ .n_blocks = 5 } }, .{
        .max_num_seqs = 2,
        .max_model_len = 16,
        .max_num_batched_tokens = 8,
    }, 0);
    defer plan.deinit();
    var s = try Store.init(testing.allocator, be, &plan);
    defer s.deinit();
    for (plan.groups) |g| try testing.expectEqual(@as(usize, @intCast(g.block_bytes)), s.blockBytes(g.layers));
    // Fill every byte of the cache with a pattern that says where it is, then copy block 1 of group 0 into block 3.
    for (s.bufs, 0..) |b, i| for (b.host.?[0..b.len], 0..) |*x, j| {
        x.* = @truncate(i * 31 + j * 7);
    };
    const layers = plan.groups[0].layers;
    const other = plan.groups[1].layers;
    const bytes = try testing.allocator.alloc(u8, s.blockBytes(layers));
    defer testing.allocator.free(bytes);
    const again = try testing.allocator.alloc(u8, bytes.len);
    defer testing.allocator.free(again);
    const other_before = try testing.allocator.alloc(u8, s.blockBytes(other));
    defer testing.allocator.free(other_before);
    const other_after = try testing.allocator.alloc(u8, other_before.len);
    defer testing.allocator.free(other_after);
    try s.readBlock(other, 3, other_before);
    try s.readBlock(layers, 1, bytes);
    try s.readBlock(layers, 3, again);
    try testing.expect(!std.mem.eql(u8, bytes, again)); // different slots, different pattern
    try s.writeBlock(layers, 3, bytes);
    try s.readBlock(layers, 3, again);
    try testing.expectEqualSlices(u8, bytes, again);
    // Block 2 of the group and block 3 of the other group were left alone.
    try s.readBlock(layers, 2, again);
    try testing.expect(!std.mem.eql(u8, bytes, again));
    try s.readBlock(other, 3, other_after);
    try testing.expectEqualSlices(u8, other_before, other_after);
}
