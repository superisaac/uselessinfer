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
