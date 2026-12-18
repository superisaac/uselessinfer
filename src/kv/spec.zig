//! What a model needs from the KV cache (`KVSpec`), the options that shape the cache (`KVConfig`), and the plan that
//! turns both into groups of layers with sized block pools. Layers with the same spec form a group and share one
//! block table; a plain decoder has one group, a hybrid (sliding + full attention) has two.
const std = @import("std");
const Allocator = std.mem.Allocator;
const DType = @import("../core/dtype.zig").DType;

/// Most groups a model may have (the decoder's batch carries the inputs of every group).
pub const max_groups = 4;

pub const Shape = struct { n_kv_heads: u32, dk: u32, dv: u32 };

pub const KVSpec = union(enum) {
    full: struct { n_kv_heads: u32, dk: u32, dv: u32 },
    sliding: struct { n_kv_heads: u32, dk: u32, dv: u32, window: u32 },
    // Reserved: mla { latent_dim, rope_dim }, state { bytes } (Mamba, linear attention).

    pub fn shape(s: KVSpec) Shape {
        return switch (s) {
            inline else => |f| .{ .n_kv_heads = f.n_kv_heads, .dk = f.dk, .dv = f.dv },
        };
    }

    /// Positions a token attends to at most; 0 for full attention.
    pub fn window(s: KVSpec) u32 {
        return switch (s) {
            .full => 0,
            .sliding => |f| f.window,
        };
    }

    /// The spec with a user-chosen window applied on top (0 changes nothing): a full layer starts to slide, a sliding
    /// layer keeps the smaller of the two windows.
    pub fn withWindow(s: KVSpec, w: u32) KVSpec {
        if (w == 0) return s;
        const sh = s.shape();
        const eff = if (s.window() == 0) w else @min(s.window(), w);
        return .{ .sliding = .{ .n_kv_heads = sh.n_kv_heads, .dk = sh.dk, .dv = sh.dv, .window = eff } };
    }
};

pub const Layout = enum {
    /// One block of `max_model_len` slots per sequence: no block management, memory reserved up front.
    contiguous,
    paged,
};

pub const Budget = union(enum) {
    /// Fraction of the memory the caller names (`memory_bytes` of `plan`) for the whole cache.
    fraction: f32,
    bytes: usize,
    /// Blocks per group, taken literally.
    n_blocks: u32,
};

pub const KVConfig = struct {
    layout: Layout = .paged,
    /// Slots per block when paged; a contiguous layout uses `max_model_len`.
    block_size: u32 = 16,
    /// Element types of the cache: f32, f16, bf16, q8_0 or q4_0.
    dtype_k: DType = .f16,
    dtype_v: DType = .f16,
    /// Attend to at most this many recent tokens in every layer (0: what the model says). Lossy: it changes the
    /// model's output, in exchange for a bounded cache.
    window: u32 = 0,
    /// Share full blocks between requests whose prefix hashes match (paged layout only).
    prefix_cache: bool = false,
    /// Where cached blocks go when the pool recycles them, and where they persist across restarts. Needs `prefix_cache`.
    tier: ?Tier = null,
    budget: Budget = .{ .fraction = 0.5 },

    /// Host-memory and SSD tiers for prefix-cache blocks. A zero `ram_bytes` or a null `ssd_dir` disables that tier;
    /// a zero `ssd_max_bytes` means no cap on the SSD tier.
    pub const Tier = struct {
        ram_bytes: usize = 0,
        ssd_dir: ?[]const u8 = null,
        ssd_max_bytes: usize = 0,
    };

    pub fn validDType(t: DType) bool {
        return switch (t) {
            .f32, .f16, .bf16, .q8_0, .q4_0 => true,
            else => false,
        };
    }
};

pub const Limits = struct {
    max_num_seqs: u32,
    /// Longest sequence (prompt and output) the engine accepts.
    max_model_len: u32,
    /// Most new tokens one step computes (a chunk of a prompt is at most this long).
    max_num_batched_tokens: u32,
};

pub const Group = struct {
    spec: KVSpec,
    /// The model layers of the group, ascending.
    layers: []const u32,
    block_size: u32,
    n_blocks: u32,
    /// Most blocks one sequence holds at once (all of its blocks for full attention; the live span for a window).
    max_live_blocks: u32,
    /// Entries a block table needs to cover `max_model_len` positions.
    table_len: u32,
    /// Bytes of one block across all layers of the group.
    block_bytes: u64,

    pub fn nSlots(g: Group) u32 {
        return g.n_blocks * g.block_size;
    }
};

pub const Error = error{
    OutOfMemory,
    InvalidArgument,
    /// The cache element type is not one the cache supports.
    BadKVType,
    /// A head size is not a multiple of the block of the chosen (quantized) cache type.
    BadHeadSize,
    TooManyGroups,
    /// The budget cannot hold even one full-length sequence.
    BudgetTooSmall,
};

pub const Plan = struct {
    gpa: Allocator,
    groups: []Group,
    /// Group index of every layer.
    layer_group: []u32,
    /// Backing store of `Group.layers`.
    layer_order: []u32,
    dtype_k: DType,
    dtype_v: DType,

    pub fn deinit(p: *Plan) void {
        p.gpa.free(p.groups);
        p.gpa.free(p.layer_group);
        p.gpa.free(p.layer_order);
        p.* = undefined;
    }

    /// Bytes the whole cache occupies.
    pub fn nBytes(p: *const Plan) u64 {
        var n: u64 = 0;
        for (p.groups) |g| n += g.block_bytes * g.n_blocks;
        return n;
    }

    /// Bytes one token occupies across all layers (the §6.9 table).
    pub fn bytesPerToken(p: *const Plan) u64 {
        var n: u64 = 0;
        for (p.groups) |g| n += g.block_bytes / g.block_size;
        return n;
    }
};

fn ceilDiv(a: u64, b: u64) u64 {
    return (a + b - 1) / b;
}

/// Group the layers by spec and size the pools. `specs` has one entry per model layer.
pub fn plan(gpa: Allocator, specs: []const KVSpec, cfg: KVConfig, lim: Limits, memory_bytes: u64) Error!Plan {
    if (specs.len == 0 or lim.max_num_seqs == 0 or lim.max_model_len == 0 or lim.max_num_batched_tokens == 0)
        return error.InvalidArgument;
    if (cfg.layout == .paged and cfg.block_size == 0) return error.InvalidArgument;
    if (!KVConfig.validDType(cfg.dtype_k) or !KVConfig.validDType(cfg.dtype_v)) return error.BadKVType;
    if (cfg.prefix_cache and cfg.layout != .paged) return error.InvalidArgument;
    if (cfg.tier) |t| {
        if (!cfg.prefix_cache or cfg.layout != .paged) return error.InvalidArgument;
        if (t.ram_bytes == 0 and t.ssd_dir == null) return error.InvalidArgument;
        if (t.ssd_dir) |d| if (d.len == 0) return error.InvalidArgument;
    }

    var kinds: [max_groups]KVSpec = undefined;
    var n_groups: usize = 0;
    const layer_group = try gpa.alloc(u32, specs.len);
    errdefer gpa.free(layer_group);
    for (specs, layer_group) |s0, *lg| {
        const s = s0.withWindow(cfg.window);
        const sh = s.shape();
        if (sh.n_kv_heads == 0 or sh.dk == 0 or sh.dv == 0 or (s == .sliding and s.sliding.window == 0))
            return error.InvalidArgument;
        if (sh.dk % cfg.dtype_k.blockElems() != 0 or sh.dv % cfg.dtype_v.blockElems() != 0) return error.BadHeadSize;
        var g: usize = 0;
        while (g < n_groups and !std.meta.eql(kinds[g], s)) g += 1;
        if (g == n_groups) {
            if (n_groups == max_groups) return error.TooManyGroups;
            kinds[g] = s;
            n_groups += 1;
        }
        lg.* = @intCast(g);
    }

    const layer_order = try gpa.alloc(u32, specs.len);
    errdefer gpa.free(layer_order);
    const groups = try gpa.alloc(Group, n_groups);
    errdefer gpa.free(groups);
    var next: usize = 0;
    for (groups, 0..) |*g, gi| {
        const start = next;
        for (layer_group, 0..) |lg, l| {
            if (lg == gi) {
                layer_order[next] = @intCast(l);
                next += 1;
            }
        }
        const spec = kinds[gi];
        const sh = spec.shape();
        const paged = cfg.layout == .paged;
        const bs: u64 = if (paged) cfg.block_size else lim.max_model_len;
        const table_len = ceilDiv(lim.max_model_len, bs);
        const live: u64 = if (!paged) 1 else switch (spec) {
            .full => table_len,
            .sliding => |s| @min(table_len, ceilDiv(@as(u64, s.window) + lim.max_num_batched_tokens, bs) + 1),
        };
        const per_slot = @as(u64, sh.n_kv_heads) * (cfg.dtype_k.rowBytes(sh.dk) + cfg.dtype_v.rowBytes(sh.dv));
        g.* = .{
            .spec = spec,
            .layers = layer_order[start..next],
            .block_size = @intCast(bs),
            .n_blocks = 0,
            .max_live_blocks = @intCast(live),
            .table_len = @intCast(table_len),
            .block_bytes = per_slot * bs * (next - start),
        };
    }

    try sizePools(groups, cfg.budget, lim, memory_bytes);
    for (groups) |g| {
        if (@as(u64, g.n_blocks) * g.block_size > std.math.maxInt(i32)) return error.InvalidArgument; // slots are i32
    }
    return .{ .gpa = gpa, .groups = groups, .layer_group = layer_group, .layer_order = layer_order, .dtype_k = cfg.dtype_k, .dtype_v = cfg.dtype_v };
}

/// Fill in `n_blocks` of every group. A byte budget never allocates more than the groups can use (`max_num_seqs`
/// sequences at their worst case); a smaller one is shared in proportion to that need, but never goes below what
/// one sequence needs.
fn sizePools(groups: []Group, budget: Budget, lim: Limits, memory_bytes: u64) Error!void {
    if (budget == .n_blocks) {
        for (groups) |*g| {
            if (budget.n_blocks < g.max_live_blocks) return error.BudgetTooSmall;
            g.n_blocks = budget.n_blocks;
        }
        return;
    }
    const total: u64 = switch (budget) {
        .bytes => |b| b,
        .fraction => |f| blk: {
            if (!(f > 0 and f <= 1)) return error.InvalidArgument;
            break :blk @intFromFloat(@as(f64, @floatFromInt(memory_bytes)) * f);
        },
        .n_blocks => unreachable,
    };
    var need_bytes: u128 = 0;
    for (groups) |g| need_bytes += @as(u128, lim.max_num_seqs) * g.max_live_blocks * g.block_bytes;
    var used: u128 = 0;
    for (groups) |*g| {
        const need: u128 = @as(u128, lim.max_num_seqs) * g.max_live_blocks;
        const n = if (need_bytes <= total) need else @max(g.max_live_blocks, need * total / need_bytes);
        g.n_blocks = std.math.cast(u32, n) orelse return error.InvalidArgument;
        used += n * g.block_bytes;
    }
    if (used > total) return error.BudgetTooSmall;
}

const testing = std.testing;

fn full(n_kv: u32, d: u32) KVSpec {
    return .{ .full = .{ .n_kv_heads = n_kv, .dk = d, .dv = d } };
}

fn sliding(n_kv: u32, d: u32, w: u32) KVSpec {
    return .{ .sliding = .{ .n_kv_heads = n_kv, .dk = d, .dv = d, .window = w } };
}

const small: Limits = .{ .max_num_seqs = 4, .max_model_len = 100, .max_num_batched_tokens = 16 };

test "bytes per token match the table of the initiative" {
    const olmoe: [16]KVSpec = @splat(full(16, 128));
    const qwen3: [48]KVSpec = @splat(full(4, 128));
    const cases = [_]struct { specs: []const KVSpec, k: DType, v: DType, want: u64 }{
        .{ .specs = &olmoe, .k = .f16, .v = .f16, .want = 128 * 1024 },
        .{ .specs = &olmoe, .k = .q8_0, .v = .q8_0, .want = 68 * 1024 },
        .{ .specs = &olmoe, .k = .q4_0, .v = .q4_0, .want = 36 * 1024 },
        .{ .specs = &qwen3, .k = .f16, .v = .f16, .want = 96 * 1024 },
        .{ .specs = &qwen3, .k = .q8_0, .v = .q8_0, .want = 51 * 1024 },
        .{ .specs = &qwen3, .k = .q4_0, .v = .q4_0, .want = 27 * 1024 },
        .{ .specs = &qwen3, .k = .q8_0, .v = .f16, .want = (48 * 4 * (136 + 256)) },
    };
    for (cases) |c| {
        var p = try plan(testing.allocator, c.specs, .{ .dtype_k = c.k, .dtype_v = c.v, .budget = .{ .n_blocks = 100 } }, small, 0);
        defer p.deinit();
        try testing.expectEqual(c.want, p.bytesPerToken());
        try testing.expectEqual(@as(usize, 1), p.groups.len);
    }
}

test "layers are grouped by spec, in order of first appearance" {
    // gemma3-like: every third layer is full attention.
    var specs: [7]KVSpec = undefined;
    for (&specs, 0..) |*s, i| s.* = if ((i + 1) % 3 == 0) full(2, 32) else sliding(2, 32, 8);
    var p = try plan(testing.allocator, &specs, .{ .budget = .{ .n_blocks = 50 } }, small, 0);
    defer p.deinit();
    try testing.expectEqual(@as(usize, 2), p.groups.len);
    try testing.expectEqualSlices(u32, &.{ 0, 0, 1, 0, 0, 1, 0 }, p.layer_group);
    try testing.expectEqualSlices(u32, &.{ 0, 1, 3, 4, 6 }, p.groups[0].layers);
    try testing.expectEqualSlices(u32, &.{ 2, 5 }, p.groups[1].layers);
    try testing.expectEqual(@as(u32, 8), p.groups[0].spec.window());
    try testing.expectEqual(@as(u32, 0), p.groups[1].spec.window());
    // The sliding group needs ceil((8 + 16) / 16) + 1 = 3 live blocks, the full one the whole 100 positions.
    try testing.expectEqual(@as(u32, 3), p.groups[0].max_live_blocks);
    try testing.expectEqual(@as(u32, 7), p.groups[1].max_live_blocks);
    try testing.expectEqual(@as(u32, 7), p.groups[0].table_len);
}

test "the pools are sized by need, then by proportional scaling" {
    const specs = [_]KVSpec{ sliding(2, 32, 8), full(2, 32) };
    // max_num_seqs = 4: the sliding group needs 4 * 3 blocks, the full one 4 * 7, and a block of the first costs
    // 16 * 1 layer * 2 heads * 128 B = 4096 B, the same for the second.
    var plenty = try plan(testing.allocator, &specs, .{ .budget = .{ .bytes = 1 << 30 } }, small, 0);
    defer plenty.deinit();
    try testing.expectEqual(@as(u32, 12), plenty.groups[0].n_blocks);
    try testing.expectEqual(@as(u32, 28), plenty.groups[1].n_blocks);

    // Half of the need: the groups shrink in proportion.
    const need_bytes: usize = (12 + 28) * 4096;
    var half = try plan(testing.allocator, &specs, .{ .budget = .{ .bytes = need_bytes / 2 } }, small, 0);
    defer half.deinit();
    try testing.expectEqual(@as(u32, 6), half.groups[0].n_blocks);
    try testing.expectEqual(@as(u32, 14), half.groups[1].n_blocks);
    try testing.expect(half.nBytes() <= need_bytes / 2);

    // A fraction of the stated memory works the same way.
    var frac = try plan(testing.allocator, &specs, .{ .budget = .{ .fraction = 0.25 } }, small, 2 * need_bytes);
    defer frac.deinit();
    try testing.expectEqual(@as(u32, 6), frac.groups[0].n_blocks);

    // One sequence at its worst case (3 + 7 blocks) is the least that works.
    try testing.expectError(error.BudgetTooSmall, plan(testing.allocator, &specs, .{ .budget = .{ .bytes = 9 * 4096 } }, small, 0));
    var one = try plan(testing.allocator, &specs, .{ .budget = .{ .bytes = 10 * 4096 } }, small, 0);
    defer one.deinit();
    try testing.expectEqual(@as(u32, 3), one.groups[0].n_blocks);
    try testing.expectEqual(@as(u32, 7), one.groups[1].n_blocks);

    // `n_blocks` is literal, for every group.
    var lit = try plan(testing.allocator, &specs, .{ .budget = .{ .n_blocks = 9 } }, small, 0);
    defer lit.deinit();
    try testing.expectEqual(@as(u32, 9), lit.groups[1].n_blocks);
    try testing.expectError(error.BudgetTooSmall, plan(testing.allocator, &specs, .{ .budget = .{ .n_blocks = 6 } }, small, 0));
}

test "a contiguous layout is one block of max_model_len per sequence" {
    const specs = [_]KVSpec{ full(2, 32), full(2, 32) };
    var p = try plan(testing.allocator, &specs, .{ .layout = .contiguous, .block_size = 7, .budget = .{ .bytes = 1 << 30 } }, small, 0);
    defer p.deinit();
    try testing.expectEqual(@as(u32, 100), p.groups[0].block_size);
    try testing.expectEqual(@as(u32, 4), p.groups[0].n_blocks);
    try testing.expectEqual(@as(u32, 1), p.groups[0].table_len);
    try testing.expectEqual(@as(u32, 400), p.groups[0].nSlots());
}

test "a window override turns full layers into sliding ones and tightens existing windows" {
    const specs = [_]KVSpec{ full(2, 32), sliding(2, 32, 50), sliding(2, 32, 5) };
    var p = try plan(testing.allocator, &specs, .{ .window = 20, .budget = .{ .n_blocks = 20 } }, small, 0);
    defer p.deinit();
    try testing.expectEqual(@as(usize, 2), p.groups.len);
    try testing.expectEqual(@as(u32, 20), p.groups[0].spec.window());
    try testing.expectEqual(@as(u32, 5), p.groups[1].spec.window());
    try testing.expectEqualSlices(u32, &.{ 0, 1 }, p.groups[0].layers);
}

test "bad configurations are rejected" {
    const ok = [_]KVSpec{full(2, 32)};
    const budget: Budget = .{ .n_blocks = 20 };
    try testing.expectError(error.InvalidArgument, plan(testing.allocator, &.{}, .{ .budget = budget }, small, 0));
    try testing.expectError(error.InvalidArgument, plan(testing.allocator, &ok, .{ .block_size = 0, .budget = budget }, small, 0));
    try testing.expectError(error.InvalidArgument, plan(testing.allocator, &ok, .{ .budget = .{ .fraction = 1.5 } }, small, 100));
    try testing.expectError(error.InvalidArgument, plan(testing.allocator, &ok, .{ .budget = budget }, .{ .max_num_seqs = 0, .max_model_len = 8, .max_num_batched_tokens = 4 }, 0));
    try testing.expectError(error.BadKVType, plan(testing.allocator, &ok, .{ .dtype_k = .q4_k, .budget = budget }, small, 0));
    try testing.expectError(error.BadKVType, plan(testing.allocator, &ok, .{ .dtype_v = .i32, .budget = budget }, small, 0));
    const odd = [_]KVSpec{full(2, 24)};
    try testing.expectError(error.BadHeadSize, plan(testing.allocator, &odd, .{ .dtype_k = .q8_0, .budget = budget }, small, 0));
    var f16_ok = try plan(testing.allocator, &odd, .{ .budget = budget }, small, 0); // f16 takes any head size
    f16_ok.deinit();
    var five: [5]KVSpec = undefined;
    for (&five, 0..) |*s, i| s.* = full(2, 32 + @as(u32, @intCast(i)));
    try testing.expectError(error.TooManyGroups, plan(testing.allocator, &five, .{ .budget = budget }, small, 0));
    try testing.expectError(error.InvalidArgument, plan(testing.allocator, &.{sliding(2, 32, 0)}, .{ .budget = budget }, small, 0));
    // Prefix caching needs a paged cache; a tier needs the prefix cache and something configured.
    try testing.expectError(error.InvalidArgument, plan(testing.allocator, &ok, .{ .layout = .contiguous, .prefix_cache = true, .budget = budget }, small, 0));
    try testing.expectError(error.InvalidArgument, plan(testing.allocator, &ok, .{ .tier = .{ .ram_bytes = 1 << 20 }, .budget = budget }, small, 0));
    try testing.expectError(error.InvalidArgument, plan(testing.allocator, &ok, .{ .prefix_cache = true, .tier = .{}, .budget = budget }, small, 0));
    try testing.expectError(error.InvalidArgument, plan(testing.allocator, &ok, .{ .prefix_cache = true, .tier = .{ .ssd_dir = "" }, .budget = budget }, small, 0));
    var with_prefix = try plan(testing.allocator, &ok, .{ .prefix_cache = true, .tier = .{ .ssd_dir = "/tmp/x", .ssd_max_bytes = 1 << 20 }, .budget = budget }, small, 0);
    with_prefix.deinit();
}
