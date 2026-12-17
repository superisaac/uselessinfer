//! The Backend seam. Model code records `Op`s into a `Cmd`; a backend allocates memory and executes
//! the recorded list in order. New backends implement `VTable` and pass the conformance suite
//! (tests/conformance.zig); an op a backend cannot run reports false from `supports`.
const std = @import("std");
const Allocator = std.mem.Allocator;
const DType = @import("../core/dtype.zig").DType;
const tensor = @import("../core/tensor.zig");

pub const Buffer = tensor.Buffer;
pub const Tensor = tensor.Tensor;

pub const Error = error{
    OutOfMemory,
    /// The backend cannot run this op or dtype combination.
    Unsupported,
    /// Shapes, dtypes or indices of an op do not fit together.
    InvalidArgument,
    DeviceFailure,
};

pub const Kind = enum { cpu, metal, cuda, vulkan }; // cuda and vulkan are reserved only

pub const Usage = enum { weights, activations, kv };

pub const Caps = struct {
    /// The device reads and writes host memory directly (true on Apple Silicon and for the CPU).
    unified_memory: bool,
    /// `wrapHost` can expose mapped weights without copying them.
    wrap_host_ptr: bool,
    async_submit: bool,
    max_buffer_bytes: usize,
    weight_dtypes: std.EnumSet(DType),
};

pub const Act = enum { silu, gelu };

pub const RopeStyle = enum {
    /// Rotate adjacent pairs (x[2i], x[2i+1]); GGUF llama-family models.
    norm,
    /// Rotate the two halves (x[i], x[i + n_dims/2]); qwen, olmoe, ...
    neox,
};

pub const RopeParams = struct {
    /// Number of leading dimensions of each head that are rotated.
    n_dims: u32,
    style: RopeStyle,
    freq_base: f32,
    /// Positions are multiplied by this (linear scaling).
    freq_scale: f32 = 1,
    /// Optional f32 divisors, one per rotated pair (Llama 3's `rope_freqs.weight`).
    freq_factors: ?Tensor = null,
};

/// One layer's K and V storage, both `[head_dim, n_kv_heads, n_slots]`. Token slot `s` lives in
/// block `s / block_size`; a contiguous cache is the one-block special case.
pub const KVLayer = struct {
    k: Tensor,
    v: Tensor,
    block_size: u32,
};

/// Per-step attention bookkeeping, all i32 tensors on the device.
pub const AttnMeta = struct {
    n_seqs: u32,
    /// `[n_seqs + 1]`: where each sequence's new tokens start in the flat token dimension.
    q_start: Tensor,
    /// `[n_seqs]`: total context length of each sequence including this step's new tokens.
    ctx_len: Tensor,
    /// `[max_blocks, n_seqs]`: block ids of each sequence in order.
    block_table: Tensor,
    /// Attend to at most this many most recent positions; 0 means all.
    window: u32 = 0,
};

/// How `moe_route` turns router logits into expert weights.
pub const RouteParams = struct {
    /// Divide the weights of the selected experts by their sum (Mixtral, Qwen3-MoE; OLMoE keeps the softmax values).
    norm_topk: bool,
    /// Multiplied into the weights last.
    scale: f32 = 1,
};

/// Experts a token may use at most (the size of the selection a kernel keeps in registers or on the stack).
pub const max_experts_used = 32;
/// Experts a router may choose among at most.
pub const max_experts = 512;

pub const Op = union(enum) {
    /// out[:, i] = table[:, ids[i]] (dequantized to f32): embedding lookup, last-token selection.
    get_rows: struct { out: Tensor, table: Tensor, ids: Tensor },
    /// out = x / rms(x) * w, per row; `w` (f32, optional) has ne[0] elements.
    rmsnorm: struct { out: Tensor, x: Tensor, w: ?Tensor, eps: f32 },
    /// out[t, o] = sum_i x[t, i] * w[o, i]; `w` may have any dtype.
    matmul: struct { out: Tensor, x: Tensor, w: Tensor },
    /// Rotary embedding applied in place to q `[hd, n_head, n_tok]` and k `[hd, n_kv, n_tok]`.
    rope: struct { q: Tensor, k: Tensor, pos: Tensor, p: RopeParams },
    /// Store this step's k and v `[hd, n_kv, n_tok]` at the given slots (converting to the cache dtype).
    kv_write: struct { kv: KVLayer, k: Tensor, v: Tensor, slots: Tensor },
    /// Causal attention over the cache; `out` is `[dv * n_head, n_tok]`, `softcap == 0` disables capping.
    attention: struct { out: Tensor, q: Tensor, kv: KVLayer, meta: AttnMeta, scale: f32, softcap: f32 = 0 },
    /// out = act(gate) * up.
    act_mul: struct { out: Tensor, gate: Tensor, up: Tensor, act: Act },
    /// out = a + b; `out` may alias an input.
    add: struct { out: Tensor, a: Tensor, b: Tensor },
    /// Pick the experts of every token: with `p = softmax(logits)` over `[n_experts, n_tok]`, `ids` `[k, n_tok]` (i32)
    /// are the `k` largest (best first, a tie goes to the lower index) and `weights` `[k, n_tok]` their `p`, divided by
    /// their sum when `p.norm_topk` (the sum is clamped below at 6.1e-5) and then multiplied by `p.scale`.
    moe_route: struct { ids: Tensor, weights: Tensor, logits: Tensor, p: RouteParams },
    /// `out[:, s, t] = w[expert ids[s, t]] * x[:, s or 0, t]` for every slot `s` and token `t`: `w` is `[n_in, n_out,
    /// n_experts]` (any weight type), `x` `[n_in, n_x, n_tok]` with `n_x` 1 (every slot reads the token's row) or `k`
    /// (a row per slot), `out` `[n_out, k, n_tok]`. `map` is optional scratch for a backend that groups the `(token, slot)`
    /// pairs by expert: `matmulIdMapLen` i32, undefined afterwards. An id outside the experts is `InvalidArgument`
    /// where it can be checked (the CPU) and clamped in a GPU kernel.
    matmul_id: struct { out: Tensor, x: Tensor, w: Tensor, ids: Tensor, map: ?Tensor = null },
    /// `out[:, t] = sum over s of weights[s, t] * y[:, s, t]`, then `+ shared[:, t]` when `shared` is given: `y` is `[n,
    /// k, n_tok]`, `out` and `shared` `[n, n_tok]`. The terms are added one after the other in slot order, each product
    /// rounded to f32 first. `out` may alias `shared`, not `y`.
    moe_combine: struct { out: Tensor, y: Tensor, weights: Tensor, shared: ?Tensor = null },
};

/// The i32 of the `map` scratch of `matmul_id` for `n_experts` experts and `k` slots of `n_tok` tokens: a start offset for
/// every expert and one past the last, then every pair once, grouped by expert, whatever the ids are.
pub fn matmulIdMapLen(n_experts: u32, k: u32, n_tok: u32) u32 {
    return n_experts + 1 + k * n_tok;
}

pub const Backend = struct {
    ctx: *anyopaque,
    vt: *const VTable,

    pub const VTable = struct {
        kind: Kind,
        caps: Caps,
        // memory
        alloc: *const fn (ctx: *anyopaque, bytes: usize, usage: Usage) Error!Buffer,
        free: *const fn (ctx: *anyopaque, buf: Buffer) void,
        /// Expose mapped host memory (for example an mmap'd GGUF file) as read-only buffers.
        /// `Buffer.host_off` says where each buffer starts inside `host`. A backend with a size
        /// limit may return several segments, overlapping so that a tensor never straddles two of
        /// them. The caller frees the slice with `gpa` and must not call `free` on its buffers.
        wrapHost: *const fn (ctx: *anyopaque, gpa: Allocator, host: []align(std.heap.page_size_min) const u8) Error![]Buffer,
        upload: *const fn (ctx: *anyopaque, dst: Buffer, off: usize, src: []const u8) Error!void,
        download: *const fn (ctx: *anyopaque, src: Buffer, off: usize, dst: []u8) Error!void,
        // execution
        supports: *const fn (ctx: *anyopaque, op: *const Op) bool,
        /// Run `ops` in order. May return before they finish; `sync` waits.
        submit: *const fn (ctx: *anyopaque, ops: []const Op) Error!void,
        sync: *const fn (ctx: *anyopaque) Error!void,
        /// Release the backend and everything it owns.
        deinit: *const fn (ctx: *anyopaque) void,
    };

    pub fn kind(b: Backend) Kind {
        return b.vt.kind;
    }

    pub fn caps(b: Backend) Caps {
        return b.vt.caps;
    }

    pub fn alloc(b: Backend, bytes: usize, usage: Usage) Error!Buffer {
        return b.vt.alloc(b.ctx, bytes, usage);
    }

    pub fn free(b: Backend, buf: Buffer) void {
        b.vt.free(b.ctx, buf);
    }

    pub fn wrapHost(b: Backend, gpa: Allocator, host: []align(std.heap.page_size_min) const u8) Error![]Buffer {
        return b.vt.wrapHost(b.ctx, gpa, host);
    }

    pub fn upload(b: Backend, dst: Buffer, off: usize, src: []const u8) Error!void {
        return b.vt.upload(b.ctx, dst, off, src);
    }

    pub fn download(b: Backend, src: Buffer, off: usize, dst: []u8) Error!void {
        return b.vt.download(b.ctx, src, off, dst);
    }

    pub fn supports(b: Backend, op: *const Op) bool {
        return b.vt.supports(b.ctx, op);
    }

    pub fn submit(b: Backend, ops: []const Op) Error!void {
        return b.vt.submit(b.ctx, ops);
    }

    pub fn sync(b: Backend) Error!void {
        return b.vt.sync(b.ctx);
    }

    pub fn deinit(b: Backend) void {
        b.vt.deinit(b.ctx);
    }

    /// Copy `data` into a tensor (tensor must be contiguous).
    pub fn uploadTensor(b: Backend, t: Tensor, data: []const u8) Error!void {
        std.debug.assert(t.isContiguous() and data.len <= t.nbytes());
        return b.upload(t.buf.*, t.off, data);
    }

    /// Copy a tensor's contents out (tensor must be contiguous).
    pub fn downloadTensor(b: Backend, t: Tensor, dst: []u8) Error!void {
        std.debug.assert(t.isContiguous() and dst.len <= t.nbytes());
        return b.download(t.buf.*, t.off, dst);
    }
};

/// Records ops for one step. The list is reused between steps, so recording does not allocate
/// once it has grown to its steady-state size.
pub const Cmd = struct {
    gpa: Allocator,
    ops: std.ArrayList(Op) = .empty,

    pub fn init(gpa: Allocator) Cmd {
        return .{ .gpa = gpa };
    }

    pub fn deinit(c: *Cmd) void {
        c.ops.deinit(c.gpa);
    }

    pub fn reset(c: *Cmd) void {
        c.ops.clearRetainingCapacity();
    }

    pub fn slice(c: *const Cmd) []const Op {
        return c.ops.items;
    }

    pub fn getRows(c: *Cmd, out: Tensor, table: Tensor, ids: Tensor) !void {
        try c.ops.append(c.gpa, .{ .get_rows = .{ .out = out, .table = table, .ids = ids } });
    }

    pub fn rmsnorm(c: *Cmd, out: Tensor, x: Tensor, w: ?Tensor, eps: f32) !void {
        try c.ops.append(c.gpa, .{ .rmsnorm = .{ .out = out, .x = x, .w = w, .eps = eps } });
    }

    pub fn matmul(c: *Cmd, out: Tensor, x: Tensor, w: Tensor) !void {
        try c.ops.append(c.gpa, .{ .matmul = .{ .out = out, .x = x, .w = w } });
    }

    pub fn rope(c: *Cmd, q: Tensor, k: Tensor, pos: Tensor, p: RopeParams) !void {
        try c.ops.append(c.gpa, .{ .rope = .{ .q = q, .k = k, .pos = pos, .p = p } });
    }

    pub fn kvWrite(c: *Cmd, kv: KVLayer, k: Tensor, v: Tensor, slots: Tensor) !void {
        try c.ops.append(c.gpa, .{ .kv_write = .{ .kv = kv, .k = k, .v = v, .slots = slots } });
    }

    pub fn attention(c: *Cmd, out: Tensor, q: Tensor, kv: KVLayer, meta: AttnMeta, scale: f32, softcap: f32) !void {
        try c.ops.append(c.gpa, .{ .attention = .{ .out = out, .q = q, .kv = kv, .meta = meta, .scale = scale, .softcap = softcap } });
    }

    pub fn actMul(c: *Cmd, out: Tensor, gate: Tensor, up: Tensor, act: Act) !void {
        try c.ops.append(c.gpa, .{ .act_mul = .{ .out = out, .gate = gate, .up = up, .act = act } });
    }

    pub fn add(c: *Cmd, out: Tensor, a: Tensor, b: Tensor) !void {
        try c.ops.append(c.gpa, .{ .add = .{ .out = out, .a = a, .b = b } });
    }

    pub fn moeRoute(c: *Cmd, ids: Tensor, weights: Tensor, logits: Tensor, p: RouteParams) !void {
        try c.ops.append(c.gpa, .{ .moe_route = .{ .ids = ids, .weights = weights, .logits = logits, .p = p } });
    }

    pub fn matmulId(c: *Cmd, out: Tensor, x: Tensor, w: Tensor, ids: Tensor, map: ?Tensor) !void {
        try c.ops.append(c.gpa, .{ .matmul_id = .{ .out = out, .x = x, .w = w, .ids = ids, .map = map } });
    }

    pub fn moeCombine(c: *Cmd, out: Tensor, y: Tensor, weights: Tensor, shared: ?Tensor) !void {
        try c.ops.append(c.gpa, .{ .moe_combine = .{ .out = out, .y = y, .weights = weights, .shared = shared } });
    }
};

test "cmd records ops in order and is reusable" {
    var mem: [256]u8 align(64) = undefined;
    const buf: Buffer = .{ .host = &mem, .len = mem.len };
    const t = Tensor.init(&buf, 0, .f32, &.{4});
    var cmd = Cmd.init(std.testing.allocator);
    defer cmd.deinit();
    try cmd.add(t, t, t);
    try cmd.rmsnorm(t, t, null, 1e-5);
    try std.testing.expectEqual(@as(usize, 2), cmd.slice().len);
    try std.testing.expect(cmd.slice()[0] == .add and cmd.slice()[1] == .rmsnorm);
    cmd.reset();
    try std.testing.expectEqual(@as(usize, 0), cmd.slice().len);
}
