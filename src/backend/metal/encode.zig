//! Turns the ops of a step into dispatches on one compute encoder: which pipeline, which buffers, what geometry. The
//! kernels themselves are in kernels/*.metal; the per-op code is in ops/*.zig and uses the `Encoder` below.
const std = @import("std");
const Allocator = std.mem.Allocator;
const backend = @import("../backend.zig");
const mtl = @import("mtl.zig");
const pipelines = @import("pipelines.zig");
const hazards = @import("hazards.zig");
const params = @import("params.zig");

const Error = backend.Error;
const Op = backend.Op;
const Tensor = backend.Tensor;

const elementwise = @import("ops/elementwise.zig");
const norm_rope = @import("ops/norm_rope.zig");
const attention = @import("ops/attention.zig");
const matmul = @import("ops/matmul.zig");
const moe = @import("ops/moe.zig");
const rope_table = @import("ops/rope_table.zig");

/// What encoding needs from the backend: the allocator and the pipelines.
pub const Context = struct {
    gpa: Allocator,
    cache: pipelines.Cache,
    /// The GPU has matrix units (`simdgroup_matrix`: Apple family 7 and later), so products of many tokens are tiled.
    simdgroup_matrix: bool,
    /// From this many pairs per expert (on average) a `matmul_id` that has scratch groups its pairs by expert and runs tiles
    /// (`mul_mm_id`); fewer run a matrix-vector kernel per pair.
    moe_mm_min_pairs: u32,
    /// The dispatches of a step may overlap: the encoder is concurrent, and ops that depend on each other are separated
    /// by a barrier.
    concurrent: bool,
    /// The rotary frequencies of the last rope op.
    rope: rope_table.Table = .{},
};

/// A compute encoder being filled with dispatches.
pub const Encoder = struct {
    cx: *Context,
    cmd: mtl.Object,
    /// The attention metadata that has been checked in this submit (all layers of a step share it).
    attn_checked: ?attention.Checked = null,
    /// Dispatches and barriers encoded so far.
    n_dispatches: u32 = 0,
    n_barriers: u32 = 0,
    /// What the ops since the last barrier read and wrote (of a concurrent encoder).
    tracker: hazards.Tracker = .{},

    /// Make `kernel` (specialized by `consts`) the current pipeline.
    pub fn use(e: *const Encoder, kernel: [:0]const u8, consts: []const params.Const) Error!pipelines.Pipeline {
        const p = try e.cx.cache.get(e.cx.gpa, kernel, consts);
        mtl.setPipeline(e.cmd, p.pso);
        return p;
    }

    /// Bind the memory of `t` (from its first byte) as buffer argument `index`.
    pub fn bind(e: *const Encoder, index: u32, t: Tensor) void {
        mtl.setBuffer(e.cmd, t.buf.handle.?, t.off, index);
    }

    /// Bind the memory of `t` from `skip` bytes after its first byte.
    pub fn bindFrom(e: *const Encoder, index: u32, t: Tensor, skip: usize) void {
        mtl.setBuffer(e.cmd, t.buf.handle.?, t.off + skip, index);
    }

    /// Pass a parameter struct by value as argument `index`.
    pub fn args(e: *const Encoder, index: u32, p: anytype) void {
        mtl.setBytes(e.cmd, &p, @sizeOf(@TypeOf(p)), index);
    }

    /// Threadgroup memory of `bytes` for the next dispatches, as argument `index`.
    pub fn threadgroupMemory(e: *const Encoder, index: u32, bytes: usize) void {
        mtl.setThreadgroupMemory(e.cmd, std.mem.alignForward(usize, bytes, 16), index);
    }

    pub fn dispatch(e: *Encoder, groups: mtl.Size3, threads: mtl.Size3) void {
        e.n_dispatches += 1;
        mtl.dispatch(e.cmd, groups, threads);
    }

    /// Everything dispatched so far finishes before anything dispatched after this starts: for an op whose own dispatches
    /// depend on each other. (A serial encoder does it anyway. The tracker keeps what the op recorded: the barrier only
    /// orders more than it needs to.)
    pub fn barrier(e: *Encoder) void {
        if (!e.cx.concurrent) return;
        mtl.barrier(e.cmd);
        e.n_barriers += 1;
    }
};

/// The payload struct of op variant `tag`.
pub fn Payload(comptime tag: std.meta.Tag(Op)) type {
    return @FieldType(Op, @tagName(tag));
}

pub fn require(ok: bool) Error!void {
    if (!ok) return error.InvalidArgument;
}

/// A 32-bit parameter from a size, or `InvalidArgument` when it does not fit.
pub fn u32Of(x: anytype) Error!u32 {
    return std.math.cast(u32, x) orelse error.InvalidArgument;
}

pub fn ceilDiv(a: usize, b: usize) u32 {
    return @intCast((a + b - 1) / b);
}

/// Every tensor in `x` (an op payload, or part of one) is in memory that Metal made or wrapped, and its strides fit the
/// 32-bit parameters of the kernels.
pub fn onDevice(x: anytype) bool {
    const T = @TypeOf(x);
    if (T == Tensor) {
        if (x.buf.handle == null) return false;
        for (1..4) |d| if (x.ne[d] > 1 and x.nb[d] > std.math.maxInt(u32)) return false;
        return true;
    }
    return switch (@typeInfo(T)) {
        .@"struct" => |s| inline for (s.fields) |f| {
            if (!onDevice(@field(x, f.name))) break false;
        } else true,
        .optional => if (x) |v| onDevice(v) else true,
        else => true,
    };
}

/// Every tensor in `x` lies inside its buffer.
fn inBounds(x: anytype) bool {
    const T = @TypeOf(x);
    if (T == Tensor) return x.fits();
    return switch (@typeInfo(T)) {
        .@"struct" => |s| inline for (s.fields) |f| {
            if (!inBounds(@field(x, f.name))) break false;
        } else true,
        .optional => if (x) |v| inBounds(v) else true,
        else => true,
    };
}

/// Whether the GPU can run `op`: its tensors are in Metal memory and have the types and layouts the kernels read.
pub fn supports(op: *const Op) bool {
    return switch (op.*) {
        inline else => |o| onDevice(o),
    } and switch (op.*) {
        .get_rows => |o| elementwise.supportsGetRows(o),
        .rmsnorm => |o| norm_rope.supportsRmsnorm(o),
        .matmul => |o| matmul.supports(o),
        .attention => |o| attention.supportsAttention(o),
        .rope => |o| norm_rope.supportsRope(o),
        .kv_write => |o| attention.supportsKvWrite(o),
        .act_mul => |o| elementwise.supportsActMul(o),
        .add => |o| elementwise.supportsAdd(o),
        .moe_route => |o| moe.supportsRoute(o),
        .matmul_id => |o| moe.supportsMatmulId(o),
        .moe_combine => |o| moe.supportsCombine(o),
    };
}

/// Encode one op. Shapes that do not fit together are `InvalidArgument`, as on the CPU.
pub fn encode(e: *Encoder, op: *const Op) Error!void {
    switch (op.*) {
        inline else => |o| if (!inBounds(o)) return error.InvalidArgument,
    }
    if (e.cx.concurrent) {
        const access = hazards.Access.of(op);
        if (e.tracker.needsBarrier(access)) {
            mtl.barrier(e.cmd);
            e.n_barriers += 1;
            e.tracker.clear();
        }
        e.tracker.record(access);
    }
    switch (op.*) {
        .get_rows => |o| try elementwise.getRows(e, o),
        .rmsnorm => |o| try norm_rope.rmsnorm(e, o),
        .matmul => |o| try matmul.run(e, o),
        .attention => |o| try attention.attention(e, o),
        .rope => |o| try norm_rope.rope(e, o),
        .kv_write => |o| try attention.kvWrite(e, o),
        .act_mul => |o| try elementwise.actMul(e, o),
        .add => |o| try elementwise.add(e, o),
        .moe_route => |o| try moe.route(e, o),
        .matmul_id => |o| try moe.matmulId(e, o),
        .moe_combine => |o| try moe.combine(e, o),
    }
}
