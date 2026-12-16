//! Helpers shared by the CPU kernels.
const std = @import("std");
const Allocator = std.mem.Allocator;
const backend = @import("../backend.zig");
const Pool = @import("pool.zig").Pool;

pub const Error = backend.Error;
pub const Op = backend.Op;

/// The payload struct of op variant `name`.
pub fn Payload(comptime name: []const u8) type {
    return @FieldType(Op, name);
}

pub fn require(ok: bool) Error!void {
    if (!ok) return error.InvalidArgument;
}

/// Largest head dimension the attention kernel keeps in stack accumulators.
pub const max_head_dim = 512;

/// What the kernels of one CPU backend share: the thread pool, the choice between the vector and the scalar
/// kernels, and scratch memory.
pub const Context = struct {
    gpa: Allocator,
    /// Null runs every kernel on the calling thread.
    pool: ?*Pool = null,
    /// Use the vector kernels. The scalar ones stay available as the reference (`--simd off`).
    simd: bool,
    scratch: []align(scratch_alignment) u8 = &.{},
    /// Cached rotary frequencies and the parameters they were computed for (see `norm_rope.rope`).
    rope_n_dims: u32 = 0,
    rope_base: f32 = 0,
    rope_scale: f32 = 0,
    rope_has_factors: bool = false,
    rope_factors: [max_head_dim / 2]f32 = undefined,
    rope_freqs: [max_head_dim / 2]f64 = undefined,

    pub const scratch_alignment = 64;

    pub fn deinit(cx: *Context) void {
        if (cx.pool) |p| p.deinit();
        cx.gpa.free(cx.scratch);
    }

    /// Threads that take part in a parallel region, the calling one included.
    pub fn nThreads(cx: *const Context) u32 {
        return if (cx.pool) |p| p.nThreads() else 1;
    }

    /// Call `body(ctx, chunk)` for every chunk in `0..n_chunks`, spread over the threads; see `Pool.parallelFor`.
    pub fn parallelFor(cx: *const Context, n_chunks: usize, ctx: anytype, comptime body: fn (@TypeOf(ctx), usize) void) void {
        if (cx.pool) |p| {
            p.parallelFor(n_chunks, ctx, body);
        } else {
            for (0..n_chunks) |chunk| body(ctx, chunk);
        }
    }

    /// `n` bytes of scratch memory with undefined contents, valid until the next call. The buffer grows on demand
    /// and never shrinks, so steady-state steps do not allocate.
    pub fn scratchBytes(cx: *Context, n: usize) Error![]align(scratch_alignment) u8 {
        if (cx.scratch.len < n) {
            const bigger = cx.gpa.alignedAlloc(u8, .fromByteUnits(scratch_alignment), n) catch return error.OutOfMemory;
            cx.gpa.free(cx.scratch);
            cx.scratch = bigger;
        }
        return cx.scratch[0..n];
    }
};

pub fn ceilDiv(a: usize, b: usize) usize {
    return (a + b - 1) / b;
}

test "scratch grows, keeps its alignment and is reused" {
    var cx: Context = .{ .gpa = std.testing.allocator, .simd = false };
    defer cx.deinit();
    const a = try cx.scratchBytes(100);
    try std.testing.expectEqual(@as(usize, 100), a.len);
    try std.testing.expect(@intFromPtr(a.ptr) % Context.scratch_alignment == 0);
    const b = try cx.scratchBytes(40); // smaller: same memory
    try std.testing.expectEqual(a.ptr, b.ptr);
    const c = try cx.scratchBytes(5000);
    try std.testing.expect(@intFromPtr(c.ptr) % Context.scratch_alignment == 0);
    try std.testing.expectEqual(@as(usize, 1), cx.nThreads());
}
