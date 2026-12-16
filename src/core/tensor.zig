//! Tensor views over backend memory, plus the bump-allocated per-step workspace.
const std = @import("std");
const DType = @import("dtype.zig").DType;

/// A block of backend memory. Tensors borrow it, so its owner (weight store, workspace, KV store)
/// must keep it at a stable address for as long as tensors exist.
pub const Buffer = struct {
    /// Host-visible base address; null for device-only memory.
    host: ?[*]u8,
    len: usize,
    /// Backend-private handle (for example an MTLBuffer).
    handle: ?*anyopaque = null,
    /// For wrapped host memory: where this buffer starts inside the wrapped region (a backend may
    /// split a large mapping into several buffers).
    host_off: usize = 0,
};

/// A strided view of a `Buffer`; it owns no memory.
pub const Tensor = struct {
    buf: *const Buffer,
    off: usize = 0,
    dtype: DType,
    /// Element counts; ne[0] is the innermost dimension (the convention of GGUF and ggml).
    ne: [4]u32,
    /// Byte strides; nb[0] is the size of one block (one element for unquantized types) and
    /// nb[1] is the size of one row.
    nb: [4]usize,

    /// Contiguous tensor; `ne` has 1 to 4 entries, missing trailing dimensions are 1.
    pub fn init(buf: *const Buffer, off: usize, dtype: DType, ne: []const u32) Tensor {
        std.debug.assert(ne.len >= 1 and ne.len <= 4);
        var full: [4]u32 = .{ 1, 1, 1, 1 };
        @memcpy(full[0..ne.len], ne);
        var nb: [4]usize = undefined;
        nb[0] = dtype.blockBytes();
        nb[1] = dtype.rowBytes(full[0]);
        nb[2] = nb[1] * full[1];
        nb[3] = nb[2] * full[2];
        return .{ .buf = buf, .off = off, .dtype = dtype, .ne = full, .nb = nb };
    }

    pub fn nelements(t: Tensor) usize {
        return @as(usize, t.ne[0]) * t.ne[1] * t.ne[2] * t.ne[3];
    }

    /// Number of rows (all dimensions but the innermost).
    pub fn nrows(t: Tensor) usize {
        return @as(usize, t.ne[1]) * t.ne[2] * t.ne[3];
    }

    pub fn nbytes(t: Tensor) usize {
        return t.nb[3] * t.ne[3];
    }

    /// Same data viewed with different dimensions (contiguous tensors only).
    pub fn reshape(t: Tensor, ne: []const u32) Tensor {
        std.debug.assert(t.isContiguous());
        const r = init(t.buf, t.off, t.dtype, ne);
        std.debug.assert(r.nelements() == t.nelements());
        return r;
    }

    pub fn isContiguous(t: Tensor) bool {
        return t.nb[0] == t.dtype.blockBytes() and t.nb[1] == t.dtype.rowBytes(t.ne[0]) and
            t.nb[2] == t.nb[1] * t.ne[1] and t.nb[3] == t.nb[2] * t.ne[2];
    }

    pub fn fits(t: Tensor) bool {
        return t.off <= t.buf.len and t.nbytes() <= t.buf.len - t.off;
    }

    /// Host address of the first byte. Only valid for host-visible buffers.
    pub fn data(t: Tensor) [*]u8 {
        return t.buf.host.? + t.off;
    }

    pub fn row(t: Tensor, r1: usize, r2: usize, r3: usize) [*]u8 {
        return t.data() + r1 * t.nb[1] + r2 * t.nb[2] + r3 * t.nb[3];
    }

    pub fn rowF32(t: Tensor, r1: usize, r2: usize, r3: usize) [*]f32 {
        std.debug.assert(t.dtype == .f32);
        return @ptrCast(@alignCast(t.row(r1, r2, r3)));
    }

    pub fn f32s(t: Tensor) [*]f32 {
        std.debug.assert(t.dtype == .f32);
        return @ptrCast(@alignCast(t.data()));
    }

    pub fn i32s(t: Tensor) [*]i32 {
        std.debug.assert(t.dtype == .i32);
        return @ptrCast(@alignCast(t.data()));
    }
};

/// Bump allocator for activations inside one buffer. `reset` between steps; nothing is freed
/// individually. The workspace must not move while tensors made from it are alive.
pub const Workspace = struct {
    buf: Buffer,
    top: usize = 0,
    /// Largest `top` seen since init (to size the buffer).
    peak: usize = 0,

    pub const alignment = 64;

    pub fn reset(w: *Workspace) void {
        w.top = 0;
    }

    pub fn alloc(w: *Workspace, dtype: DType, ne: []const u32) error{WorkspaceFull}!Tensor {
        const off = std.mem.alignForward(usize, w.top, alignment);
        const t = Tensor.init(&w.buf, off, dtype, ne);
        const end = std.math.add(usize, off, t.nbytes()) catch return error.WorkspaceFull;
        if (end > w.buf.len) return error.WorkspaceFull;
        w.top = end;
        w.peak = @max(w.peak, end);
        return t;
    }
};

test "tensor strides" {
    var mem: [4096]u8 align(64) = undefined;
    const buf: Buffer = .{ .host = &mem, .len = mem.len };
    const t = Tensor.init(&buf, 64, .q8_0, &.{ 64, 5, 2 });
    try std.testing.expectEqual(@as(usize, 34), t.nb[0]);
    try std.testing.expectEqual(@as(usize, 68), t.nb[1]);
    try std.testing.expectEqual(@as(usize, 340), t.nb[2]);
    try std.testing.expectEqual(@as(usize, 680), t.nbytes());
    try std.testing.expectEqual(@as(usize, 10), t.nrows());
    try std.testing.expect(t.isContiguous() and t.fits());
    try std.testing.expectEqual(@intFromPtr(&mem) + 64 + 68 * 2 + 340, @intFromPtr(t.row(2, 1, 0)));
}

test "workspace bumps, aligns and reports exhaustion" {
    var mem: [1024]u8 align(64) = undefined;
    var ws: Workspace = .{ .buf = .{ .host = &mem, .len = mem.len } };
    const a = try ws.alloc(.f32, &.{ 3, 5 });
    const b = try ws.alloc(.i32, &.{7});
    try std.testing.expectEqual(@as(usize, 0), a.off);
    try std.testing.expectEqual(@as(usize, 64), b.off);
    try std.testing.expectError(error.WorkspaceFull, ws.alloc(.f32, &.{1000}));
    ws.reset();
    try std.testing.expectEqual(@as(usize, 0), (try ws.alloc(.f32, &.{4})).off);
    try std.testing.expectEqual(@as(usize, 92), ws.peak);
}

test "reshape keeps data" {
    var mem: [256]u8 align(64) = undefined;
    const buf: Buffer = .{ .host = &mem, .len = mem.len };
    const t = Tensor.init(&buf, 0, .f32, &.{ 8, 4 });
    const r = t.reshape(&.{ 4, 2, 4 });
    try std.testing.expectEqual(t.data(), r.data());
    try std.testing.expectEqual(@as(usize, 16), r.nb[1]);
}
