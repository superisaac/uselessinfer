//! The CPU backend: host memory, scalar reference kernels. It is the correctness oracle for every
//! other backend; SIMD and threading are added behind the same interface.
const std = @import("std");
const Allocator = std.mem.Allocator;
const backend = @import("../backend.zig");
const DType = @import("../../core/dtype.zig").DType;

const attention = @import("attention.zig");
const elementwise = @import("elementwise.zig");
const matmul = @import("matmul.zig");
const norm_rope = @import("norm_rope.zig");

const Backend = backend.Backend;
const Buffer = backend.Buffer;
const Error = backend.Error;
const Op = backend.Op;
const Tensor = backend.Tensor;

const Cpu = struct { gpa: Allocator };

const buffer_alignment: std.mem.Alignment = .fromByteUnits(64);

const vtable: Backend.VTable = .{
    .kind = .cpu,
    .caps = .{
        .unified_memory = true,
        .wrap_host_ptr = true,
        .async_submit = false,
        .max_buffer_bytes = std.math.maxInt(usize),
        .weight_dtypes = std.EnumSet(DType).initMany(&.{ .f32, .f16, .bf16, .q8_0, .q4_0, .q6_k }),
    },
    .alloc = alloc,
    .free = free,
    .wrapHost = wrapHost,
    .upload = upload,
    .download = download,
    .supports = supports,
    .submit = submit,
    .sync = sync,
    .deinit = deinit,
};

/// Create a CPU backend; `Backend.deinit` releases it.
pub fn create(gpa: Allocator) Allocator.Error!Backend {
    const cpu = try gpa.create(Cpu);
    cpu.* = .{ .gpa = gpa };
    return .{ .ctx = cpu, .vt = &vtable };
}

fn self(ctx: *anyopaque) *Cpu {
    return @ptrCast(@alignCast(ctx));
}

fn alloc(ctx: *anyopaque, bytes: usize, usage: backend.Usage) Error!Buffer {
    _ = usage;
    const mem = self(ctx).gpa.alignedAlloc(u8, buffer_alignment, bytes) catch return error.OutOfMemory;
    return .{ .host = mem.ptr, .len = bytes };
}

fn free(ctx: *anyopaque, buf: Buffer) void {
    const mem: []align(buffer_alignment.toByteUnits()) u8 = @alignCast(buf.host.?[0..buf.len]);
    self(ctx).gpa.free(mem);
}

fn wrapHost(ctx: *anyopaque, gpa: Allocator, host: []align(std.heap.page_size_min) const u8) Error![]Buffer {
    _ = ctx;
    const bufs = try gpa.alloc(Buffer, 1);
    bufs[0] = .{ .host = @constCast(host.ptr), .len = host.len };
    return bufs;
}

fn upload(ctx: *anyopaque, dst: Buffer, off: usize, src: []const u8) Error!void {
    _ = ctx;
    if (off > dst.len or src.len > dst.len - off) return error.InvalidArgument;
    @memcpy(dst.host.?[off..][0..src.len], src);
}

fn download(ctx: *anyopaque, src: Buffer, off: usize, dst: []u8) Error!void {
    _ = ctx;
    if (off > src.len or dst.len > src.len - off) return error.InvalidArgument;
    @memcpy(dst, src.host.?[off..][0..dst.len]);
}

fn supports(ctx: *anyopaque, op: *const Op) bool {
    _ = ctx;
    _ = op;
    return true;
}

fn sync(ctx: *anyopaque) Error!void {
    _ = ctx;
}

fn deinit(ctx: *anyopaque) void {
    const cpu = self(ctx);
    cpu.gpa.destroy(cpu);
}

fn submit(ctx: *anyopaque, ops: []const Op) Error!void {
    _ = ctx;
    for (ops) |*op| {
        switch (op.*) {
            inline else => |payload| try validate(payload),
        }
        try switch (op.*) {
            .get_rows => |o| elementwise.getRows(o),
            .rmsnorm => |o| norm_rope.rmsnorm(o),
            .matmul => |o| matmul.run(o),
            .rope => |o| norm_rope.rope(o),
            .kv_write => |o| attention.kvWrite(o),
            .attention => |o| attention.attention(o),
            .act_mul => |o| elementwise.actMul(o),
            .add => |o| elementwise.add(o),
        };
    }
}

/// Every tensor an op mentions must be host-visible and inside its buffer.
fn validate(x: anytype) Error!void {
    const T = @TypeOf(x);
    if (T == Tensor) {
        if (x.buf.host == null or !x.fits()) return error.InvalidArgument;
    } else switch (@typeInfo(T)) {
        .@"struct" => inline for (std.meta.fields(T)) |f| try validate(@field(x, f.name)),
        .optional => if (x) |v| try validate(v),
        else => {},
    }
}

test "buffers round trip and bounds are enforced" {
    const be = try create(std.testing.allocator);
    defer be.deinit();
    const buf = try be.alloc(64, .activations);
    defer be.free(buf);
    try be.upload(buf, 8, "hello");
    var out: [5]u8 = undefined;
    try be.download(buf, 8, &out);
    try std.testing.expectEqualStrings("hello", &out);
    try std.testing.expectError(error.InvalidArgument, be.upload(buf, 62, "abc"));
    try std.testing.expectError(error.InvalidArgument, be.download(buf, 65, out[0..0]));
    try std.testing.expect(be.caps().unified_memory);
}

test "ops that reference memory outside their buffer are rejected" {
    const be = try create(std.testing.allocator);
    defer be.deinit();
    const buf = try be.alloc(64, .activations);
    defer be.free(buf);
    const ok = Tensor.init(&buf, 0, .f32, &.{ 4, 2 });
    const too_big = Tensor.init(&buf, 40, .f32, &.{ 4, 2 }); // 40 + 32 bytes > 64
    try be.submit(&.{.{ .add = .{ .out = ok, .a = ok, .b = ok } }});
    try std.testing.expectError(error.InvalidArgument, be.submit(&.{.{ .add = .{ .out = too_big, .a = ok, .b = ok } }}));
}
