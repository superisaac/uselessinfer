//! One backend made of two: an op goes to the primary when it supports it and to the secondary otherwise, in the
//! original order. Memory belongs to the primary; the secondary reads and writes the same bytes through the host
//! pointers of its buffers, so both need unified memory. A device backend in front of the CPU is the use: whatever the
//! GPU has no kernel for (an op, a weight type) still runs, and the model code does not know.
//!
//! Every switch from primary to secondary waits for the primary (the secondary reads what it wrote), and the
//! secondary is waited for before the primary continues; runs of supported ops are submitted together.
const std = @import("std");
const Allocator = std.mem.Allocator;
const backend = @import("backend.zig");

const Backend = backend.Backend;
const Buffer = backend.Buffer;
const Error = backend.Error;
const Op = backend.Op;

const Fallback = struct {
    gpa: Allocator,
    primary: Backend,
    secondary: Backend,
    /// The primary has been given ops since it was last waited for.
    in_flight: bool = false,
    vt: Backend.VTable,
};

/// Combine two backends; on success the result owns both and `deinit` releases them. Both must have unified memory.
pub fn create(gpa: Allocator, primary: Backend, secondary: Backend) Error!Backend {
    const pc = primary.caps();
    const sc = secondary.caps();
    if (!pc.unified_memory or !sc.unified_memory) return error.InvalidArgument;
    const f = try gpa.create(Fallback);
    f.* = .{
        .gpa = gpa,
        .primary = primary,
        .secondary = secondary,
        .vt = .{
            .kind = primary.kind(),
            .caps = .{
                .unified_memory = true,
                .wrap_host_ptr = pc.wrap_host_ptr,
                .async_submit = pc.async_submit,
                .max_buffer_bytes = pc.max_buffer_bytes,
                // A weight type only the secondary computes with still sits in the primary's memory.
                .weight_dtypes = pc.weight_dtypes.unionWith(sc.weight_dtypes),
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
        },
    };
    return .{ .ctx = f, .vt = &f.vt };
}

fn self(ctx: *anyopaque) *Fallback {
    return @ptrCast(@alignCast(ctx));
}

fn alloc(ctx: *anyopaque, bytes: usize, usage: backend.Usage) Error!Buffer {
    return self(ctx).primary.alloc(bytes, usage);
}

fn free(ctx: *anyopaque, buf: Buffer) void {
    self(ctx).primary.free(buf);
}

fn wrapHost(ctx: *anyopaque, gpa: Allocator, host: []align(std.heap.page_size_min) const u8) Error![]Buffer {
    return self(ctx).primary.wrapHost(gpa, host);
}

fn upload(ctx: *anyopaque, dst: Buffer, off: usize, src: []const u8) Error!void {
    return self(ctx).primary.upload(dst, off, src);
}

fn download(ctx: *anyopaque, src: Buffer, off: usize, dst: []u8) Error!void {
    return self(ctx).primary.download(src, off, dst);
}

fn supports(ctx: *anyopaque, op: *const Op) bool {
    const f = self(ctx);
    return f.primary.supports(op) or f.secondary.supports(op);
}

fn submit(ctx: *anyopaque, ops: []const Op) Error!void {
    const f = self(ctx);
    var i: usize = 0;
    while (i < ops.len) {
        const on_primary = f.primary.supports(&ops[i]);
        var end = i + 1;
        while (end < ops.len and f.primary.supports(&ops[end]) == on_primary) end += 1;
        if (on_primary) {
            try f.primary.submit(ops[i..end]);
            f.in_flight = true;
        } else {
            if (f.in_flight) {
                try f.primary.sync();
                f.in_flight = false;
            }
            try f.secondary.submit(ops[i..end]);
            try f.secondary.sync();
        }
        i = end;
    }
}

fn sync(ctx: *anyopaque) Error!void {
    const f = self(ctx);
    f.in_flight = false;
    try f.primary.sync();
    try f.secondary.sync();
}

fn deinit(ctx: *anyopaque) void {
    const f = self(ctx);
    f.secondary.deinit();
    f.primary.deinit();
    f.gpa.destroy(f);
}

// ---- tests -----------------------------------------------------------------------------------------------------

const testing = std.testing;
const cpu = @import("cpu/cpu.zig");
const Tensor = backend.Tensor;

/// What the spies saw, in order, as text like "P submit add; P sync; S submit matmul".
const Log = struct {
    text: std.ArrayList(u8) = .empty,

    fn add(l: *Log, comptime fmt: []const u8, args: anytype) void {
        l.text.print(testing.allocator, fmt, args) catch @panic("out of memory");
    }

    fn deinit(l: *Log) void {
        l.text.deinit(testing.allocator);
    }
};

/// A backend that runs on an inner one, accepts only some kinds of ops and writes down what it is asked to do.
const Spy = struct {
    name: u8,
    inner: Backend,
    accepts: std.EnumSet(std.meta.Tag(Op)),
    log: *Log,
    vt: Backend.VTable,

    fn create(name: u8, inner: Backend, accepts: []const std.meta.Tag(Op), log: *Log) !*Spy {
        const s = try testing.allocator.create(Spy);
        s.* = .{ .name = name, .inner = inner, .accepts = .initMany(accepts), .log = log, .vt = inner.vt.* };
        s.vt.alloc = spyAlloc;
        s.vt.free = spyFree;
        s.vt.wrapHost = spyWrapHost;
        s.vt.upload = spyUpload;
        s.vt.download = spyDownload;
        s.vt.supports = spySupports;
        s.vt.submit = spySubmit;
        s.vt.sync = spySync;
        s.vt.deinit = spyDeinit;
        return s;
    }

    fn be(s: *Spy) Backend {
        return .{ .ctx = s, .vt = &s.vt };
    }

    fn of(ctx: *anyopaque) *Spy {
        return @ptrCast(@alignCast(ctx));
    }

    fn spyAlloc(ctx: *anyopaque, bytes: usize, usage: backend.Usage) Error!Buffer {
        return of(ctx).inner.alloc(bytes, usage);
    }

    fn spyFree(ctx: *anyopaque, buf: Buffer) void {
        of(ctx).inner.free(buf);
    }

    fn spyWrapHost(ctx: *anyopaque, gpa: Allocator, host: []align(std.heap.page_size_min) const u8) Error![]Buffer {
        return of(ctx).inner.wrapHost(gpa, host);
    }

    fn spyUpload(ctx: *anyopaque, dst: Buffer, off: usize, src: []const u8) Error!void {
        return of(ctx).inner.upload(dst, off, src);
    }

    fn spyDownload(ctx: *anyopaque, src: Buffer, off: usize, dst: []u8) Error!void {
        return of(ctx).inner.download(src, off, dst);
    }

    fn spySupports(ctx: *anyopaque, op: *const Op) bool {
        return of(ctx).accepts.contains(std.meta.activeTag(op.*));
    }

    fn spySubmit(ctx: *anyopaque, ops: []const Op) Error!void {
        const s = of(ctx);
        s.log.add("{c} submit", .{s.name});
        for (ops) |*op| s.log.add(" {t}", .{std.meta.activeTag(op.*)});
        s.log.add("; ", .{});
        for (ops) |*op| if (!spySupports(ctx, op)) return error.Unsupported;
        try s.inner.submit(ops);
    }

    fn spySync(ctx: *anyopaque) Error!void {
        const s = of(ctx);
        s.log.add("{c} sync; ", .{s.name});
        try s.inner.sync();
    }

    fn spyDeinit(ctx: *anyopaque) void {
        const s = of(ctx);
        s.inner.deinit();
        testing.allocator.destroy(s);
    }
};

const Fixture = struct {
    log: Log = .{},
    fb: Backend,
    buf: Buffer,
    t: Tensor,

    fn init(f: *Fixture, primary_accepts: []const std.meta.Tag(Op), secondary_accepts: []const std.meta.Tag(Op)) !void {
        f.log = .{};
        const p = try Spy.create('P', try cpu.create(testing.allocator), primary_accepts, &f.log);
        const s = try Spy.create('S', try cpu.create(testing.allocator), secondary_accepts, &f.log);
        f.fb = try create(testing.allocator, p.be(), s.be());
        f.buf = try f.fb.alloc(1024, .activations);
        f.t = Tensor.init(&f.buf, 0, .f32, &.{ 4, 2 });
    }

    fn deinit(f: *Fixture) void {
        f.fb.free(f.buf);
        f.fb.deinit();
        f.log.deinit();
    }

    fn add(f: *const Fixture) Op {
        return .{ .add = .{ .out = f.t, .a = f.t, .b = f.t } };
    }

    fn norm(f: *const Fixture) Op {
        return .{ .rmsnorm = .{ .out = f.t, .x = f.t, .w = null, .eps = 1e-5 } };
    }

    fn matmul(f: *const Fixture) Op {
        return .{ .matmul = .{ .out = Tensor.init(&f.buf, 256, .f32, &.{ 2, 2 }), .x = f.t, .w = Tensor.init(&f.buf, 512, .f32, &.{ 4, 2 }) } };
    }
};

test "ops are routed by support, in order, with the waits where the devices change" {
    var f: Fixture = undefined;
    try f.init(&.{ .add, .rmsnorm }, &.{ .add, .rmsnorm, .matmul });
    defer f.deinit();
    try f.fb.submit(&.{ f.add(), f.add(), f.matmul(), f.matmul(), f.norm(), f.add() });
    try f.fb.sync();
    try testing.expectEqualStrings(
        "P submit add add; P sync; S submit matmul matmul; S sync; P submit rmsnorm add; P sync; S sync; ",
        f.log.text.items,
    );
}

test "nothing is waited for when the primary has nothing in flight" {
    var f: Fixture = undefined;
    try f.init(&.{.add}, &.{.matmul});
    defer f.deinit();
    try f.fb.submit(&.{ f.matmul(), f.matmul() });
    try testing.expectEqualStrings("S submit matmul matmul; S sync; ", f.log.text.items);
    f.log.text.clearRetainingCapacity();
    try f.fb.submit(&.{});
    try testing.expectEqualStrings("", f.log.text.items);
}

test "an op that neither backend supports is an error" {
    var f: Fixture = undefined;
    try f.init(&.{.add}, &.{.add});
    defer f.deinit();
    const op = f.matmul();
    try testing.expect(!f.fb.supports(&op));
    try testing.expect(f.fb.supports(&f.add()));
    try testing.expectError(error.Unsupported, f.fb.submit(&.{ f.add(), op }));
}

test "memory is the primary's and the caps are the best of both" {
    var f: Fixture = undefined;
    try f.init(&.{}, &.{});
    defer f.deinit(); // the leak check of the test allocator shows that both backends are released
    try testing.expect(f.fb.caps().unified_memory);
    try testing.expectEqual(backend.Kind.cpu, f.fb.kind());
    try f.fb.upload(f.buf, 0, "abc");
    var out: [3]u8 = undefined;
    try f.fb.download(f.buf, 0, &out);
    try testing.expectEqualStrings("abc", &out);
    const bufs = try f.fb.wrapHost(testing.allocator, host_page[0..]);
    testing.allocator.free(bufs);
}

var host_page: [4096]u8 align(std.heap.page_size_min) = @splat(0);

test "the combination computes what the secondary alone computes" {
    const alone = try cpu.create(testing.allocator);
    defer alone.deinit();
    var f: Fixture = undefined;
    try f.init(&.{ .add, .act_mul }, &.{ .add, .act_mul, .rmsnorm, .matmul });
    defer f.deinit();

    const ref_buf = try alone.alloc(1024, .activations);
    defer alone.free(ref_buf);
    const ref_t = Tensor.init(&ref_buf, 0, .f32, &.{ 4, 2 });
    const x: [8]f32 = .{ 1, -2, 3, 0.5, -1.5, 2, 0.25, 4 };
    try alone.upload(ref_buf, 0, std.mem.asBytes(&x));
    try f.fb.upload(f.buf, 0, std.mem.asBytes(&x));

    const ops_alone: [3]Op = .{
        .{ .add = .{ .out = ref_t, .a = ref_t, .b = ref_t } },
        .{ .rmsnorm = .{ .out = ref_t, .x = ref_t, .w = null, .eps = 1e-5 } },
        .{ .act_mul = .{ .out = ref_t, .gate = ref_t, .up = ref_t, .act = .silu } },
    };
    try alone.submit(&ops_alone);
    try f.fb.submit(&.{
        f.add(),
        f.norm(),
        .{ .act_mul = .{ .out = f.t, .gate = f.t, .up = f.t, .act = .silu } },
    });
    try f.fb.sync();
    var a: [8]f32 = undefined;
    var b: [8]f32 = undefined;
    try alone.download(ref_buf, 0, std.mem.asBytes(&a));
    try f.fb.download(f.buf, 0, std.mem.asBytes(&b));
    try testing.expectEqualSlices(f32, &a, &b);
}

test "two backends without unified memory cannot be combined" {
    const a = try cpu.create(testing.allocator);
    defer a.deinit();
    var vt = a.vt.*;
    vt.caps.unified_memory = false;
    const device_only: Backend = .{ .ctx = a.ctx, .vt = &vt };
    try testing.expectError(error.InvalidArgument, create(testing.allocator, device_only, a));
    try testing.expectError(error.InvalidArgument, create(testing.allocator, a, device_only));
}
