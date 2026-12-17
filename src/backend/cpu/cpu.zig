//! The CPU backend: host memory and the kernels, with a thread pool and SIMD. Every kernel has a scalar form
//! (`Options.simd = false`, one thread) that serves as the reference of the faster ones; for the integer matmul
//! the results are bit-identical whatever the thread count and instruction set.
const std = @import("std");
const Allocator = std.mem.Allocator;
const backend = @import("../backend.zig");
const DType = @import("../../core/dtype.zig").DType;
const simd = @import("../../core/simd.zig");

const attention = @import("attention.zig");
const common = @import("common.zig");
const elementwise = @import("elementwise.zig");
const matmul = @import("matmul.zig");
const moe = @import("moe.zig");
const norm_rope = @import("norm_rope.zig");
pub const pool = @import("pool.zig");

const Backend = backend.Backend;
const Buffer = backend.Buffer;
const Error = backend.Error;
const Op = backend.Op;
const Tensor = backend.Tensor;

const Cpu = struct {
    cx: common.Context,
    prof: ?Profile = null,
};

pub const Options = struct {
    /// Threads that run the kernels, the calling thread included; 0 picks `pool.defaultThreads()`.
    threads: u32 = 1,
    /// Use the vector kernels. Ignored (always off) in a build with `-Dsimd=false`.
    simd: bool = true,
    /// Time every op by kind (see `profile`); a development aid of `bench --profile`.
    profile: bool = false,
};

/// Time spent in each kind of op since the last reset, for a backend created with `Options.profile`.
pub const Profile = struct {
    io: std.Io,
    ns: [kinds]u64 = @splat(0),
    calls: [kinds]u64 = @splat(0),

    pub const kinds = @typeInfo(std.meta.Tag(Op)).@"enum".fields.len;

    pub fn name(kind: usize) []const u8 {
        return @typeInfo(std.meta.Tag(Op)).@"enum".fields[kind].name;
    }

    pub fn reset(p: *Profile) void {
        p.ns = @splat(0);
        p.calls = @splat(0);
    }
};

/// The profile of a backend made by `createWith` with `Options.profile`; null for any other backend.
pub fn profile(be: Backend) ?*Profile {
    if (be.vt != &vtable) return null;
    return if (self(be.ctx).prof) |*p| p else null;
}

const buffer_alignment: std.mem.Alignment = .fromByteUnits(64);

const vtable: Backend.VTable = .{
    .kind = .cpu,
    .caps = .{
        .unified_memory = true,
        .wrap_host_ptr = true,
        .async_submit = false,
        .max_buffer_bytes = std.math.maxInt(usize),
        .weight_dtypes = std.EnumSet(DType).initMany(&.{ .f32, .f16, .bf16, .q8_0, .q4_0, .q4_k, .q5_k, .q6_k }),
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

/// Create a single-threaded CPU backend with the vector kernels; `Backend.deinit` releases it.
pub fn create(gpa: Allocator) Allocator.Error!Backend {
    return build(gpa, null, true, null);
}

/// The thread count `Options.threads` stands for.
pub fn resolveThreads(threads: u32) u32 {
    return if (threads == 0) pool.defaultThreads() else @min(threads, pool.max_threads);
}

/// Create a CPU backend with a thread pool of `opts.threads` threads (it needs `io` for the pool's futexes).
pub fn createWith(gpa: Allocator, io: std.Io, opts: Options) !Backend {
    const n_threads = resolveThreads(opts.threads);
    const workers: ?*pool.Pool = if (n_threads > 1) try pool.Pool.init(gpa, io, n_threads) else null;
    errdefer if (workers) |p| p.deinit();
    return build(gpa, workers, opts.simd, if (opts.profile) .{ .io = io } else null);
}

/// On success the backend owns `workers` and releases it in `deinit`.
fn build(gpa: Allocator, workers: ?*pool.Pool, use_simd: bool, prof: ?Profile) Allocator.Error!Backend {
    const cpu = try gpa.create(Cpu);
    cpu.* = .{ .cx = .{ .gpa = gpa, .pool = workers, .simd = use_simd and simd.enabled }, .prof = prof };
    return .{ .ctx = cpu, .vt = &vtable };
}

fn self(ctx: *anyopaque) *Cpu {
    return @ptrCast(@alignCast(ctx));
}

fn alloc(ctx: *anyopaque, bytes: usize, usage: backend.Usage) Error!Buffer {
    _ = usage;
    const mem = self(ctx).cx.gpa.alignedAlloc(u8, buffer_alignment, bytes) catch return error.OutOfMemory;
    return .{ .host = mem.ptr, .len = bytes };
}

fn free(ctx: *anyopaque, buf: Buffer) void {
    const mem: []align(buffer_alignment.toByteUnits()) u8 = @alignCast(buf.host.?[0..buf.len]);
    self(ctx).cx.gpa.free(mem);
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
    const gpa = cpu.cx.gpa;
    cpu.cx.deinit();
    gpa.destroy(cpu);
}

fn submit(ctx: *anyopaque, ops: []const Op) Error!void {
    const cpu = self(ctx);
    const cx = &cpu.cx;
    // The ops of a step follow each other within microseconds: keep the workers polling until they are done.
    if (cx.pool) |p| p.hold();
    defer if (cx.pool) |p| p.release();
    var i: usize = 0;
    while (i < ops.len) {
        const op = &ops[i];
        if (op.* == .matmul and i + 1 < ops.len) {
            // Adjacent matmuls with the same input (q / k / v, gate / up) share one parallel region and one
            // quantization of the activations. Stop the run at max_fused or when the input or an output overlaps.
            const x = op.matmul.x;
            const mutates = matmul.overlaps(x, op.matmul.out);
            var end = i + 1;
            while (!mutates and end < ops.len and end - i < matmul.max_fused) : (end += 1) {
                if (ops[end] != .matmul) break;
                if (!matmul.sameInput(x, ops[end].matmul.x)) break;
                if (matmul.overlaps(x, ops[end].matmul.out)) break;
            }
            if (end - i >= 2) {
                for (ops[i..end]) |*m| try validate(m.matmul);
                const started = if (cpu.prof) |p| std.Io.Timestamp.now(p.io, .awake) else undefined;
                defer if (cpu.prof) |*p| {
                    const kind = @intFromEnum(std.meta.activeTag(op.*));
                    p.ns[kind] += @intCast(started.durationTo(std.Io.Timestamp.now(p.io, .awake)).toNanoseconds());
                    p.calls[kind] += end - i;
                };
                var mats: [matmul.max_fused]@TypeOf(op.matmul) = undefined;
                for (ops[i..end], 0..) |*m, k| mats[k] = m.matmul;
                try matmul.runFused(cx, mats[0 .. end - i]);
                i = end;
                continue;
            }
        }
        switch (op.*) {
            inline else => |payload| try validate(payload),
        }
        const started = if (cpu.prof) |p| std.Io.Timestamp.now(p.io, .awake) else undefined;
        defer if (cpu.prof) |*p| {
            const kind = @intFromEnum(std.meta.activeTag(op.*));
            p.ns[kind] += @intCast(started.durationTo(std.Io.Timestamp.now(p.io, .awake)).toNanoseconds());
            p.calls[kind] += 1;
        };
        try switch (op.*) {
            .get_rows => |o| elementwise.getRows(o),
            .rmsnorm => |o| norm_rope.rmsnorm(cx, o),
            .matmul => |o| matmul.run(cx, o),
            .rope => |o| norm_rope.rope(cx, o),
            .kv_write => |o| attention.kvWrite(o),
            .attention => |o| attention.attention(cx, o),
            .act_mul => |o| elementwise.actMul(cx, o),
            .add => |o| elementwise.add(o),
            .moe_route => |o| moe.route(cx, o),
            .matmul_id => |o| moe.matmulId(cx, o),
            .moe_combine => |o| moe.combine(cx, o),
        };
        i += 1;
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

test "a threaded backend can be created, used and released" {
    for ([_]u32{ 1, 2, 4 }) |threads| {
        const be = try createWith(std.testing.allocator, std.testing.io, .{ .threads = threads });
        defer be.deinit();
        const buf = try be.alloc(256, .activations);
        defer be.free(buf);
        const t = Tensor.init(&buf, 0, .f32, &.{ 4, 2 });
        try be.submit(&.{.{ .add = .{ .out = t, .a = t, .b = t } }});
        try std.testing.expectEqual(threads, self(be.ctx).cx.nThreads());
    }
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
