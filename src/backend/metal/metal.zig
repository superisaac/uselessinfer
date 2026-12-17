//! The Metal backend: runs the ops on the Apple GPU. All memory is shared storage, so the CPU and the GPU see the same
//! bytes (`Buffer.host` is the buffer's `contents`), weights are read where the mmap'd file is, and `upload` and
//! `download` are plain copies. Design and numerics: docs/plans/m4-metal.md.
const std = @import("std");
const Allocator = std.mem.Allocator;
const backend = @import("../backend.zig");
const DType = @import("../../core/dtype.zig").DType;
const mtl = @import("mtl.zig");
const encode = @import("encode.zig");
const pipelines = @import("pipelines.zig");

const Backend = backend.Backend;
const Buffer = backend.Buffer;
const Error = backend.Error;
const Op = backend.Op;

/// True in a build that contains this backend (the stub of a build without `-Dmetal` says false).
pub const available = true;

pub const Options = struct {
    /// The largest buffer to create or wrap, in bytes; 0 means the device's limit. A small value lets tests
    /// exercise the splitting of large mappings without gigabytes of memory.
    max_buffer_bytes: usize = 0,
    /// Whether to use the matrix units for products of many tokens (`mul_mm`): null asks the device, false makes every
    /// product run on the vector kernel (what a GPU without matrix units does; tests use it to cover that path).
    simdgroup_matrix: ?bool = null,
    /// Whether the dispatches of a step may overlap, with a barrier only between ops that depend on each other: null
    /// says yes unless the environment has USELESSINFER_METAL_SERIAL (the way to find out whether a wrong result comes
    /// from a missing barrier); false runs them one after another.
    concurrent: ?bool = null,
};

/// What the backend has spent on its work since it was created or the stats were reset (`bench --profile` prints it).
pub const Stats = struct {
    /// Command buffers committed (one per `submit`, so one per step of an engine) and dispatches in them.
    submits: u64 = 0,
    dispatches: u64 = 0,
    /// Barriers between them (a serial encoder needs none).
    barriers: u64 = 0,
    /// Time the CPU spent encoding ops, and blocked waiting for the GPU, in nanoseconds.
    encode_ns: u64 = 0,
    wait_ns: u64 = 0,
    /// Time the GPU spent on the command buffers, from the start of each to its end.
    gpu_ns: u64 = 0,
};

/// The stats of a Metal backend; null for any other.
pub fn stats(be: Backend) ?*Stats {
    return if (isMetal(be)) &self(be.ctx).stats else null;
}

const Metal = struct {
    gpa: Allocator,
    dev: mtl.Object,
    queue: mtl.Object,
    /// The virtual memory page size: the alignment of wrapped memory.
    page: usize,
    /// The largest buffer, a whole number of pages.
    limit: usize,
    /// Buffers made by `wrapHost`: the caller holds no handle that could free them, so `deinit` releases them.
    wraps: std.ArrayList(mtl.Object) = .empty,
    /// The command buffer most recently committed and not yet waited for.
    pending: ?mtl.Object = null,
    /// What encoding the ops needs: the shader pipelines.
    cx: encode.Context,
    stats: Stats = .{},
    /// Per instance, because `caps` depends on the device.
    vt: Backend.VTable,

    /// Wait until the GPU has finished everything submitted so far.
    fn waitIdle(m: *Metal) Error!void {
        const cmd = m.pending orelse return;
        m.pending = null;
        defer mtl.release(cmd);
        var text: mtl.ErrText = undefined;
        const started = mtl.nowNs();
        const status = mtl.cmdWait(cmd, &text);
        m.stats.wait_ns += mtl.nowNs() - started;
        m.stats.gpu_ns += @intFromFloat(mtl.cmdGpuSeconds(cmd) * 1e9);
        if (status == null) return;
        std.log.err("metal: a command buffer failed (status {d}): {s}", .{ status.?, std.mem.sliceTo(&text, 0) });
        return error.DeviceFailure;
    }
};

const weight_dtypes = std.EnumSet(DType).initMany(&.{ .f32, .f16, .bf16, .q8_0, .q4_0, .q4_k, .q5_k, .q6_k });

/// Create a Metal backend on the system's default GPU. `error.Unsupported` when the machine has none.
pub fn create(gpa: Allocator, opts: Options) Error!Backend {
    const dev = mtl.deviceCreate() orelse return error.Unsupported;
    errdefer mtl.release(dev);
    const queue = mtl.queueCreate(dev) orelse return error.DeviceFailure;
    errdefer mtl.release(queue);

    const page = mtl.pageSize();
    var limit = mtl.maxBufferLength(dev);
    if (opts.max_buffer_bytes != 0) limit = @min(limit, opts.max_buffer_bytes);
    limit = std.mem.alignBackward(usize, limit, page);
    if (limit < Segments.min_pages * page) return error.InvalidArgument;

    const m = try gpa.create(Metal);
    m.* = .{
        .gpa = gpa,
        .dev = dev,
        .queue = queue,
        .page = page,
        .limit = limit,
        .cx = .{ .gpa = gpa, .cache = pipelines.Cache.init(dev), .simdgroup_matrix = opts.simdgroup_matrix orelse (mtl.appleFamily(dev) >= 7), .concurrent = opts.concurrent orelse (std.c.getenv("USELESSINFER_METAL_SERIAL") == null) },
        .vt = .{
            .kind = .metal,
            .caps = .{
                .unified_memory = true,
                .wrap_host_ptr = true,
                .async_submit = true,
                .max_buffer_bytes = limit,
                .weight_dtypes = weight_dtypes,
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
    return .{ .ctx = m, .vt = &m.vt };
}

fn self(ctx: *anyopaque) *Metal {
    return @ptrCast(@alignCast(ctx));
}

fn isMetal(be: Backend) bool {
    return be.vt.deinit == &deinit;
}

/// The GPU's name, for banners; null when `be` is not a Metal backend.
pub fn deviceName(be: Backend, out: []u8) ?[]const u8 {
    return if (isMetal(be)) mtl.deviceName(self(be.ctx).dev, out) else null;
}

fn alloc(ctx: *anyopaque, bytes: usize, usage: backend.Usage) Error!Buffer {
    _ = usage;
    const m = self(ctx);
    if (bytes > m.limit) return error.OutOfMemory;
    const handle = mtl.bufferCreate(m.dev, bytes) orelse return error.OutOfMemory;
    return .{ .host = mtl.bufferContents(handle), .len = bytes, .handle = handle };
}

fn free(ctx: *anyopaque, buf: Buffer) void {
    // The GPU may still be reading it.
    self(ctx).waitIdle() catch {};
    mtl.release(buf.handle);
}

/// How a mapping of `total` bytes is cut into buffers of at most `limit` bytes: consecutive segments overlap by a
/// quarter of a full one, so anything up to that size lies wholly inside some segment.
const Segments = struct {
    /// Bytes of a full segment.
    len: usize,
    /// Distance between the starts of consecutive segments.
    stride: usize,
    count: usize,

    /// The smallest limit in pages that leaves room for an overlap.
    const min_pages = 4;

    /// `total` and `limit` are multiples of `page`.
    fn plan(total: usize, limit: usize, page: usize) ?Segments {
        if (total == 0 or limit < min_pages * page) return null;
        const len = @min(total, limit);
        if (len == total) return .{ .len = len, .stride = len, .count = 1 };
        const stride = len - std.mem.alignBackward(usize, len / 4, page);
        return .{ .len = len, .stride = stride, .count = 1 + (std.math.divCeil(usize, total - len, stride) catch unreachable) };
    }

    fn start(s: Segments, i: usize) usize {
        return i * s.stride;
    }

    fn length(s: Segments, i: usize, total: usize) usize {
        return @min(s.len, total - s.start(i));
    }

    /// The largest tensor that is certain to lie inside one segment.
    fn overlap(s: Segments) usize {
        return s.len - s.stride;
    }
};

fn wrapHost(ctx: *anyopaque, gpa: Allocator, host: []align(std.heap.page_size_min) const u8) Error![]Buffer {
    const m = self(ctx);
    if (host.len == 0 or !std.mem.isAligned(@intFromPtr(host.ptr), m.page)) return error.Unsupported;
    const total = std.mem.alignForward(usize, host.len, m.page);
    const segs = Segments.plan(total, m.limit, m.page) orelse return error.InvalidArgument;

    const bufs = try gpa.alloc(Buffer, segs.count);
    errdefer gpa.free(bufs);
    try m.wraps.ensureUnusedCapacity(m.gpa, segs.count);
    var made: usize = 0;
    errdefer for (bufs[0..made]) |b| mtl.release(b.handle);
    while (made < segs.count) : (made += 1) {
        const start = segs.start(made);
        const handle = mtl.bufferWrap(m.dev, host.ptr + start, segs.length(made, total)) orelse return error.Unsupported;
        bufs[made] = .{
            // The last segment is padded to a whole page; only what the caller mapped is data.
            .len = @min(segs.length(made, total), host.len - start),
            .host = @constCast(host.ptr) + start,
            .handle = handle,
            .host_off = start,
        };
    }
    for (bufs) |b| m.wraps.appendAssumeCapacity(b.handle.?);
    return bufs;
}

fn upload(ctx: *anyopaque, dst: Buffer, off: usize, src: []const u8) Error!void {
    if (off > dst.len or src.len > dst.len - off) return error.InvalidArgument;
    try self(ctx).waitIdle();
    @memcpy(dst.host.?[off..][0..src.len], src);
}

fn download(ctx: *anyopaque, src: Buffer, off: usize, dst: []u8) Error!void {
    if (off > src.len or dst.len > src.len - off) return error.InvalidArgument;
    try self(ctx).waitIdle();
    @memcpy(dst, src.host.?[off..][0..dst.len]);
}

fn supports(ctx: *anyopaque, op: *const Op) bool {
    _ = ctx;
    return encode.supports(op);
}

/// Encode the ops into one command buffer with one serial encoder and commit it; `sync` waits for it. The ops that come
/// before a bad one still run, as on the CPU.
fn submit(ctx: *anyopaque, ops: []const Op) Error!void {
    const m = self(ctx);
    if (ops.len == 0) return;
    // Buffers are untracked and a serial encoder orders only its own dispatches, so the previous step must be done.
    try m.waitIdle();
    const started = mtl.nowNs();
    const cmd = mtl.cmdBegin(m.queue, m.cx.concurrent) orelse return error.DeviceFailure;
    var enc: encode.Encoder = .{ .cx = &m.cx, .cmd = cmd };
    var failure: ?Error = null;
    for (ops) |*op| {
        encode.encode(&enc, op) catch |err| {
            failure = err;
            break;
        };
    }
    mtl.cmdCommit(cmd);
    m.pending = cmd;
    m.stats.submits += 1;
    m.stats.dispatches += enc.n_dispatches;
    m.stats.barriers += enc.n_barriers;
    m.stats.encode_ns += mtl.nowNs() - started;
    if (failure) |err| return err;
}

fn sync(ctx: *anyopaque) Error!void {
    return self(ctx).waitIdle();
}

fn deinit(ctx: *anyopaque) void {
    const m = self(ctx);
    m.waitIdle() catch {};
    for (m.wraps.items) |h| mtl.release(h);
    m.wraps.deinit(m.gpa);
    m.cx.cache.deinit(m.gpa);
    mtl.release(m.queue);
    mtl.release(m.dev);
    m.gpa.destroy(m);
}

// ---- tests -----------------------------------------------------------------------------------------------------

const testing = std.testing;

/// A backend for a test, or null (the test is skipped) on a machine without a GPU.
fn testBackend(opts: Options) !?Backend {
    return create(testing.allocator, opts) catch |err| switch (err) {
        error.Unsupported => null,
        else => err,
    };
}

/// Runs a kernel that reads `n` bytes at `src` and writes `dst[i] = src[i] * 3 + 1` as u32, on the GPU; checks the
/// GPU saw the same bytes as the CPU.
const copy_source =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\kernel void triple(device const uchar *src [[buffer(0)]], device uint *dst [[buffer(1)]],
    \\                   constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    \\    if (i < n) dst[i] = uint(src[i]) * 3u + 1u;
    \\}
;

fn gpuReads(be: Backend, src: Buffer, src_off: usize, n: usize) !void {
    const m = self(be.ctx);
    var text: mtl.ErrText = undefined;
    const lib = mtl.libraryCreate(m.dev, copy_source, &text) orelse {
        std.debug.print("{s}\n", .{std.mem.sliceTo(&text, 0)});
        return error.TestUnexpectedResult;
    };
    defer mtl.release(lib);
    const pso = mtl.pipelineCreate(m.dev, lib, "triple", &.{}, &text) orelse return error.TestUnexpectedResult;
    defer mtl.release(pso);
    const out = try be.alloc(n * 4, .activations);
    defer be.free(out);

    const cmd = mtl.cmdBegin(m.queue, false).?;
    defer mtl.release(cmd);
    mtl.setPipeline(cmd, pso);
    mtl.setBuffer(cmd, src.handle.?, src_off, 0);
    mtl.setBuffer(cmd, out.handle.?, 0, 1);
    const count: u32 = @intCast(n);
    mtl.setBytes(cmd, &count, @sizeOf(u32), 2);
    const width = mtl.pipelineMaxThreads(pso);
    mtl.dispatch(cmd, .{ .x = @intCast(std.math.divCeil(usize, n, width) catch unreachable) }, .{ .x = width });
    mtl.cmdCommit(cmd);
    try testing.expectEqual(@as(?c_int, null), mtl.cmdWait(cmd, &text));

    const got: [*]const u32 = @ptrCast(@alignCast(out.host.?));
    for (0..n) |i| try testing.expectEqual(@as(u32, src.host.?[src_off + i]) * 3 + 1, got[i]);
}

fn patternBytes(buf: []u8) void {
    for (buf, 0..) |*b, i| b.* = @truncate(i *% 131 +% (i >> 8) *% 7);
}

test "buffers round trip, are zero filled and bounds are enforced" {
    const be = try testBackend(.{}) orelse return error.SkipZigTest;
    defer be.deinit();
    const buf = try be.alloc(1000, .activations);
    defer be.free(buf);
    try testing.expect(std.mem.isAligned(@intFromPtr(buf.host.?), 64));
    for (buf.host.?[0..buf.len]) |b| try testing.expectEqual(@as(u8, 0), b);
    try be.upload(buf, 8, "hello");
    var out: [5]u8 = undefined;
    try be.download(buf, 8, &out);
    try testing.expectEqualStrings("hello", &out);
    try testing.expectError(error.InvalidArgument, be.upload(buf, 998, "abc"));
    try testing.expectError(error.InvalidArgument, be.download(buf, 1001, out[0..0]));
    const caps = be.caps();
    try testing.expect(caps.unified_memory and caps.wrap_host_ptr and caps.async_submit);
    try testing.expectEqual(backend.Kind.metal, be.kind());
    var name: [128]u8 = undefined;
    try testing.expect(deviceName(be, &name).?.len > 0);
}

test "the GPU reads what the CPU wrote into a buffer" {
    const be = try testBackend(.{}) orelse return error.SkipZigTest;
    defer be.deinit();
    const buf = try be.alloc(5000, .activations);
    defer be.free(buf);
    patternBytes(buf.host.?[0..buf.len]);
    try gpuReads(be, buf, 0, 5000);
    try gpuReads(be, buf, 36, 4000); // an offset into the buffer
}

test "oversized and empty requests are refused" {
    const be = try testBackend(.{ .max_buffer_bytes = 4 * 16384 }) orelse return error.SkipZigTest;
    defer be.deinit();
    try testing.expectError(error.OutOfMemory, be.alloc(5 * 16384, .weights));
    const zero = try be.alloc(0, .activations);
    be.free(zero);
    try testing.expectError(error.InvalidArgument, testBackend(.{ .max_buffer_bytes = 16384 }));
}

test "segments cover a mapping, overlap and hold every tensor up to the overlap" {
    const page = 16384;
    for ([_]usize{ 1, 4, 5, 9, 10, 31, 64 }) |pages| {
        for ([_]usize{ 4, 5, 8, 16, 100 }) |limit_pages| {
            const total = pages * page;
            const segs = Segments.plan(total, limit_pages * page, page).?;
            try testing.expect(segs.len <= limit_pages * page);
            // The segments tile the mapping: the last one ends at the end, none starts past the end.
            const last = segs.count - 1;
            try testing.expectEqual(total, segs.start(last) + segs.length(last, total));
            try testing.expect(segs.count == 1 or segs.start(last) < total);
            // Every byte range of at most the overlap lies wholly inside some segment.
            var a: usize = 0;
            while (a < total) : (a += 997) {
                const size = @min(segs.overlap(), total - a);
                var found = false;
                for (0..segs.count) |i| {
                    if (a >= segs.start(i) and a + size <= segs.start(i) + segs.length(i, total)) found = true;
                }
                try testing.expect(found);
            }
        }
    }
    try testing.expect(Segments.plan(0, 4 * page, page) == null);
    try testing.expect(Segments.plan(10 * page, 3 * page, page) == null);
    const one = Segments.plan(3 * page, 8 * page, page).?;
    try testing.expectEqual(@as(usize, 1), one.count);
}

test "wrapHost exposes page aligned memory without copying it" {
    const be = try testBackend(.{}) orelse return error.SkipZigTest;
    defer be.deinit();
    const len = 3 * 16384 + 100; // not a whole number of pages
    const mem = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), len);
    defer std.heap.page_allocator.free(mem);
    patternBytes(mem);

    const bufs = try be.wrapHost(testing.allocator, mem);
    defer testing.allocator.free(bufs);
    try testing.expectEqual(@as(usize, 1), bufs.len);
    try testing.expectEqual(@intFromPtr(mem.ptr), @intFromPtr(bufs[0].host.?));
    try testing.expectEqual(len, bufs[0].len);
    try testing.expectEqual(@as(usize, 0), bufs[0].host_off);
    try testing.expectEqual(@intFromPtr(mem.ptr), @intFromPtr(mtl.bufferContents(bufs[0].handle.?)));
    try gpuReads(be, bufs[0], 0, len);
    // A write on the CPU side is seen by the GPU: nothing was copied.
    mem[17] = 200;
    try gpuReads(be, bufs[0], 0, len);
}

test "a large mapping is wrapped in overlapping segments" {
    const page = 16384;
    const be = try testBackend(.{ .max_buffer_bytes = 4 * page }) orelse return error.SkipZigTest;
    defer be.deinit();
    const len = 9 * page + 5;
    const mem = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), len);
    defer std.heap.page_allocator.free(mem);
    patternBytes(mem);

    const bufs = try be.wrapHost(testing.allocator, mem);
    defer testing.allocator.free(bufs);
    try testing.expectEqual(@as(usize, 3), bufs.len); // [0,4) [3,7) [6,10) pages with a one page overlap
    for (bufs, 0..) |b, i| {
        try testing.expectEqual(i * 3 * page, b.host_off);
        try testing.expectEqual(@intFromPtr(mem.ptr) + b.host_off, @intFromPtr(b.host.?));
        // The output buffer of the check must fit the tiny limit too: read the two ends.
        try gpuReads(be, b, 0, 4096);
        try gpuReads(be, b, b.len - 4096, 4096);
    }
    try testing.expectEqual(len - 6 * page, bufs[2].len);
    // The caps tell the loader how large a tensor may be.
    try testing.expectEqual(4 * page, be.caps().max_buffer_bytes);
}

test "a read-only file mapping is wrapped without copying" {
    const be = try testBackend(.{}) orelse return error.SkipZigTest;
    defer be.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const len = 5 * 16384 + 123;
    const data = try testing.allocator.alloc(u8, len);
    defer testing.allocator.free(data);
    patternBytes(data);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "weights.bin", .data = data });

    const file = try tmp.dir.openFile(testing.io, "weights.bin", .{});
    defer file.close(testing.io);
    var map = try std.Io.File.MemoryMap.create(testing.io, file, .{ .len = len, .protection = .{ .read = true }, .populate = false });
    defer map.destroy(testing.io);

    const bufs = try be.wrapHost(testing.allocator, map.memory);
    defer testing.allocator.free(bufs);
    try testing.expectEqual(@intFromPtr(map.memory.ptr), @intFromPtr(bufs[0].host.?));
    try testing.expectEqual(@intFromPtr(map.memory.ptr), @intFromPtr(mtl.bufferContents(bufs[0].handle.?)));
    try testing.expectEqualSlices(u8, data, bufs[0].host.?[0..len]);
    try gpuReads(be, bufs[0], 0, len);
    try gpuReads(be, bufs[0], 4096 + 8, 3 * 16384);
}

test "submit takes an empty list, sync returns at once and ops of other kinds are not supported yet" {
    const be = try testBackend(.{}) orelse return error.SkipZigTest;
    defer be.deinit();
    try be.submit(&.{});
    try be.sync();
    const buf = try be.alloc(64, .activations);
    defer be.free(buf);
    const t = backend.Tensor.init(&buf, 0, .f32, &.{4});
    try testing.expect(be.supports(&.{ .add = .{ .out = t, .a = t, .b = t } }));
    // A tensor in memory that is not Metal's cannot be used by the GPU.
    var host: [64]u8 align(16) = undefined;
    const foreign: Buffer = .{ .host = &host, .len = host.len };
    const f = backend.Tensor.init(&foreign, 0, .f32, &.{4});
    try testing.expect(!be.supports(&.{ .add = .{ .out = f, .a = t, .b = t } }));
}

test {
    _ = @import("params.zig");
    _ = @import("pipelines.zig");
    _ = @import("ops/rope_table.zig");
    _ = @import("hazards.zig");
}
