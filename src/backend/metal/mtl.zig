//! The Zig view of shim.m: its C functions, declared here (no translate-c), and thin typed wrappers. An `Object` is
//! an Objective-C object that carries one reference; `release` gives that reference back. Only a build with -Dmetal
//! compiles shim.m, so only that build may import this file.
const std = @import("std");
const params = @import("params.zig");

pub const Object = *anyopaque;

/// Room for the text of a Metal error (compiler diagnostics can be long; longer ones are cut).
pub const ErrText = [1024]u8;

const c = struct {
    extern fn mtl_device_create() ?Object;
    extern fn mtl_release(obj: ?Object) void;
    extern fn mtl_device_max_buffer_length(dev: Object) usize;
    extern fn mtl_page_size() usize;
    extern fn mtl_device_supports_apple(dev: Object, family: c_int) c_int;
    extern fn mtl_device_name(dev: Object, out: [*]u8, n: usize) void;
    extern fn mtl_queue_create(dev: Object) ?Object;
    extern fn mtl_buffer_create(dev: Object, bytes: usize) ?Object;
    extern fn mtl_buffer_wrap(dev: Object, ptr: ?*anyopaque, bytes: usize) ?Object;
    extern fn mtl_buffer_contents(buf: Object) ?*anyopaque;
    extern fn mtl_buffer_length(buf: Object) usize;
    extern fn mtl_library_create(dev: Object, src: [*]const u8, len: usize, err: [*]u8, err_len: usize) ?Object;
    extern fn mtl_pipeline_create(dev: Object, library: Object, name: [*:0]const u8, consts: ?[*]const i32, n_consts: usize, err: [*]u8, err_len: usize) ?Object;
    extern fn mtl_pipeline_max_threads(pso: Object) usize;
    extern fn mtl_pipeline_thread_width(pso: Object) usize;
    extern fn mtl_cmd_begin(queue: Object, concurrent: c_int) ?Object;
    extern fn mtl_cmd_barrier(cmd: Object) void;
    extern fn mtl_cmd_set_pipeline(cmd: Object, pso: Object) void;
    extern fn mtl_cmd_set_buffer(cmd: Object, buf: Object, offset: usize, index: u32) void;
    extern fn mtl_cmd_set_bytes(cmd: Object, p: *const anyopaque, n: usize, index: u32) void;
    extern fn mtl_cmd_set_threadgroup_memory(cmd: Object, bytes: usize, index: u32) void;
    extern fn mtl_cmd_dispatch(cmd: Object, gx: u32, gy: u32, gz: u32, tx: u32, ty: u32, tz: u32) void;
    extern fn mtl_cmd_commit(cmd: Object) void;
    extern fn mtl_cmd_wait(cmd: Object, err: [*]u8, err_len: usize) c_int;
    extern fn mtl_cmd_gpu_seconds(cmd: Object) f64;
    extern fn mtl_now_ns() u64;
};

pub const Size3 = struct { x: u32, y: u32 = 1, z: u32 = 1 };

/// The system's default GPU, or null on a machine without one.
pub fn deviceCreate() ?Object {
    return c.mtl_device_create();
}

pub fn release(o: ?Object) void {
    c.mtl_release(o);
}

pub fn maxBufferLength(dev: Object) usize {
    return c.mtl_device_max_buffer_length(dev);
}

/// The virtual memory page size (16 KiB on Apple silicon): the alignment `bufferWrap` needs.
pub fn pageSize() usize {
    return c.mtl_page_size();
}

/// The newest Apple GPU family (7 = M1, 8 = M2, 9 = M3 and later) the device belongs to; 0 if older than M1.
pub fn appleFamily(dev: Object) u32 {
    var family: u32 = 9;
    while (family >= 7) : (family -= 1) {
        if (c.mtl_device_supports_apple(dev, @intCast(family)) != 0) return family;
    }
    return 0;
}

pub fn deviceName(dev: Object, out: []u8) []const u8 {
    if (out.len == 0) return out;
    c.mtl_device_name(dev, out.ptr, out.len);
    return std.mem.sliceTo(out, 0);
}

pub fn queueCreate(dev: Object) ?Object {
    return c.mtl_queue_create(dev);
}

/// A zero-filled shared-storage buffer of `bytes` (at least one).
pub fn bufferCreate(dev: Object, bytes: usize) ?Object {
    return c.mtl_buffer_create(dev, @max(bytes, 1));
}

/// A buffer over existing memory, without copying. `ptr` must be page aligned and `bytes` a multiple of the page
/// size; the memory must stay mapped for as long as the buffer is in use.
pub fn bufferWrap(dev: Object, ptr: [*]const u8, bytes: usize) ?Object {
    return c.mtl_buffer_wrap(dev, @constCast(ptr), bytes);
}

pub fn bufferContents(buf: Object) [*]u8 {
    return @ptrCast(c.mtl_buffer_contents(buf).?);
}

pub fn bufferLength(buf: Object) usize {
    return c.mtl_buffer_length(buf);
}

/// Compile Metal Shading Language source; on failure null, with the compiler's message in `err`.
pub fn libraryCreate(dev: Object, src: []const u8, err: *ErrText) ?Object {
    err[0] = 0;
    return c.mtl_library_create(dev, src.ptr, src.len, err, err.len);
}

/// The kernel `name` of `library`, specialized by int32 function constants.
pub fn pipelineCreate(dev: Object, library: Object, name: [:0]const u8, consts: []const params.Const, err: *ErrText) ?Object {
    err[0] = 0;
    return c.mtl_pipeline_create(dev, library, name, if (consts.len == 0) null else @ptrCast(consts.ptr), consts.len, err, err.len);
}

pub fn pipelineMaxThreads(pso: Object) u32 {
    return @intCast(c.mtl_pipeline_max_threads(pso));
}

/// The SIMD width of the pipeline's kernel (32 on Apple GPUs).
pub fn pipelineThreadWidth(pso: Object) u32 {
    return @intCast(c.mtl_pipeline_thread_width(pso));
}

/// Start a command buffer with one compute encoder: serial (each dispatch sees the writes of the ones before it), or
/// concurrent (only `barrier` orders them).
pub fn cmdBegin(queue: Object, concurrent: bool) ?Object {
    return c.mtl_cmd_begin(queue, @intFromBool(concurrent));
}

/// What was dispatched before finishes, and its writes are visible, before anything dispatched after starts.
pub fn barrier(cmd: Object) void {
    c.mtl_cmd_barrier(cmd);
}

pub fn setPipeline(cmd: Object, pso: Object) void {
    c.mtl_cmd_set_pipeline(cmd, pso);
}

pub fn setBuffer(cmd: Object, buf: Object, offset: usize, index: u32) void {
    c.mtl_cmd_set_buffer(cmd, buf, offset, index);
}

/// Pass a small value (at most 4 KiB) by value as kernel argument `index`.
pub fn setBytes(cmd: Object, p: *const anyopaque, n: usize, index: u32) void {
    c.mtl_cmd_set_bytes(cmd, p, n, index);
}

pub fn setThreadgroupMemory(cmd: Object, bytes: usize, index: u32) void {
    c.mtl_cmd_set_threadgroup_memory(cmd, bytes, index);
}

pub fn dispatch(cmd: Object, groups: Size3, threads: Size3) void {
    c.mtl_cmd_dispatch(cmd, groups.x, groups.y, groups.z, threads.x, threads.y, threads.z);
}

pub fn cmdCommit(cmd: Object) void {
    c.mtl_cmd_commit(cmd);
}

/// Wait for a committed command buffer; null when it completed, else Metal's status (with `err` set if it gave a
/// reason).
pub fn cmdWait(cmd: Object, err: *ErrText) ?c_int {
    err[0] = 0;
    const status = c.mtl_cmd_wait(cmd, err, err.len);
    return if (status == 0) null else status;
}

/// Seconds the GPU spent on a completed command buffer.
pub fn cmdGpuSeconds(cmd: Object) f64 {
    return c.mtl_cmd_gpu_seconds(cmd);
}

/// A monotonic clock, in nanoseconds.
pub fn nowNs() u64 {
    return c.mtl_now_ns();
}
