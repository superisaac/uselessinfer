//! The shader library and the compute pipelines made from it. The library is compiled when the first pipeline is asked
//! for; a pipeline is a kernel plus the values of its function constants, made once and kept.
const std = @import("std");
const Allocator = std.mem.Allocator;
const backend = @import("../backend.zig");
const mtl = @import("mtl.zig");
const source = @import("source.zig");
const params = @import("params.zig");
const DType = @import("../../core/dtype.zig").DType;

pub const Pipeline = struct {
    pso: mtl.Object,
    /// The most threads a threadgroup of this kernel may have.
    max_threads: u32,
};

pub const Cache = struct {
    dev: mtl.Object,
    /// Null until the first `get`.
    lib: ?mtl.Object = null,
    entries: std.ArrayList(Entry) = .empty,

    /// Function constants one kernel may be specialized by.
    pub const max_consts = 8;

    const Entry = struct {
        kernel: [:0]const u8,
        consts: [max_consts]params.Const,
        n_consts: u8,
        pipe: Pipeline,
    };

    pub fn init(dev: mtl.Object) Cache {
        return .{ .dev = dev };
    }

    pub fn deinit(c: *Cache, gpa: Allocator) void {
        for (c.entries.items) |e| mtl.release(e.pipe.pso);
        c.entries.deinit(gpa);
        mtl.release(c.lib);
        c.* = undefined;
    }

    /// The pipeline of `kernel` with its function constants set to `consts` (constant i gets `consts[i]`).
    pub fn get(c: *Cache, gpa: Allocator, kernel: [:0]const u8, consts: []const params.Const) backend.Error!Pipeline {
        std.debug.assert(consts.len <= max_consts);
        for (c.entries.items) |e| {
            if (e.n_consts == consts.len and std.mem.eql(u8, e.kernel, kernel) and std.mem.eql(u8, std.mem.sliceAsBytes(e.consts[0..e.n_consts]), std.mem.sliceAsBytes(consts))) return e.pipe;
        }
        const lib = c.lib orelse try c.compile(source.text);
        var text: mtl.ErrText = undefined;
        const pso = mtl.pipelineCreate(c.dev, lib, kernel, consts, &text) orelse {
            std.log.err("metal: cannot make the pipeline of '{s}': {s}", .{ kernel, std.mem.sliceTo(&text, 0) });
            return error.DeviceFailure;
        };
        errdefer mtl.release(pso);
        var entry: Entry = .{
            .kernel = kernel,
            .consts = undefined,
            .n_consts = @intCast(consts.len),
            .pipe = .{ .pso = pso, .max_threads = mtl.pipelineMaxThreads(pso) },
        };
        @memcpy(entry.consts[0..consts.len], consts);
        c.entries.append(gpa, entry) catch return error.OutOfMemory;
        return entry.pipe;
    }

    /// Compile `text` as the library of this cache.
    fn compile(c: *Cache, text: []const u8) backend.Error!mtl.Object {
        var err: mtl.ErrText = undefined;
        const lib = mtl.libraryCreate(c.dev, text, &err) orelse {
            std.log.err("metal: the shader library does not compile: {s}", .{std.mem.sliceTo(&err, 0)});
            return error.DeviceFailure;
        };
        c.lib = lib;
        return lib;
    }
};

// ---- tests -----------------------------------------------------------------------------------------------------

const testing = std.testing;

fn testDevice() ?mtl.Object {
    return mtl.deviceCreate();
}

test "the shader library compiles and every kernel has a pipeline" {
    const dev = testDevice() orelse return error.SkipZigTest;
    defer mtl.release(dev);
    var cache = Cache.init(dev);
    defer cache.deinit(testing.allocator);
    for ([_][:0]const u8{ "act_mul", "add", "rmsnorm" }) |name| {
        const p = try cache.get(testing.allocator, name, &.{});
        try testing.expect(p.max_threads >= 256);
    }
    for ([_]DType{ .f32, .f16, .bf16, .q8_0, .q4_0, .q4_k, .q5_k, .q6_k }) |dt| {
        const p = try cache.get(testing.allocator, "get_rows", &.{params.fc(.dtype, @intFromEnum(dt))});
        try testing.expect(p.max_threads >= 256);
        // The matrix kernel runs 128 threads per threadgroup (4 simdgroups) for every weight type.
        const mm = try cache.get(testing.allocator, "mul_mm", &.{params.fc(.dtype, @intFromEnum(dt))});
        try testing.expect(mm.max_threads >= 128);
    }
    // The same request gives the same pipeline, not a new one.
    const n = cache.entries.items.len;
    const again = try cache.get(testing.allocator, "act_mul", &.{});
    try testing.expectEqual(cache.entries.items[0].pipe.pso, again.pso);
    try testing.expectEqual(n, cache.entries.items.len);
}

test "parameter structs have the same layout in Zig and in the shaders" {
    const dev = testDevice() orelse return error.SkipZigTest;
    defer mtl.release(dev);
    const queue = mtl.queueCreate(dev).?;
    defer mtl.release(queue);
    var err: mtl.ErrText = undefined;
    const lib = mtl.libraryCreate(dev, source.text_with_echo, &err) orelse {
        std.debug.print("{s}\n", .{std.mem.sliceTo(&err, 0)});
        return error.TestUnexpectedResult;
    };
    defer mtl.release(lib);
    const out = mtl.bufferCreate(dev, 4096).?;
    defer mtl.release(out);
    const words: [*]const u32 = @ptrCast(@alignCast(mtl.bufferContents(out)));

    inline for (params.types, params.echo_names) |T, name| {
        // Every field gets its index plus one (as the bits of an integer or of a float, alternating).
        var value: T = undefined;
        const fields = @typeInfo(T).@"struct".fields;
        const bytes = std.mem.asBytes(&value);
        @memset(bytes, 0);
        inline for (fields, 0..) |f, i| {
            switch (@typeInfo(f.type)) {
                .array => |a| for (0..a.len) |k| {
                    @field(value, f.name)[k] = if (a.child == f32) @as(f32, @floatFromInt(i * 100 + k + 1)) else @intCast(i * 100 + k + 1);
                },
                else => @field(value, f.name) = if (f.type == f32) @as(f32, @floatFromInt(i + 1)) else @intCast(i + 1),
            }
        }
        const pso = mtl.pipelineCreate(dev, lib, name, &.{}, &err) orelse return error.TestUnexpectedResult;
        defer mtl.release(pso);
        const cmd = mtl.cmdBegin(queue, false).?;
        defer mtl.release(cmd);
        mtl.setPipeline(cmd, pso);
        mtl.setBytes(cmd, &value, @sizeOf(T), 0);
        mtl.setBuffer(cmd, out, 0, 1);
        mtl.dispatch(cmd, .{ .x = 1 }, .{ .x = 1 });
        mtl.cmdCommit(cmd);
        try testing.expectEqual(@as(?c_int, null), mtl.cmdWait(cmd, &err));

        try testing.expectEqual(@as(u32, @sizeOf(T)), words[0]);
        var k: usize = 1;
        inline for (fields) |f| {
            switch (@typeInfo(f.type)) {
                .array => |a| for (0..a.len) |j| {
                    try testing.expectEqual(@as(u32, @bitCast(@field(value, f.name)[j])), words[k]);
                    k += 1;
                },
                else => {
                    try testing.expectEqual(@as(u32, @bitCast(@field(value, f.name))), words[k]);
                    k += 1;
                },
            }
        }
    }
}
