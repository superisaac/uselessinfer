//! GGUF v2/v3 reader. The file is mapped read-only; metadata strings, arrays and tensor data are
//! zero-copy slices of the mapping. GGUF files are untrusted input: every count, length and
//! offset is checked against the file size, and malformed input yields an error, never a panic.
const std = @import("std");
const Allocator = std.mem.Allocator;
const GgmlType = @import("../core/dtype.zig").GgmlType;

pub const Error = error{
    BadMagic,
    /// Big-endian files are not supported.
    BigEndian,
    UnsupportedVersion,
    /// A length or offset points past the end of the file.
    Truncated,
    Malformed,
    DuplicateName,
    /// A count above the reader's limits.
    TooMany,
    /// Valid GGUF using a feature we do not read (arrays of arrays).
    Unsupported,
    OutOfMemory,
};

pub const max_kv = 1 << 20;
pub const max_tensors = 1 << 20;
pub const max_key_len = 1 << 16;
pub const max_alignment = 1 << 20;

/// Smallest possible encodings, used to reject absurd counts before allocating.
const min_kv_bytes = 8 + 4 + 1;
const min_tensor_bytes = 8 + 4 + 8 + 4 + 8;

pub const ValueType = enum(u32) {
    u8 = 0,
    i8 = 1,
    u16 = 2,
    i16 = 3,
    u32 = 4,
    i32 = 5,
    f32 = 6,
    bool = 7,
    string = 8,
    array = 9,
    u64 = 10,
    i64 = 11,
    f64 = 12,

    /// Encoded size of fixed-size types.
    pub fn size(t: ValueType) ?usize {
        return switch (t) {
            .u8, .i8, .bool => 1,
            .u16, .i16 => 2,
            .u32, .i32, .f32 => 4,
            .u64, .i64, .f64 => 8,
            .string, .array => null,
        };
    }
};

pub const Value = union(ValueType) {
    u8: u8,
    i8: i8,
    u16: u16,
    i16: i16,
    u32: u32,
    i32: i32,
    f32: f32,
    bool: bool,
    string: []const u8,
    array: Array,
    u64: u64,
    i64: i64,
    f64: f64,
};

/// An array of fixed-size scalars or strings. Large arrays (the vocabulary) are never expanded.
pub const Array = struct {
    elem: ValueType,
    len: u64,
    /// Raw elements: little-endian scalars, or (u64 length, bytes) pairs for strings.
    data: []const u8,

    pub fn get(a: Array, comptime T: type, i: usize) T {
        std.debug.assert(i < a.len and a.elem.size() == @sizeOf(T));
        const bytes = a.data[i * @sizeOf(T) ..][0..@sizeOf(T)];
        return switch (@typeInfo(T)) {
            .int => std.mem.readInt(T, bytes, .little),
            .float => @bitCast(std.mem.readInt(std.meta.Int(.unsigned, @bitSizeOf(T)), bytes, .little)),
            .bool => bytes[0] != 0,
            else => @compileError("unsupported array element type"),
        };
    }

    pub fn strings(a: Array) StringIterator {
        std.debug.assert(a.elem == .string);
        return .{ .data = a.data };
    }
};

pub const StringIterator = struct {
    data: []const u8,
    pos: usize = 0,

    pub fn next(it: *StringIterator) ?[]const u8 {
        if (it.pos >= it.data.len) return null;
        const n: usize = @intCast(std.mem.readInt(u64, it.data[it.pos..][0..8], .little));
        it.pos += 8;
        const s = it.data[it.pos..][0..n];
        it.pos += n;
        return s;
    }
};

pub const Entry = struct { key: []const u8, value: Value };

pub const TensorInfo = struct {
    name: []const u8,
    type: GgmlType,
    n_dims: u8,
    /// Element counts, ne[0] innermost; unused trailing dimensions are 1.
    ne: [4]u64,
    /// Byte offset from the start of the data region, as stored in the file.
    offset: u64,
    /// Size in bytes; 0 when the type's layout is unknown to this reader.
    nbytes: u64,
};

pub const File = struct {
    gpa: Allocator,
    /// The whole file; `kv` strings/arrays and tensor data point into it.
    bytes: []const u8,
    map: ?std.Io.File.MemoryMap = null,
    version: u32,
    alignment: u32,
    /// Offset of the tensor data region from the start of the file.
    data_offset: u64,
    kv: []Entry,
    tensors: []TensorInfo,
    kv_index: std.StringHashMapUnmanaged(u32),
    tensor_index: std.StringHashMapUnmanaged(u32),

    /// Memory-map `path` read-only and parse it.
    pub fn open(gpa: Allocator, io: std.Io, path: []const u8) !File {
        const file = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);
        const len = try file.length(io);
        if (len < 24) return error.Truncated;
        var map = try std.Io.File.MemoryMap.create(io, file, .{
            .len = std.math.cast(usize, len) orelse return error.Truncated,
            .protection = .{ .read = true },
            .populate = false,
        });
        errdefer map.destroy(io);
        var f = try parse(gpa, map.memory);
        f.map = map;
        return f;
    }

    /// Parse an in-memory file; `bytes` must outlive the result.
    pub fn parse(gpa: Allocator, bytes: []const u8) Error!File {
        var c: Cursor = .{ .bytes = bytes };
        if (!std.mem.eql(u8, try c.take(4), "GGUF")) return error.BadMagic;
        const version = try c.int(u32);
        if (version != 2 and version != 3) {
            return if (@byteSwap(version) == 2 or @byteSwap(version) == 3) error.BigEndian else error.UnsupportedVersion;
        }
        const n_tensors = try c.int(u64);
        const n_kv = try c.int(u64);
        if (n_kv > max_kv or n_tensors > max_tensors) return error.TooMany;
        if (n_kv > c.remaining() / min_kv_bytes) return error.Truncated;

        const kv = try gpa.alloc(Entry, @intCast(n_kv));
        errdefer gpa.free(kv);
        var kv_index: std.StringHashMapUnmanaged(u32) = .empty;
        errdefer kv_index.deinit(gpa);
        try kv_index.ensureTotalCapacity(gpa, @intCast(n_kv));
        for (kv, 0..) |*e, i| {
            const key = try c.string();
            if (key.len > max_key_len) return error.Malformed;
            const vt = std.enums.fromInt(ValueType, try c.int(u32)) orelse return error.Malformed;
            e.* = .{ .key = key, .value = try readValue(&c, vt) };
            const slot = kv_index.getOrPutAssumeCapacity(key);
            if (slot.found_existing) return error.DuplicateName;
            slot.value_ptr.* = @intCast(i);
        }

        var alignment: u32 = 32;
        if (kv_index.get("general.alignment")) |i| switch (kv[i].value) {
            .u32 => |a| alignment = a,
            else => return error.Malformed,
        };
        if (alignment == 0 or alignment > max_alignment or !std.math.isPowerOfTwo(alignment)) return error.Malformed;

        if (n_tensors > c.remaining() / min_tensor_bytes) return error.Truncated;
        const tensors = try gpa.alloc(TensorInfo, @intCast(n_tensors));
        errdefer gpa.free(tensors);
        var tensor_index: std.StringHashMapUnmanaged(u32) = .empty;
        errdefer tensor_index.deinit(gpa);
        try tensor_index.ensureTotalCapacity(gpa, @intCast(n_tensors));
        for (tensors, 0..) |*t, i| {
            t.* = try readTensorInfo(&c);
            const slot = tensor_index.getOrPutAssumeCapacity(t.name);
            if (slot.found_existing) return error.DuplicateName;
            slot.value_ptr.* = @intCast(i);
        }

        var data_offset = std.mem.alignForward(u64, c.pos, alignment);
        if (data_offset > bytes.len) {
            // llama.cpp's vocabulary-only files have no tensors and end right after the metadata,
            // without the alignment padding.
            if (n_tensors != 0) return error.Truncated;
            data_offset = bytes.len;
        }
        const data_len = bytes.len - data_offset;
        for (tensors) |t| {
            if (t.offset % alignment != 0) return error.Malformed;
            if (t.offset > data_len or t.nbytes > data_len - t.offset) return error.Truncated;
        }
        return .{
            .gpa = gpa,
            .bytes = bytes,
            .version = version,
            .alignment = alignment,
            .data_offset = data_offset,
            .kv = kv,
            .tensors = tensors,
            .kv_index = kv_index,
            .tensor_index = tensor_index,
        };
    }

    pub fn close(f: *File, io: std.Io) void {
        f.gpa.free(f.kv);
        f.gpa.free(f.tensors);
        f.kv_index.deinit(f.gpa);
        f.tensor_index.deinit(f.gpa);
        if (f.map) |*m| m.destroy(io);
        f.* = undefined;
    }

    /// The page-aligned mapping when the file was opened with `open` (what `Backend.wrapHost` takes).
    pub fn hostMemory(f: *const File) ?[]align(std.heap.page_size_min) const u8 {
        return if (f.map) |m| m.memory else null;
    }

    pub fn get(f: *const File, key: []const u8) ?Value {
        const i = f.kv_index.get(key) orelse return null;
        return f.kv[i].value;
    }

    /// Any integer value that fits in `T`.
    pub fn getInt(f: *const File, comptime T: type, key: []const u8) ?T {
        return switch (f.get(key) orelse return null) {
            inline .u8, .i8, .u16, .i16, .u32, .i32, .u64, .i64 => |x| std.math.cast(T, x),
            else => null,
        };
    }

    /// A float, or an integer converted to float.
    pub fn getFloat(f: *const File, key: []const u8) ?f32 {
        return switch (f.get(key) orelse return null) {
            .f32 => |x| x,
            .f64 => |x| @floatCast(x),
            inline .u8, .i8, .u16, .i16, .u32, .i32, .u64, .i64 => |x| @floatFromInt(x),
            else => null,
        };
    }

    pub fn getBool(f: *const File, key: []const u8) ?bool {
        return switch (f.get(key) orelse return null) {
            .bool => |x| x,
            else => null,
        };
    }

    pub fn getString(f: *const File, key: []const u8) ?[]const u8 {
        return switch (f.get(key) orelse return null) {
            .string => |x| x,
            else => null,
        };
    }

    pub fn getArray(f: *const File, key: []const u8) ?Array {
        return switch (f.get(key) orelse return null) {
            .array => |x| x,
            else => null,
        };
    }

    pub fn tensor(f: *const File, name: []const u8) ?*const TensorInfo {
        const i = f.tensor_index.get(name) orelse return null;
        return &f.tensors[i];
    }

    /// The raw bytes of a tensor (empty for types whose size is unknown).
    pub fn tensorBytes(f: *const File, t: *const TensorInfo) []const u8 {
        return f.bytes[@intCast(f.data_offset + t.offset)..][0..@intCast(t.nbytes)];
    }

    /// Absolute offset of a tensor's data from the start of the file.
    pub fn tensorFileOffset(f: *const File, t: *const TensorInfo) u64 {
        return f.data_offset + t.offset;
    }
};

const Cursor = struct {
    bytes: []const u8,
    pos: usize = 0,

    fn remaining(c: Cursor) usize {
        return c.bytes.len - c.pos;
    }

    fn take(c: *Cursor, n: usize) Error![]const u8 {
        if (n > c.remaining()) return error.Truncated;
        defer c.pos += n;
        return c.bytes[c.pos..][0..n];
    }

    fn int(c: *Cursor, comptime T: type) Error!T {
        const s = try c.take(@sizeOf(T));
        return std.mem.readInt(T, s[0..@sizeOf(T)], .little);
    }

    fn string(c: *Cursor) Error![]const u8 {
        const n = try c.int(u64);
        if (n > c.remaining()) return error.Truncated;
        return c.take(@intCast(n));
    }
};

fn readValue(c: *Cursor, vt: ValueType) Error!Value {
    return switch (vt) {
        .u8 => .{ .u8 = try c.int(u8) },
        .i8 => .{ .i8 = try c.int(i8) },
        .u16 => .{ .u16 = try c.int(u16) },
        .i16 => .{ .i16 = try c.int(i16) },
        .u32 => .{ .u32 = try c.int(u32) },
        .i32 => .{ .i32 = try c.int(i32) },
        .u64 => .{ .u64 = try c.int(u64) },
        .i64 => .{ .i64 = try c.int(i64) },
        .f32 => .{ .f32 = @bitCast(try c.int(u32)) },
        .f64 => .{ .f64 = @bitCast(try c.int(u64)) },
        .bool => switch (try c.int(u8)) {
            0 => .{ .bool = false },
            1 => .{ .bool = true },
            else => error.Malformed,
        },
        .string => .{ .string = try c.string() },
        .array => .{ .array = try readArray(c) },
    };
}

fn readArray(c: *Cursor) Error!Array {
    const elem = std.enums.fromInt(ValueType, try c.int(u32)) orelse return error.Malformed;
    if (elem == .array) return error.Unsupported;
    const len = try c.int(u64);
    const start = c.pos;
    if (elem.size()) |size| {
        const total = std.math.mul(u64, len, size) catch return error.Truncated;
        _ = try c.take(std.math.cast(usize, total) orelse return error.Truncated);
    } else {
        if (len > c.remaining() / 8) return error.Truncated;
        for (0..@intCast(len)) |_| _ = try c.string();
    }
    return .{ .elem = elem, .len = len, .data = c.bytes[start..c.pos] };
}

fn readTensorInfo(c: *Cursor) Error!TensorInfo {
    const name = try c.string();
    if (name.len > max_key_len) return error.Malformed;
    const n_dims = try c.int(u32);
    if (n_dims == 0 or n_dims > 4) return error.Malformed;
    var ne: [4]u64 = .{ 1, 1, 1, 1 };
    for (ne[0..n_dims]) |*d| {
        d.* = try c.int(u64);
        if (d.* == 0) return error.Malformed;
    }
    const ty: GgmlType = @enumFromInt(try c.int(u32));
    const offset = try c.int(u64);

    var nbytes: u64 = 0;
    if (ty.layout()) |l| {
        if (ne[0] % l.elems != 0) return error.Malformed;
        nbytes = std.math.mul(u64, ne[0] / l.elems, l.bytes) catch return error.Malformed;
        for (ne[1..]) |d| nbytes = std.math.mul(u64, nbytes, d) catch return error.Malformed;
    }
    return .{ .name = name, .type = ty, .n_dims = @intCast(n_dims), .ne = ne, .offset = offset, .nbytes = nbytes };
}
