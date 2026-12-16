//! Minimal GGUF v3 writer for test fixtures and tools (not used on the inference path).
const std = @import("std");
const Allocator = std.mem.Allocator;
const GgmlType = @import("../core/dtype.zig").GgmlType;
const ValueType = @import("file.zig").ValueType;

pub const Writer = struct {
    gpa: Allocator,
    alignment: u32,
    kv: std.ArrayList(u8) = .empty,
    infos: std.ArrayList(u8) = .empty,
    data: std.ArrayList(u8) = .empty,
    n_kv: u64 = 0,
    n_tensors: u64 = 0,

    pub fn init(gpa: Allocator, alignment: u32) !Writer {
        var w: Writer = .{ .gpa = gpa, .alignment = alignment };
        if (alignment != 32) try w.addU32("general.alignment", alignment);
        return w;
    }

    pub fn deinit(w: *Writer) void {
        w.kv.deinit(w.gpa);
        w.infos.deinit(w.gpa);
        w.data.deinit(w.gpa);
    }

    fn putInt(list: *std.ArrayList(u8), gpa: Allocator, comptime T: type, v: T) !void {
        var b: [@sizeOf(T)]u8 = undefined;
        std.mem.writeInt(T, &b, v, .little);
        try list.appendSlice(gpa, &b);
    }

    fn putString(list: *std.ArrayList(u8), gpa: Allocator, s: []const u8) !void {
        try putInt(list, gpa, u64, s.len);
        try list.appendSlice(gpa, s);
    }

    fn begin(w: *Writer, key: []const u8, vt: ValueType) !void {
        try putString(&w.kv, w.gpa, key);
        try putInt(&w.kv, w.gpa, u32, @intFromEnum(vt));
        w.n_kv += 1;
    }

    /// A value with an arbitrary type id and payload, for building malformed files in tests.
    pub fn addRaw(w: *Writer, key: []const u8, type_id: u32, payload: []const u8) !void {
        try putString(&w.kv, w.gpa, key);
        try putInt(&w.kv, w.gpa, u32, type_id);
        try w.kv.appendSlice(w.gpa, payload);
        w.n_kv += 1;
    }

    pub fn addU32(w: *Writer, key: []const u8, v: u32) !void {
        try w.begin(key, .u32);
        try putInt(&w.kv, w.gpa, u32, v);
    }

    pub fn addI64(w: *Writer, key: []const u8, v: i64) !void {
        try w.begin(key, .i64);
        try putInt(&w.kv, w.gpa, i64, v);
    }

    pub fn addF32(w: *Writer, key: []const u8, v: f32) !void {
        try w.begin(key, .f32);
        try putInt(&w.kv, w.gpa, u32, @bitCast(v));
    }

    pub fn addBool(w: *Writer, key: []const u8, v: bool) !void {
        try w.begin(key, .bool);
        try putInt(&w.kv, w.gpa, u8, @intFromBool(v));
    }

    pub fn addString(w: *Writer, key: []const u8, v: []const u8) !void {
        try w.begin(key, .string);
        try putString(&w.kv, w.gpa, v);
    }

    pub fn addStringArray(w: *Writer, key: []const u8, items: []const []const u8) !void {
        try w.begin(key, .array);
        try putInt(&w.kv, w.gpa, u32, @intFromEnum(ValueType.string));
        try putInt(&w.kv, w.gpa, u64, items.len);
        for (items) |s| try putString(&w.kv, w.gpa, s);
    }

    pub fn addI32Array(w: *Writer, key: []const u8, items: []const i32) !void {
        try w.begin(key, .array);
        try putInt(&w.kv, w.gpa, u32, @intFromEnum(ValueType.i32));
        try putInt(&w.kv, w.gpa, u64, items.len);
        for (items) |v| try putInt(&w.kv, w.gpa, i32, v);
    }

    pub fn addF32Array(w: *Writer, key: []const u8, items: []const f32) !void {
        try w.begin(key, .array);
        try putInt(&w.kv, w.gpa, u32, @intFromEnum(ValueType.f32));
        try putInt(&w.kv, w.gpa, u64, items.len);
        for (items) |v| try putInt(&w.kv, w.gpa, u32, @bitCast(v));
    }

    /// Add a tensor; `bytes` is copied and must already be encoded in `ty`.
    pub fn addTensor(w: *Writer, name: []const u8, ty: GgmlType, ne: []const u64, bytes: []const u8) !void {
        const offset = std.mem.alignForward(usize, w.data.items.len, w.alignment);
        try w.data.appendNTimes(w.gpa, 0, offset - w.data.items.len);
        try w.data.appendSlice(w.gpa, bytes);
        try putString(&w.infos, w.gpa, name);
        try putInt(&w.infos, w.gpa, u32, @intCast(ne.len));
        for (ne) |d| try putInt(&w.infos, w.gpa, u64, d);
        try putInt(&w.infos, w.gpa, u32, @intFromEnum(ty));
        try putInt(&w.infos, w.gpa, u64, offset);
        w.n_tensors += 1;
    }

    /// The complete file; the caller owns the returned memory.
    pub fn finish(w: *Writer) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(w.gpa);
        try out.appendSlice(w.gpa, "GGUF");
        try putInt(&out, w.gpa, u32, 3);
        try putInt(&out, w.gpa, u64, w.n_tensors);
        try putInt(&out, w.gpa, u64, w.n_kv);
        try out.appendSlice(w.gpa, w.kv.items);
        try out.appendSlice(w.gpa, w.infos.items);
        try out.appendNTimes(w.gpa, 0, std.mem.alignForward(usize, out.items.len, w.alignment) - out.items.len);
        try out.appendSlice(w.gpa, w.data.items);
        return out.toOwnedSlice(w.gpa);
    }
};
