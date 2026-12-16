//! Human-readable dump of a GGUF file: header, metadata, tensor table (`uselessinfer inspect`).
const std = @import("std");
const file = @import("file.zig");

const File = file.File;
const Value = file.Value;
const Array = file.Array;
const ValueType = file.ValueType;

/// How many array elements and string bytes are shown before eliding.
const preview_items = 6;
const preview_bytes = 96;

pub fn print(w: *std.Io.Writer, f: *const File, path: []const u8) std.Io.Writer.Error!void {
    try w.print("file: {s}\n", .{path});
    try w.print("GGUF v{d}: {d} metadata keys, {d} tensors, alignment {d}, data offset {d}, {d} bytes\n", .{
        f.version, f.kv.len, f.tensors.len, f.alignment, f.data_offset, f.bytes.len,
    });

    try w.writeAll("\nmetadata:\n");
    for (f.kv) |e| {
        try w.print("  {s} = ", .{e.key});
        try printValue(w, e.value);
        try w.writeByte('\n');
    }

    try w.writeAll("\ntensors:\n");
    var total: u64 = 0;
    for (f.tensors, 0..) |t, i| {
        try w.print("  [{d:>4}] {s: <40} {s: <6} [", .{ i, t.name, t.type.name() });
        for (t.ne[0..t.n_dims], 0..) |d, k| try w.print("{s}{d}", .{ if (k == 0) "" else ", ", d });
        try w.print("]  offset {d}  size ", .{t.offset});
        if (t.type.layout() == null) try w.writeAll("?\n") else try w.print("{d}\n", .{t.nbytes});
        total += t.nbytes;
    }
    try w.print("\n{d} tensors, {d} bytes of known tensor data\n", .{ f.tensors.len, total });
}

fn printValue(w: *std.Io.Writer, v: Value) std.Io.Writer.Error!void {
    switch (v) {
        .string => |s| try printString(w, s),
        .array => |a| try printArray(w, a),
        .bool => |b| try w.writeAll(if (b) "true" else "false"),
        inline else => |x| try w.print("{d}", .{x}),
    }
    try w.print("  ({s})", .{@tagName(v)});
}

fn printString(w: *std.Io.Writer, s: []const u8) std.Io.Writer.Error!void {
    try w.writeByte('"');
    for (s[0..@min(s.len, preview_bytes)]) |c| switch (c) {
        '"' => try w.writeAll("\\\""),
        '\\' => try w.writeAll("\\\\"),
        '\n' => try w.writeAll("\\n"),
        '\t' => try w.writeAll("\\t"),
        0...8, 11...31, 127 => try w.print("\\x{x:0>2}", .{c}),
        else => try w.writeByte(c),
    };
    try w.writeByte('"');
    if (s.len > preview_bytes) try w.print("... ({d} bytes)", .{s.len});
}

fn Scalar(comptime t: ValueType) type {
    return switch (t) {
        .u8 => u8,
        .i8 => i8,
        .u16 => u16,
        .i16 => i16,
        .u32 => u32,
        .i32 => i32,
        .f32 => f32,
        .bool => bool,
        .u64 => u64,
        .i64 => i64,
        .f64 => f64,
        .string, .array => void,
    };
}

fn printArray(w: *std.Io.Writer, a: Array) std.Io.Writer.Error!void {
    try w.print("[{d} x {s}]", .{ a.len, @tagName(a.elem) });
    const shown: usize = @intCast(@min(a.len, preview_items));
    switch (a.elem) {
        .string => {
            var it = a.strings();
            for (0..shown) |_| {
                try w.writeByte(' ');
                try printString(w, it.next().?);
            }
        },
        .array => unreachable,
        inline else => |t| for (0..shown) |i| {
            const x = a.get(Scalar(t), i);
            if (@TypeOf(x) == bool) try w.print(" {}", .{x}) else try w.print(" {d}", .{x});
        },
    }
    if (a.len > shown) try w.writeAll(" ...");
}
