//! Element types. `GgmlType` mirrors the ggml type ids stored in GGUF tensor infos (unknown ids
//! still parse); `DType` is the subset the engine can compute with.
const std = @import("std");

pub const GgmlType = enum(u32) {
    f32 = 0,
    f16 = 1,
    q4_0 = 2,
    q4_1 = 3,
    q5_0 = 6,
    q5_1 = 7,
    q8_0 = 8,
    q8_1 = 9,
    q2_k = 10,
    q3_k = 11,
    q4_k = 12,
    q5_k = 13,
    q6_k = 14,
    q8_k = 15,
    iq2_xxs = 16,
    iq2_xs = 17,
    iq3_xxs = 18,
    iq1_s = 19,
    iq4_nl = 20,
    iq3_s = 21,
    iq2_s = 22,
    iq4_xs = 23,
    i8 = 24,
    i16 = 25,
    i32 = 26,
    i64 = 27,
    f64 = 28,
    iq1_m = 29,
    bf16 = 30,
    tq1_0 = 34,
    tq2_0 = 35,
    mxfp4 = 39,
    nvfp4 = 40,
    _,

    pub const Layout = struct { elems: u32, bytes: u32 };

    /// Elements and bytes per block, for the formats whose layout is known here (null otherwise).
    pub fn layout(t: GgmlType) ?Layout {
        return switch (t) {
            .i8 => .{ .elems = 1, .bytes = 1 },
            .f16, .bf16, .i16 => .{ .elems = 1, .bytes = 2 },
            .f32, .i32 => .{ .elems = 1, .bytes = 4 },
            .f64, .i64 => .{ .elems = 1, .bytes = 8 },
            .q4_0 => .{ .elems = 32, .bytes = 18 },
            .q4_1 => .{ .elems = 32, .bytes = 20 },
            .q5_0 => .{ .elems = 32, .bytes = 22 },
            .q5_1 => .{ .elems = 32, .bytes = 24 },
            .q8_0 => .{ .elems = 32, .bytes = 34 },
            .q8_1 => .{ .elems = 32, .bytes = 36 },
            .mxfp4 => .{ .elems = 32, .bytes = 17 },
            .q2_k => .{ .elems = 256, .bytes = 84 },
            .q3_k => .{ .elems = 256, .bytes = 110 },
            .q4_k => .{ .elems = 256, .bytes = 144 },
            .q5_k => .{ .elems = 256, .bytes = 176 },
            .q6_k => .{ .elems = 256, .bytes = 210 },
            .q8_k => .{ .elems = 256, .bytes = 292 },
            else => null,
        };
    }

    /// The name ggml (and therefore llama.cpp tooling) prints for this type.
    pub fn name(t: GgmlType) []const u8 {
        return switch (t) {
            .q2_k => "q2_K",
            .q3_k => "q3_K",
            .q4_k => "q4_K",
            .q5_k => "q5_K",
            .q6_k => "q6_K",
            .q8_k => "q8_K",
            _ => "unknown",
            else => @tagName(t),
        };
    }
};

/// Types the engine can store in tensors. More are added together with their quant format.
pub const DType = enum(u8) {
    f32,
    f16,
    bf16,
    i32,
    q8_0,
    q4_0,
    q4_k,
    q5_k,
    q6_k,
    /// An activation-only format: 256-value blocks with an f32 scale and 16 partial sums.
    q8_k,

    pub fn ggml(d: DType) GgmlType {
        return switch (d) {
            .f32 => .f32,
            .f16 => .f16,
            .bf16 => .bf16,
            .i32 => .i32,
            .q8_0 => .q8_0,
            .q4_0 => .q4_0,
            .q4_k => .q4_k,
            .q5_k => .q5_k,
            .q6_k => .q6_k,
            .q8_k => .q8_k,
        };
    }

    pub fn fromGgml(t: GgmlType) ?DType {
        return switch (t) {
            .f32 => .f32,
            .f16 => .f16,
            .bf16 => .bf16,
            .i32 => .i32,
            .q8_0 => .q8_0,
            .q4_0 => .q4_0,
            .q4_k => .q4_k,
            .q5_k => .q5_k,
            .q6_k => .q6_k,
            .q8_k => .q8_k,
            else => null,
        };
    }

    pub fn blockElems(d: DType) u32 {
        return d.ggml().layout().?.elems;
    }

    pub fn blockBytes(d: DType) u32 {
        return d.ggml().layout().?.bytes;
    }

    /// Bytes of one row of `n` elements; `n` must be a multiple of `blockElems`.
    pub fn rowBytes(d: DType, n: usize) usize {
        std.debug.assert(n % d.blockElems() == 0);
        return n / d.blockElems() * d.blockBytes();
    }

    pub fn isQuantized(d: DType) bool {
        return d.blockElems() != 1;
    }

    pub fn name(d: DType) []const u8 {
        return d.ggml().name();
    }
};

test "layouts match the ggml block sizes" {
    try std.testing.expectEqual(@as(u32, 34), GgmlType.q8_0.layout().?.bytes);
    try std.testing.expectEqual(@as(u32, 18), GgmlType.q4_0.layout().?.bytes);
    try std.testing.expectEqual(@as(u32, 210), GgmlType.q6_k.layout().?.bytes);
    try std.testing.expect(GgmlType.iq2_xxs.layout() == null);
    try std.testing.expect(@as(GgmlType, @enumFromInt(9999)).layout() == null);
}

test "names follow ggml" {
    try std.testing.expectEqualStrings("q6_K", GgmlType.q6_k.name());
    try std.testing.expectEqualStrings("q4_0", GgmlType.q4_0.name());
    try std.testing.expectEqualStrings("unknown", @as(GgmlType, @enumFromInt(9999)).name());
}

test "DType rows" {
    try std.testing.expectEqual(@as(usize, 34 * 3), DType.q8_0.rowBytes(96));
    try std.testing.expectEqual(@as(usize, 4 * 7), DType.f32.rowBytes(7));
    try std.testing.expectEqual(@as(usize, 144), DType.q4_k.rowBytes(256));
    try std.testing.expectEqual(@as(usize, 176), DType.q5_k.rowBytes(256));
    try std.testing.expectEqual(@as(usize, 292), DType.q8_k.rowBytes(256));
    try std.testing.expect(DType.fromGgml(.q3_k) == null);
    try std.testing.expectEqual(DType.q6_k, DType.fromGgml(.q6_k).?);
    try std.testing.expectEqual(DType.q5_k, DType.fromGgml(.q5_k).?);
}
