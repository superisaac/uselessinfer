//! GGUF container support: reader, test-fixture writer and the `inspect` dump.
const std = @import("std");

pub const file = @import("file.zig");
pub const File = file.File;
pub const Value = file.Value;
pub const Array = file.Array;
pub const TensorInfo = file.TensorInfo;
pub const Error = file.Error;
pub const Writer = @import("writer.zig").Writer;
pub const inspect = @import("inspect.zig");

const GgmlType = @import("../core/dtype.zig").GgmlType;
const testing = std.testing;
const gpa = testing.allocator;

/// A small valid file with every metadata kind and two tensors (f32, q8_0).
fn sampleFile() ![]u8 {
    var w = try Writer.init(gpa, 32);
    defer w.deinit();
    try w.addString("general.architecture", "llama");
    try w.addU32("llama.block_count", 2);
    try w.addF32("llama.rope.freq_base", 10000);
    try w.addBool("tokenizer.ggml.add_bos_token", true);
    try w.addI64("signed", -5);
    try w.addStringArray("tokenizer.ggml.tokens", &.{ "a", "bc", "" });
    try w.addI32Array("tokenizer.ggml.token_type", &.{ 1, 3, -3 });
    try w.addF32Array("tokenizer.ggml.scores", &.{ 0.5, -1 });
    const emb = [_]f32{ 1, 2, 3, 4, 5, 6 };
    try w.addTensor("token_embd.weight", .f32, &.{ 3, 2 }, std.mem.asBytes(&emb));
    var q: [34]u8 = undefined;
    for (&q, 0..) |*b, i| b.* = @intCast(i);
    try w.addTensor("blk.0.attn_q.weight", .q8_0, &.{ 32, 1 }, &q);
    return w.finish();
}

test "a file without tensors may omit the alignment padding" {
    var w = try Writer.init(gpa, 4096); // so the padding after the metadata is large
    defer w.deinit();
    try w.addString("general.architecture", "llama");
    try w.addStringArray("tokenizer.ggml.tokens", &.{ "a", "b" });
    const bytes = try w.finish();
    defer gpa.free(bytes);
    try testing.expect(bytes.len > 4000);
    var f = try File.parse(gpa, bytes[0 .. bytes.len - 1000]);
    defer f.close(testing.io);
    try testing.expectEqual(@as(usize, 0), f.tensors.len);
    try testing.expectEqual(@as(u64, bytes.len - 1000), f.data_offset);
    try testing.expectEqualStrings("llama", f.getString("general.architecture").?);
    // Cutting into the metadata itself still fails, and so does a missing padding when tensors exist.
    try testing.expectError(error.Truncated, File.parse(gpa, bytes[0..60]));
    const with_tensor = try sampleFile();
    defer gpa.free(with_tensor);
    try testing.expectError(error.Truncated, File.parse(gpa, with_tensor[0 .. with_tensor.len - 60]));
}

test "parse what the writer wrote" {
    const bytes = try sampleFile();
    defer gpa.free(bytes);
    var f = try File.parse(gpa, bytes);
    defer f.close(testing.io);

    try testing.expectEqual(@as(u32, 3), f.version);
    try testing.expectEqual(@as(u32, 32), f.alignment);
    try testing.expectEqual(@as(usize, 8), f.kv.len);
    try testing.expectEqualStrings("llama", f.getString("general.architecture").?);
    try testing.expectEqual(@as(u32, 2), f.getInt(u32, "llama.block_count").?);
    try testing.expectEqual(@as(?u8, null), f.getInt(u8, "signed")); // negative does not fit
    try testing.expectEqual(@as(i64, -5), f.getInt(i64, "signed").?);
    try testing.expectEqual(@as(f32, 10000), f.getFloat("llama.rope.freq_base").?);
    try testing.expectEqual(@as(f32, 2), f.getFloat("llama.block_count").?);
    try testing.expectEqual(true, f.getBool("tokenizer.ggml.add_bos_token").?);
    try testing.expect(f.getString("llama.block_count") == null);
    try testing.expect(f.get("missing") == null);

    const tokens = f.getArray("tokenizer.ggml.tokens").?;
    try testing.expectEqual(@as(u64, 3), tokens.len);
    var it = tokens.strings();
    try testing.expectEqualStrings("a", it.next().?);
    try testing.expectEqualStrings("bc", it.next().?);
    try testing.expectEqualStrings("", it.next().?);
    try testing.expect(it.next() == null);
    const types = f.getArray("tokenizer.ggml.token_type").?;
    try testing.expectEqual(@as(i32, -3), types.get(i32, 2));
    try testing.expectEqual(@as(f32, -1), f.getArray("tokenizer.ggml.scores").?.get(f32, 1));

    try testing.expectEqual(@as(usize, 2), f.tensors.len);
    const emb = f.tensor("token_embd.weight").?;
    try testing.expectEqual(@as(u64, 24), emb.nbytes);
    try testing.expectEqual(@as(u64, 3), emb.ne[0]);
    try testing.expectEqual(@as(u8, 2), emb.n_dims);
    try testing.expectEqual(@as(f32, 4), std.mem.bytesAsSlice(f32, f.tensorBytes(emb))[3]);
    const q = f.tensor("blk.0.attn_q.weight").?;
    try testing.expectEqual(@as(u64, 34), q.nbytes);
    try testing.expectEqual(@as(u64, 32), q.offset); // aligned after the 24-byte tensor
    try testing.expectEqual(@as(u8, 5), f.tensorBytes(q)[5]);
    try testing.expect(f.tensor("nope") == null);
    try testing.expectEqual(@as(u64, 0), f.data_offset % 32);
}

test "custom alignment is honoured" {
    var w = try Writer.init(gpa, 64);
    defer w.deinit();
    try w.addTensor("a", .f32, &.{1}, &.{ 0, 0, 0, 0 });
    try w.addTensor("b", .f32, &.{1}, &.{ 1, 0, 0, 0 });
    const bytes = try w.finish();
    defer gpa.free(bytes);
    var f = try File.parse(gpa, bytes);
    defer f.close(testing.io);
    try testing.expectEqual(@as(u32, 64), f.alignment);
    try testing.expectEqual(@as(u64, 64), f.tensor("b").?.offset);
    try testing.expectEqual(@as(u64, 0), f.data_offset % 64);
}

test "headers that must be rejected" {
    const good = try sampleFile();
    defer gpa.free(good);
    const copy = try gpa.dupe(u8, good);
    defer gpa.free(copy);

    const Case = struct { patch: []const u8, at: usize, want: anyerror };
    const cases = [_]Case{
        .{ .patch = "GGUX", .at = 0, .want = error.BadMagic },
        .{ .patch = &.{ 1, 0, 0, 0 }, .at = 4, .want = error.UnsupportedVersion },
        .{ .patch = &.{ 4, 0, 0, 0 }, .at = 4, .want = error.UnsupportedVersion },
        .{ .patch = &.{ 0, 0, 0, 3 }, .at = 4, .want = error.BigEndian },
        .{ .patch = &.{ 0, 0, 0, 0, 0, 0, 0, 0x10 }, .at = 8, .want = error.TooMany }, // 2^60 tensors
        .{ .patch = &.{ 0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0 }, .at = 16, .want = error.TooMany }, // 4G kv
        .{ .patch = &.{ 0xFF, 0xFF, 0, 0, 0, 0, 0, 0 }, .at = 16, .want = error.Truncated }, // 65k kv, tiny file
    };
    for (cases) |c| {
        @memcpy(copy, good);
        @memcpy(copy[c.at..][0..c.patch.len], c.patch);
        try testing.expectError(c.want, File.parse(gpa, copy));
    }
}

test "duplicate names, odd tensor shapes and unsupported arrays" {
    {
        var w = try Writer.init(gpa, 32);
        defer w.deinit();
        try w.addU32("k", 1);
        try w.addU32("k", 2);
        const bytes = try w.finish();
        defer gpa.free(bytes);
        try testing.expectError(error.DuplicateName, File.parse(gpa, bytes));
    }
    {
        var w = try Writer.init(gpa, 32);
        defer w.deinit();
        try w.addTensor("t", .f32, &.{1}, &.{ 0, 0, 0, 0 });
        try w.addTensor("t", .f32, &.{1}, &.{ 0, 0, 0, 0 });
        const bytes = try w.finish();
        defer gpa.free(bytes);
        try testing.expectError(error.DuplicateName, File.parse(gpa, bytes));
    }
    const shapes = [_]struct { ty: GgmlType, ne: []const u64, bytes: usize, want: anyerror }{
        .{ .ty = .q8_0, .ne = &.{33}, .bytes = 34, .want = error.Malformed }, // not a whole block
        .{ .ty = .f32, .ne = &.{0}, .bytes = 0, .want = error.Malformed }, // empty dimension
        .{ .ty = .f32, .ne = &.{ 1, 1, 1, 1, 1 }, .bytes = 4, .want = error.Malformed }, // 5 dims
        .{ .ty = .f32, .ne = &.{ 1 << 40, 1 << 40 }, .bytes = 4, .want = error.Malformed }, // size overflows u64
        .{ .ty = .f32, .ne = &.{ 1 << 40, 4 }, .bytes = 4, .want = error.Truncated }, // data not in file
    };
    for (shapes) |s| {
        var w = try Writer.init(gpa, 32);
        defer w.deinit();
        try w.addTensor("t", s.ty, s.ne, ([_]u8{0} ** 64)[0..s.bytes]);
        const bytes = try w.finish();
        defer gpa.free(bytes);
        try testing.expectError(s.want, File.parse(gpa, bytes));
    }
    // An array whose element type is itself an array.
    var w = try Writer.init(gpa, 32);
    defer w.deinit();
    try w.addRaw("nested", @intFromEnum(file.ValueType.array), &.{ 9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 });
    const bytes = try w.finish();
    defer gpa.free(bytes);
    try testing.expectError(error.Unsupported, File.parse(gpa, bytes));
}

test "every truncation of a valid file fails cleanly" {
    const good = try sampleFile();
    defer gpa.free(good);
    for (0..good.len) |len| {
        if (File.parse(gpa, good[0..len])) |*f| {
            var m = f.*;
            m.close(testing.io);
            return error.TruncatedFileAccepted;
        } else |_| {}
    }
}

test "random corruption never crashes the parser" {
    const good = try sampleFile();
    defer gpa.free(good);
    const copy = try gpa.dupe(u8, good);
    defer gpa.free(copy);
    var prng = std.Random.DefaultPrng.init(0xC0FFEE);
    const r = prng.random();
    var accepted: usize = 0;
    for (0..20000) |_| {
        @memcpy(copy, good);
        for (0..r.intRangeAtMost(usize, 1, 4)) |_| {
            const at = r.uintLessThan(usize, copy.len);
            switch (r.uintLessThan(u8, 3)) {
                0 => copy[at] ^= @as(u8, 1) << r.int(u3),
                1 => copy[at] = r.int(u8),
                else => copy[at] = if (r.boolean()) 0xFF else 0,
            }
        }
        if (File.parse(gpa, copy)) |*f| {
            var m = f.*;
            // Whatever was accepted must be safe to walk.
            for (m.tensors) |*t| _ = m.tensorBytes(t);
            for (m.kv) |e| switch (e.value) {
                .array => |a| if (a.elem == .string) {
                    var it = a.strings();
                    while (it.next()) |_| {}
                },
                else => {},
            };
            m.close(testing.io);
            accepted += 1;
        } else |_| {}
    }
    try testing.expect(accepted > 0); // flips in tensor data and values are harmless
}

test "open maps a real file" {
    const bytes = try sampleFile();
    defer gpa.free(bytes);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "m.gguf", .data = bytes });
    const path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/m.gguf", .{tmp.sub_path});
    defer gpa.free(path);

    var f = try File.open(gpa, testing.io, path);
    defer f.close(testing.io);
    try testing.expect(f.map != null);
    try testing.expectEqualSlices(u8, bytes, f.bytes);
    try testing.expectEqualStrings("llama", f.getString("general.architecture").?);
    try testing.expectError(error.FileNotFound, File.open(gpa, testing.io, ".zig-cache/tmp/definitely/missing.gguf"));
}

test "inspect prints metadata and tensors" {
    const bytes = try sampleFile();
    defer gpa.free(bytes);
    var f = try File.parse(gpa, bytes);
    defer f.close(testing.io);
    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    try inspect.print(&out.writer, &f, "sample.gguf");
    const text = out.written();
    for ([_][]const u8{
        "GGUF v3: 8 metadata keys, 2 tensors",
        "general.architecture = \"llama\"",
        "llama.block_count = 2  (u32)",
        "tokenizer.ggml.tokens = [3 x string] \"a\" \"bc\" \"\"",
        "tokenizer.ggml.token_type = [3 x i32] 1 3 -3",
        "token_embd.weight",
        "q8_0",
        "[3, 2]",
        "size 34",
    }) |needle| {
        if (std.mem.indexOf(u8, text, needle) == null) {
            std.debug.print("missing {s} in:\n{s}\n", .{ needle, text });
            return error.TestExpectedEqual;
        }
    }
}
