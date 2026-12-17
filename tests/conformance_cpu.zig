//! The CPU backend's promise about matmul and the expert ops that the shared conformance suite cannot state: the result does
//! not depend on the thread count or the instruction set. (A GPU has no such setting.)
const std = @import("std");
const ui = @import("uselessinfer");
const conformance = @import("conformance.zig");
const moe = @import("conformance_moe.zig");

const Allocator = std.mem.Allocator;
const Backend = ui.backend.Backend;
const DType = ui.dtype.DType;
const Harness = conformance.Harness;
const quant = ui.quant;

/// One matmul on seeded random data, as the f32 result.
fn matmulOn(gpa: Allocator, be: Backend, dtype: DType, n_out: u32, n_tok: u32) ![]f32 {
    var h = try Harness.init(gpa, be, 1 << 22);
    defer h.deinit();
    const n_in = 512;
    const w = try conformance.makeWeights(&h, dtype, n_in, n_out);
    defer w.deinit(gpa);
    const x = try h.randVec(n_in * n_tok, 1);
    defer gpa.free(x);
    const w_t = try h.upload(dtype, &.{ n_in, n_out }, w.bytes);
    const x_t = try h.f32Tensor(&.{ n_in, n_tok }, x);
    const out_t = try h.ws.alloc(.f32, &.{ n_out, n_tok });
    try h.run(.{ .matmul = .{ .out = out_t, .x = x_t, .w = w_t } });
    return h.read(out_t);
}

test "matmul results do not depend on the thread count or the instruction set" {
    const gpa = std.testing.allocator;
    const configs = [_]ui.cpu.Options{
        .{ .threads = 1, .simd = false },
        .{ .threads = 1, .simd = true },
        .{ .threads = 3, .simd = true },
        .{ .threads = 4, .simd = false },
        .{ .threads = 8, .simd = true },
    };
    for (conformance.weight_dtypes) |dtype| for (conformance.matmul_shapes) |shape| {
        var results: [configs.len][]f32 = undefined;
        var made: usize = 0;
        defer for (results[0..made]) |r| gpa.free(r);
        for (configs) |cfg| {
            const be = try ui.cpu.createWith(gpa, std.testing.io, cfg);
            defer be.deinit();
            results[made] = try matmulOn(gpa, be, dtype, shape.n_out, shape.n_tok);
            made += 1;
        }
        // The integer kernels give the same bits whatever the split and the instruction set. The float formats
        // sum in a different order with and without SIMD, but not with a different number of threads.
        const integer = quant.get(dtype).dot_type != null;
        const scalar_group = [_]usize{ 0, 3 };
        const simd_group = [_]usize{ 1, 2, 4 };
        for (scalar_group[1..]) |i| try std.testing.expectEqualSlices(u32, @ptrCast(results[scalar_group[0]]), @ptrCast(results[i]));
        for (simd_group[1..]) |i| try std.testing.expectEqualSlices(u32, @ptrCast(results[simd_group[0]]), @ptrCast(results[i]));
        if (integer) try std.testing.expectEqualSlices(u32, @ptrCast(results[0]), @ptrCast(results[1]));
    };
}

/// One `matmul_id` on seeded random data, as the f32 result.
fn matmulIdOn(gpa: Allocator, be: Backend, dtype: DType, c: moe.IdCase) ![]f32 {
    var h = try Harness.init(gpa, be, 1 << 24);
    defer h.deinit();
    const n_in = 512;
    const n_x: u32 = if (c.per_slot) c.k else 1;
    const w = try conformance.makeWeights(&h, dtype, n_in, @as(usize, c.n_out) * c.n_expert);
    defer w.deinit(gpa);
    const x = try h.randVec(n_in * n_x * c.n_tok, 1);
    defer gpa.free(x);
    const ids = try gpa.alloc(i32, c.k * c.n_tok);
    defer gpa.free(ids);
    moe.fillIds(&h, ids, c);
    const w_t = try h.upload(dtype, &.{ n_in, c.n_out, c.n_expert }, w.bytes);
    const x_t = try h.f32Tensor(&.{ n_in, n_x, c.n_tok }, x);
    const ids_t = try h.i32Tensor(&.{ c.k, c.n_tok }, ids);
    const out_t = try h.ws.alloc(.f32, &.{ c.n_out, c.k, c.n_tok });
    try h.run(.{ .matmul_id = .{ .out = out_t, .x = x_t, .w = w_t, .ids = ids_t } });
    return h.read(out_t);
}

const thread_configs = [_]ui.cpu.Options{
    .{ .threads = 1, .simd = false },
    .{ .threads = 1, .simd = true },
    .{ .threads = 3, .simd = true },
    .{ .threads = 4, .simd = false },
    .{ .threads = 8, .simd = true },
};

test "matmul_id results do not depend on the thread count or the instruction set" {
    const gpa = std.testing.allocator;
    // Enough rows to split among the threads, a hot expert that holds most of the tokens, and a lone token.
    const shapes = [_]moe.IdCase{
        .{ .n_out = 260, .k = 3, .n_expert = 8, .n_tok = 41, .per_slot = false, .mode = .hot },
        .{ .n_out = 130, .k = 2, .n_expert = 5, .n_tok = 1, .per_slot = false },
        .{ .n_out = 96, .k = 4, .n_expert = 8, .n_tok = 17, .per_slot = true },
    };
    for (conformance.weight_dtypes) |dtype| for (shapes) |shape| {
        var results: [thread_configs.len][]f32 = undefined;
        var made: usize = 0;
        defer for (results[0..made]) |r| gpa.free(r);
        for (thread_configs) |cfg| {
            const be = try ui.cpu.createWith(gpa, std.testing.io, cfg);
            defer be.deinit();
            results[made] = try matmulIdOn(gpa, be, dtype, shape);
            made += 1;
        }
        errdefer std.debug.print("matmul_id {s}: {d} tokens, {d} experts\n", .{ @tagName(dtype), shape.n_tok, shape.n_expert });
        // As for matmul: the integer kernels give the same bits whatever the split and the instruction set; the float
        // formats sum in a different order with and without SIMD, but not with a different number of threads.
        try std.testing.expectEqualSlices(u32, @ptrCast(results[0]), @ptrCast(results[3]));
        try std.testing.expectEqualSlices(u32, @ptrCast(results[1]), @ptrCast(results[2]));
        try std.testing.expectEqualSlices(u32, @ptrCast(results[1]), @ptrCast(results[4]));
        if (quant.get(dtype).dot_type != null) try std.testing.expectEqualSlices(u32, @ptrCast(results[0]), @ptrCast(results[1]));
    };
}

/// The ids and weights of one `moe_route`, as the bits of an f32 slice (ids first).
fn routeOn(gpa: Allocator, be: Backend, n_expert: u32, k: u32, n_tok: u32, norm: bool) ![]f32 {
    var h = try Harness.init(gpa, be, 1 << 20);
    defer h.deinit();
    const logits = try h.randVec(n_expert * n_tok, 4);
    defer gpa.free(logits);
    const logits_t = try h.f32Tensor(&.{ n_expert, n_tok }, logits);
    const ids_t = try h.ws.alloc(.i32, &.{ k, n_tok });
    const w_t = try h.ws.alloc(.f32, &.{ k, n_tok });
    try h.run(.{ .moe_route = .{ .ids = ids_t, .weights = w_t, .logits = logits_t, .p = .{ .norm_topk = norm, .scale = 1.5 } } });
    const ids = try h.read(ids_t);
    defer gpa.free(ids);
    const weights = try h.read(w_t);
    defer gpa.free(weights);
    return std.mem.concat(gpa, f32, &.{ ids, weights });
}

test "moe_route results do not depend on the thread count or the instruction set" {
    const gpa = std.testing.allocator;
    for ([_]bool{ false, true }) |norm| for ([_][3]u32{ .{ 64, 8, 37 }, .{ 8, 2, 3 }, .{ 200, 6, 1 } }) |shape| {
        var results: [thread_configs.len][]f32 = undefined;
        var made: usize = 0;
        defer for (results[0..made]) |r| gpa.free(r);
        for (thread_configs) |cfg| {
            const be = try ui.cpu.createWith(gpa, std.testing.io, cfg);
            defer be.deinit();
            results[made] = try routeOn(gpa, be, shape[0], shape[1], shape[2], norm);
            made += 1;
        }
        // No SIMD sum is involved: every setting gives the same bits.
        for (results[1..]) |r| try std.testing.expectEqualSlices(u32, @ptrCast(results[0]), @ptrCast(r));
    };
}
