//! The mixture-of-experts part of the backend conformance suite: `moe_route`, `matmul_id` and `moe_combine` against the
//! oracles of ref_ops.zig. `conformance.zig` runs it for each backend.
const std = @import("std");
const ui = @import("uselessinfer");
const ref = @import("ref_ops.zig");
const conformance = @import("conformance.zig");

const backend = ui.backend;
const Tensor = ui.tensor.Tensor;
const DType = ui.dtype.DType;
const Harness = conformance.Harness;
const expectClose = conformance.expectClose;

fn readI32(h: *Harness, t: Tensor) ![]i32 {
    const raw = try h.read(t); // the bytes are what counts, not the type of the slice
    return @ptrCast(raw);
}

fn guardOf(h: *Harness) !Tensor {
    return h.f32Tensor(&.{256}, &([_]f32{-7.5} ** 256));
}

fn expectGuard(h: *Harness, guard: Tensor) !void {
    const after = try h.read(guard);
    defer h.gpa.free(after);
    for (after) |v| try std.testing.expectEqual(@as(f32, -7.5), v);
}

const RouteCase = struct { n_expert: u32, k: u32, n_tok: u32, norm: bool, scale: f32 = 1, offset: f32 = 0 };

pub fn testRoute(h: *Harness) !void {
    const cases = [_]RouteCase{
        .{ .n_expert = 8, .k = 2, .n_tok = 5, .norm = false },
        .{ .n_expert = 8, .k = 2, .n_tok = 5, .norm = true },
        .{ .n_expert = 64, .k = 8, .n_tok = 9, .norm = false },
        .{ .n_expert = 64, .k = 8, .n_tok = 3, .norm = true, .scale = 2.5 },
        .{ .n_expert = 128, .k = 8, .n_tok = 4, .norm = true },
        .{ .n_expert = 3, .k = 3, .n_tok = 2, .norm = true }, // every expert is picked
        .{ .n_expert = 5, .k = 1, .n_tok = 6, .norm = false },
        .{ .n_expert = 200, .k = 7, .n_tok = 3, .norm = true },
        .{ .n_expert = 512, .k = 32, .n_tok = 2, .norm = true, .scale = 0.5 }, // the limits of the op
        // exp(100) overflows f32 and exp(-100) underflows it: only a softmax that subtracts the maximum survives.
        .{ .n_expert = 16, .k = 4, .n_tok = 3, .norm = false, .offset = 100 },
        .{ .n_expert = 16, .k = 4, .n_tok = 3, .norm = true, .offset = -100 },
    };
    for (cases) |c| {
        try h.fresh();
        const n_expert: usize = c.n_expert;
        const k: usize = c.k;
        const n_tok: usize = c.n_tok;
        const logits = try h.gpa.alloc(f32, n_expert * n_tok);
        defer h.gpa.free(logits);
        // Logits 0.1 apart in a random order, so the order of the experts does not depend on how f32 rounds.
        const rank = try h.gpa.alloc(u32, n_expert);
        defer h.gpa.free(rank);
        for (0..n_tok) |t| {
            for (rank, 0..) |*r, i| r.* = @intCast(i);
            h.rand().shuffle(u32, rank);
            for (0..n_expert) |i| logits[t * n_expert + i] = c.offset + 0.1 * @as(f32, @floatFromInt(rank[i])) + 0.001 * h.rand().float(f32);
        }
        const want_ids = try h.gpa.alloc(i32, k * n_tok);
        defer h.gpa.free(want_ids);
        const want_w = try h.gpa.alloc(f32, k * n_tok);
        defer h.gpa.free(want_w);
        ref.moeRoute(want_ids, want_w, logits, n_expert, k, n_tok, c.norm, c.scale);

        const logits_t = try h.f32Tensor(&.{ c.n_expert, c.n_tok }, logits);
        const ids_t = try h.ws.alloc(.i32, &.{ c.k, c.n_tok });
        const w_t = try h.ws.alloc(.f32, &.{ c.k, c.n_tok });
        const guard = try guardOf(h);
        try h.run(.{ .moe_route = .{ .ids = ids_t, .weights = w_t, .logits = logits_t, .p = .{ .norm_topk = c.norm, .scale = c.scale } } });
        const got_ids = try readI32(h, ids_t);
        defer h.gpa.free(@as([]f32, @ptrCast(got_ids)));
        const got_w = try h.read(w_t);
        defer h.gpa.free(got_w);
        try std.testing.expectEqualSlices(i32, want_ids, got_ids);
        try expectClose(want_w, got_w, 1e-5, "route weights");
        try expectGuard(h, guard);
        // The router's input is not modified.
        const after = try h.read(logits_t);
        defer h.gpa.free(after);
        try std.testing.expectEqualSlices(f32, logits, after);
    }

    // All logits equal: the first experts, in order, with equal weights.
    try h.fresh();
    const flat = try h.f32Tensor(&.{ 10, 3 }, &([_]f32{0.5} ** 30));
    const ids_t = try h.ws.alloc(.i32, &.{ 4, 3 });
    const w_t = try h.ws.alloc(.f32, &.{ 4, 3 });
    try h.run(.{ .moe_route = .{ .ids = ids_t, .weights = w_t, .logits = flat, .p = .{ .norm_topk = true } } });
    const ids = try readI32(h, ids_t);
    defer h.gpa.free(@as([]f32, @ptrCast(ids)));
    for (0..3) |t| try std.testing.expectEqualSlices(i32, &.{ 0, 1, 2, 3 }, ids[t * 4 ..][0..4]);
    const w = try h.read(w_t);
    defer h.gpa.free(w);
    for (w) |v| try std.testing.expectApproxEqAbs(@as(f32, 0.25), v, 1e-6);

    // More experts than lanes: experts 32 apart share a lane. Equal ones still go to the lower index.
    try h.fresh();
    const flat96 = try h.f32Tensor(&.{ 96, 2 }, &([_]f32{0.25} ** 192));
    const ids96 = try h.ws.alloc(.i32, &.{ 3, 2 });
    const w96 = try h.ws.alloc(.f32, &.{ 3, 2 });
    try h.run(.{ .moe_route = .{ .ids = ids96, .weights = w96, .logits = flat96, .p = .{ .norm_topk = false } } });
    const ids96v = try readI32(h, ids96);
    defer h.gpa.free(@as([]f32, @ptrCast(ids96v)));
    for (0..2) |t| try std.testing.expectEqualSlices(i32, &.{ 0, 1, 2 }, ids96v[t * 3 ..][0..3]);

    // Shapes that do not fit are rejected.
    try h.fresh();
    const logits_t = try h.ws.alloc(.f32, &.{ 4, 2 });
    const p: backend.RouteParams = .{ .norm_topk = false };
    const too_many = .{ try h.ws.alloc(.i32, &.{ 5, 2 }), try h.ws.alloc(.f32, &.{ 5, 2 }) }; // k > n_expert
    try std.testing.expectError(error.InvalidArgument, h.run(.{ .moe_route = .{ .ids = too_many[0], .weights = too_many[1], .logits = logits_t, .p = p } }));
    const f32_ids = try h.ws.alloc(.f32, &.{ 2, 2 });
    try std.testing.expectError(error.InvalidArgument, h.run(.{ .moe_route = .{ .ids = f32_ids, .weights = try h.ws.alloc(.f32, &.{ 2, 2 }), .logits = logits_t, .p = p } }));
    const wrong_tokens = .{ try h.ws.alloc(.i32, &.{ 2, 3 }), try h.ws.alloc(.f32, &.{ 2, 3 }) };
    try std.testing.expectError(error.InvalidArgument, h.run(.{ .moe_route = .{ .ids = wrong_tokens[0], .weights = wrong_tokens[1], .logits = logits_t, .p = p } }));
}

/// Which experts the tokens pick.
pub const IdMode = enum {
    /// `k` distinct experts per token, as a router gives.
    distinct,
    /// Distinct, but the first slot of every token is expert 0: one expert with all the tokens, the others few or none.
    hot,
    /// Any expert for any slot, repeats within a token included (the op does not care).
    repeats,
};

pub const IdCase = struct { n_out: u32, k: u32, n_expert: u32, n_tok: u32, per_slot: bool, mode: IdMode = .distinct };

const id_cases = [_]IdCase{
    .{ .n_out = 37, .k = 2, .n_expert = 5, .n_tok = 1, .per_slot = false },
    .{ .n_out = 37, .k = 4, .n_expert = 9, .n_tok = 3, .per_slot = false },
    .{ .n_out = 19, .k = 3, .n_expert = 4, .n_tok = 4, .per_slot = true },
    .{ .n_out = 40, .k = 8, .n_expert = 12, .n_tok = 40, .per_slot = false },
    .{ .n_out = 130, .k = 2, .n_expert = 4, .n_tok = 70, .per_slot = true },
    .{ .n_out = 7, .k = 3, .n_expert = 3, .n_tok = 33, .per_slot = true },
    .{ .n_out = 40, .k = 3, .n_expert = 6, .n_tok = 37, .per_slot = false, .mode = .hot },
    .{ .n_out = 40, .k = 3, .n_expert = 6, .n_tok = 5, .per_slot = true, .mode = .repeats },
    .{ .n_out = 33, .k = 4, .n_expert = 5, .n_tok = 50, .per_slot = true, .mode = .repeats },
    // Fewer tokens than pair tiles per expert: the grid has fewer pair tiles along y than the busiest expert has, so its
    // pair tiles are shared between threadgroups (and any of them left out shows).
    .{ .n_out = 41, .k = 8, .n_expert = 2, .n_tok = 40, .per_slot = true, .mode = .repeats },
};

pub fn fillIds(h: *Harness, ids: []i32, c: IdCase) void {
    const k: usize = c.k;
    var pool: [64]i32 = undefined;
    for (0..c.n_tok) |t| {
        const row = ids[t * k ..][0..k];
        switch (c.mode) {
            .repeats => for (row) |*id| {
                id.* = @intCast(h.rand().uintLessThan(u32, c.n_expert));
            },
            .distinct, .hot => {
                for (pool[0..c.n_expert], 0..) |*p, i| p.* = @intCast(i);
                const first: usize = if (c.mode == .hot) 1 else 0; // expert 0 stays where it is
                for (first..k) |s| {
                    const j = s + h.rand().uintLessThan(usize, c.n_expert - s);
                    std.mem.swap(i32, &pool[s], &pool[j]);
                }
                @memcpy(row, pool[0..k]);
            },
        }
    }
}

pub fn testMatmulId(h: *Harness) !void {
    var ordinal: usize = 0;
    for (conformance.weight_dtypes) |dtype| for (innerSizes(dtype)) |n_in| for (id_cases) |c| {
        ordinal += 1;
        try h.fresh();
        const n_out: usize = c.n_out;
        const k: usize = c.k;
        const n_x: usize = if (c.per_slot) k else 1;
        const n_tok: usize = c.n_tok;
        const w = try conformance.makeWeights(h, dtype, n_in, n_out * c.n_expert);
        defer w.deinit(h.gpa);
        const x = try h.randVec(n_in * n_x * n_tok, 1);
        defer h.gpa.free(x);
        const ids = try h.gpa.alloc(i32, k * n_tok);
        defer h.gpa.free(ids);
        fillIds(h, ids, c);

        // What the oracle multiplies: the rows as the weight type's kernel sees them, against the decoded weights.
        const x_seen = try h.gpa.dupe(f32, x);
        defer h.gpa.free(x_seen);
        conformance.oracleActivations(h, dtype, x_seen);
        const want = try h.gpa.alloc(f32, n_out * k * n_tok);
        defer h.gpa.free(want);
        const magnitude = try h.gpa.alloc(f32, n_out * k * n_tok);
        defer h.gpa.free(magnitude);
        for (0..n_tok) |t| for (0..k) |s| {
            const e: usize = @intCast(ids[t * k + s]);
            const xr = x_seen[(t * n_x + (if (c.per_slot) s else 0)) * n_in ..][0..n_in];
            const we = w.decoded[e * n_out * n_in ..];
            const dst = (t * k + s) * n_out;
            ref.matmul(want[dst..][0..n_out], xr, we, n_in, n_out, 1);
            for (0..n_out) |r| {
                var sum: f64 = 0;
                for (0..n_in) |i| sum += @abs(@as(f64, xr[i]) * we[r * n_in + i]);
                magnitude[dst + r] = @floatCast(sum);
            }
        };

        const w_t = try h.upload(dtype, &.{ @intCast(n_in), c.n_out, c.n_expert }, w.bytes);
        const x_t = try h.f32Tensor(&.{ @intCast(n_in), @intCast(n_x), c.n_tok }, x);
        const ids_t = try h.i32Tensor(&.{ c.k, c.n_tok }, ids);
        const out_t = try h.ws.alloc(.f32, &.{ c.n_out, c.k, c.n_tok });
        // The memory right after the output must stay as it is: a tile on the edge must not write past what exists.
        const guard = try guardOf(h);
        // Scratch for a backend that groups the pairs: given to half of the cases, with whatever the workspace held.
        const map: ?Tensor = if (ordinal % 2 == 0) try h.ws.alloc(.i32, &.{backend.matmulIdMapLen(c.n_expert, c.k, c.n_tok)}) else null;
        errdefer std.debug.print("matmul_id {s}: n_in {d}, n_out {d}, k {d}, {d} experts, {d} tokens, per slot {}, {s}\n", .{ @tagName(dtype), n_in, c.n_out, c.k, c.n_expert, c.n_tok, c.per_slot, @tagName(c.mode) });
        try h.run(.{ .matmul_id = .{ .out = out_t, .x = x_t, .w = w_t, .ids = ids_t, .map = map } });
        const got = try h.read(out_t);
        defer h.gpa.free(got);
        try expectCloseTo(want, got, magnitude, 1e-5, @tagName(dtype));
        try expectGuard(h, guard);
        // Nothing but the output (and the scratch) is written.
        const x_after = try h.read(x_t);
        defer h.gpa.free(x_after);
        try std.testing.expectEqualSlices(f32, x, x_after);
        const ids_after = try readI32(h, ids_t);
        defer h.gpa.free(@as([]f32, @ptrCast(ids_after)));
        try std.testing.expectEqualSlices(i32, ids, ids_after);
    };
}

fn expectCloseTo(want: []const f32, got: []const f32, magnitude: []const f32, rel: f32, what: []const u8) !void {
    try std.testing.expectEqual(want.len, got.len);
    for (want, got, magnitude, 0..) |w, g, m, i| {
        if (!(@abs(w - g) <= rel * m + 1e-6)) {
            std.debug.print("{s}: element {d}: want {d}, got {d} (magnitude {d})\n", .{ what, i, w, g, m });
            return error.TestExpectedApproxEq;
        }
    }
}

/// Inner sizes: 512 suits every format; the plain ones also take a size that is no multiple of a SIMD width.
fn innerSizes(dtype: DType) []const u32 {
    return if (dtype.blockElems() == 1) &.{ 512, 77 } else &.{512};
}

/// A pair's result is the one of a plain `matmul` of its token against its expert's matrix, bit for bit, when the same
/// kernel computes both (a few tokens: the vector kernel on a GPU).
pub fn testMatmulIdAgreesWithMatmul(h: *Harness) !void {
    for (conformance.weight_dtypes) |dtype| for ([_]u32{ 1, 3 }) |n_tok| {
        try h.fresh();
        const n_in = 512;
        const n_out = 37;
        const k = 3;
        const n_expert = 4;
        const w = try conformance.makeWeights(h, dtype, n_in, n_out * n_expert);
        defer w.deinit(h.gpa);
        const x = try h.randVec(n_in * n_tok, 1);
        defer h.gpa.free(x);
        const ids = try h.gpa.alloc(i32, k * n_tok);
        defer h.gpa.free(ids);
        fillIds(h, ids, .{ .n_out = n_out, .k = k, .n_expert = n_expert, .n_tok = n_tok, .per_slot = false });
        const w_t = try h.upload(dtype, &.{ n_in, n_out, n_expert }, w.bytes);
        const x_t = try h.f32Tensor(&.{ n_in, 1, n_tok }, x);
        const ids_t = try h.i32Tensor(&.{ k, n_tok }, ids);
        const out_t = try h.ws.alloc(.f32, &.{ n_out, k, n_tok });
        try h.run(.{ .matmul_id = .{ .out = out_t, .x = x_t, .w = w_t, .ids = ids_t } });
        const got = try h.read(out_t);
        defer h.gpa.free(got);
        for (0..n_tok) |t| for (0..k) |s| {
            const e: usize = @intCast(ids[t * k + s]);
            const w_e = Tensor.init(w_t.buf, w_t.off + e * w_t.nb[2], dtype, &.{ n_in, n_out });
            const x_t1 = Tensor.init(x_t.buf, x_t.off + t * x_t.nb[2], .f32, &.{ n_in, 1 });
            const single = try h.ws.alloc(.f32, &.{ n_out, 1 });
            try h.run(.{ .matmul = .{ .out = single, .x = x_t1, .w = w_e } });
            const plain = try h.read(single);
            defer h.gpa.free(plain);
            try std.testing.expectEqualSlices(u32, @ptrCast(plain), @ptrCast(got[(t * k + s) * n_out ..][0..n_out]));
        };
    };
}

pub fn testMatmulIdRejects(h: *Harness) !void {
    try h.fresh();
    const w = try h.ws.alloc(.f32, &.{ 32, 5, 3 });
    const x = try h.ws.alloc(.f32, &.{ 32, 1, 2 });
    const out = try h.ws.alloc(.f32, &.{ 5, 2, 2 });
    const ids = try h.i32Tensor(&.{ 2, 2 }, &.{ 0, 1, 2, 1 });
    // Shapes: x with another number of rows than 1 or k, out with another k, a mismatched inner size.
    const x3 = try h.ws.alloc(.f32, &.{ 32, 3, 2 });
    try std.testing.expectError(error.InvalidArgument, h.run(.{ .matmul_id = .{ .out = out, .x = x3, .w = w, .ids = ids } }));
    const out3 = try h.ws.alloc(.f32, &.{ 5, 3, 2 });
    try std.testing.expectError(error.InvalidArgument, h.run(.{ .matmul_id = .{ .out = out3, .x = x, .w = w, .ids = ids } }));
    const x_short = try h.ws.alloc(.f32, &.{ 16, 1, 2 });
    try std.testing.expectError(error.InvalidArgument, h.run(.{ .matmul_id = .{ .out = out, .x = x_short, .w = w, .ids = ids } }));
    try std.testing.expectError(error.InvalidArgument, h.run(.{ .matmul_id = .{ .out = out, .x = x, .w = w, .ids = x } })); // f32 ids
    // The grouping scratch: the right type, `matmulIdMapLen` entries, and room of its own.
    const map_len = backend.matmulIdMapLen(3, 2, 2);
    const map_ok = try h.ws.alloc(.i32, &.{map_len});
    try h.run(.{ .matmul_id = .{ .out = out, .x = x, .w = w, .ids = ids, .map = map_ok } });
    const map_short = try h.ws.alloc(.i32, &.{map_len - 1});
    try std.testing.expectError(error.InvalidArgument, h.run(.{ .matmul_id = .{ .out = out, .x = x, .w = w, .ids = ids, .map = map_short } }));
    const map_f32 = try h.ws.alloc(.f32, &.{map_len});
    try std.testing.expectError(error.InvalidArgument, h.run(.{ .matmul_id = .{ .out = out, .x = x, .w = w, .ids = ids, .map = map_f32 } }));
    const map_2d = try h.ws.alloc(.i32, &.{ map_len / 2, 2 });
    try std.testing.expectError(error.InvalidArgument, h.run(.{ .matmul_id = .{ .out = out, .x = x, .w = w, .ids = ids, .map = map_2d } }));
    for ([_]Tensor{ out, x, ids }) |t| { // scratch inside the output, an input or the ids
        const inside = Tensor.init(t.buf, t.off, .i32, &.{map_len});
        try std.testing.expectError(error.InvalidArgument, h.run(.{ .matmul_id = .{ .out = out, .x = x, .w = w, .ids = ids, .map = inside } }));
    }
    // An expert that does not exist: the CPU checks, a GPU kernel clamps (the ids are not known when the step is encoded).
    if (h.be.kind() == .cpu) {
        for ([_]i32{ 3, -1 }) |bad| {
            const bad_ids = try h.i32Tensor(&.{ 2, 2 }, &.{ 0, 1, bad, 1 });
            try std.testing.expectError(error.InvalidArgument, h.run(.{ .matmul_id = .{ .out = out, .x = x, .w = w, .ids = bad_ids } }));
        }
    }
}

const CombineCase = struct { n: u32, k: u32, n_tok: u32, shared: bool, in_place: bool = false };

pub fn testCombine(h: *Harness) !void {
    const cases = [_]CombineCase{
        .{ .n = 37, .k = 2, .n_tok = 1, .shared = false },
        .{ .n = 256, .k = 8, .n_tok = 3, .shared = false },
        .{ .n = 300, .k = 4, .n_tok = 5, .shared = true },
        .{ .n = 2048, .k = 8, .n_tok = 2, .shared = true, .in_place = true },
        .{ .n = 513, .k = 3, .n_tok = 7, .shared = true, .in_place = true },
        .{ .n = 1, .k = 1, .n_tok = 1, .shared = false },
        .{ .n = 64, .k = 8, .n_tok = 40, .shared = false },
    };
    for (cases) |c| {
        try h.fresh();
        const n: usize = c.n;
        const k: usize = c.k;
        const n_tok: usize = c.n_tok;
        const y = try h.randVec(n * k * n_tok, 1);
        defer h.gpa.free(y);
        const weights = try h.randVec(k * n_tok, 1);
        defer h.gpa.free(weights);
        const shared = try h.randVec(n * n_tok, 1);
        defer h.gpa.free(shared);
        const want = try h.gpa.alloc(f32, n * n_tok);
        defer h.gpa.free(want);
        ref.moeCombine(want, y, weights, if (c.shared) shared else null, n, k, n_tok);

        const y_t = try h.f32Tensor(&.{ c.n, c.k, c.n_tok }, y);
        const w_t = try h.f32Tensor(&.{ c.k, c.n_tok }, weights);
        const shared_t: ?Tensor = if (c.shared) try h.f32Tensor(&.{ c.n, c.n_tok }, shared) else null;
        const out_t = if (c.in_place) shared_t.? else try h.ws.alloc(.f32, &.{ c.n, c.n_tok });
        const guard = try guardOf(h);
        errdefer std.debug.print("moe_combine: n {d}, k {d}, {d} tokens, shared {}, in place {}\n", .{ c.n, c.k, c.n_tok, c.shared, c.in_place });
        try h.run(.{ .moe_combine = .{ .out = out_t, .y = y_t, .weights = w_t, .shared = shared_t } });
        const got = try h.read(out_t);
        defer h.gpa.free(got);
        // The products are rounded and the terms added in the order the op states: the same bits, not just close.
        try std.testing.expectEqualSlices(u32, @ptrCast(want), @ptrCast(got));
        try expectGuard(h, guard);
        const y_after = try h.read(y_t);
        defer h.gpa.free(y_after);
        try std.testing.expectEqualSlices(f32, y, y_after);
    }

    // The output may not overlap the expert outputs or the weights.
    try h.fresh();
    const y_t = try h.ws.alloc(.f32, &.{ 8, 2, 2 });
    const w_t = try h.ws.alloc(.f32, &.{ 2, 2 });
    const inside = Tensor.init(y_t.buf, y_t.off + 8 * 4, .f32, &.{ 8, 2 });
    try std.testing.expectError(error.InvalidArgument, h.run(.{ .moe_combine = .{ .out = inside, .y = y_t, .weights = w_t } }));
    // Shapes: a weight per slot and token, a shared output of the right width.
    const out_t = try h.ws.alloc(.f32, &.{ 8, 2 });
    const w_bad = try h.ws.alloc(.f32, &.{ 3, 2 });
    try std.testing.expectError(error.InvalidArgument, h.run(.{ .moe_combine = .{ .out = out_t, .y = y_t, .weights = w_bad } }));
    const sh_bad = try h.ws.alloc(.f32, &.{ 7, 2 });
    try std.testing.expectError(error.InvalidArgument, h.run(.{ .moe_combine = .{ .out = out_t, .y = y_t, .weights = w_t, .shared = sh_bad } }));
}
