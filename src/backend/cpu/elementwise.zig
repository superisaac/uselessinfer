//! Row gather, gated activation and residual add.
const std = @import("std");
const quant = @import("../../quant/formats.zig");
const simd = @import("../../core/simd.zig");
const backend = @import("../backend.zig");
const common = @import("common.zig");

const require = common.require;
const Context = common.Context;

pub fn getRows(o: common.Payload("get_rows")) common.Error!void {
    const table = o.table;
    const ids = o.ids;
    const out = o.out;
    try require(ids.dtype == .i32 and ids.nb[0] == 4 and ids.nrows() == 1);
    try require(out.dtype == .f32 and out.nb[0] == 4 and table.dtype != .i32);
    try require(out.ne[0] == table.ne[0] and out.ne[1] == ids.ne[0]);
    try require(out.ne[2] == 1 and out.ne[3] == 1 and table.ne[2] == 1 and table.ne[3] == 1);
    const fmt = quant.get(table.dtype);
    const idp = ids.i32s();
    for (0..ids.ne[0]) |i| {
        const id = idp[i];
        try require(id >= 0 and id < table.ne[1]);
        fmt.dequantRow(table.row(@intCast(id), 0, 0), out.rowF32(i, 0, 0), table.ne[0]);
    }
}

fn contiguousF32(t: backend.Tensor) bool {
    return t.dtype == .f32 and t.isContiguous();
}

/// Elements per chunk when a large activation is spread over the threads (a multiple of every vector length).
const act_chunk = 8192;

const ActJob = struct {
    out: [*]f32,
    gate: [*]const f32,
    up: [*]const f32,
    n: usize,
    act: backend.Act,

    fn run(j: ActJob, chunk: usize) void {
        const start = chunk * act_chunk;
        const len = @min(act_chunk, j.n - start);
        actMulVector(j.act, j.out[start..][0..len], j.gate[start..][0..len], j.up[start..][0..len]);
    }
};

/// `out = act(gate) * up` with vectors. Both functions are the logistic function times `gate` (silu(g) = g / (1 + e^-g),
/// and the tanh form of gelu equals g / (1 + e^-2u) with u = sqrt(2/pi) (g + 0.044715 g^3)), so one vector `exp` serves
/// both. The tail is padded to a whole vector, so every element goes through the same arithmetic wherever it sits.
const gelu_scale: f32 = 2 * 0.7978845608028654; // 2 * sqrt(2 / pi)
const gelu_cubic: f32 = 0.044715;

fn actMulVector(act: backend.Act, out: []f32, gate: []const f32, up: []const f32) void {
    const L = simd.f32_lanes;
    const V = @Vector(L, f32);
    const one: V = @splat(1);
    const two_sqrt_2_over_pi: V = @splat(gelu_scale);
    const cubic: V = @splat(gelu_cubic);
    var i: usize = 0;
    while (i < out.len) : (i += L) {
        const rem = @min(L, out.len - i);
        var g_lanes: [L]f32 = @splat(0);
        var u_lanes: [L]f32 = @splat(0);
        @memcpy(g_lanes[0..rem], gate[i..][0..rem]);
        @memcpy(u_lanes[0..rem], up[i..][0..rem]);
        const g: V = g_lanes;
        const u: V = u_lanes;
        const z = switch (act) {
            .silu => g,
            .gelu => two_sqrt_2_over_pi * (g + cubic * g * g * g),
        };
        const r: [L]f32 = g / (one + simd.expV(L, -z)) * u;
        @memcpy(out[i..][0..rem], r[0..rem]);
    }
}

pub fn actMul(cx: *const Context, o: common.Payload("act_mul")) common.Error!void {
    try require(contiguousF32(o.out) and contiguousF32(o.gate) and contiguousF32(o.up));
    try require(std.mem.eql(u32, &o.out.ne, &o.gate.ne) and std.mem.eql(u32, &o.out.ne, &o.up.ne));
    const n = o.out.nelements();
    const out = o.out.f32s();
    const gate = o.gate.f32s();
    const up = o.up.f32s();
    if (cx.simd) {
        const job: ActJob = .{ .out = out, .gate = gate, .up = up, .n = n, .act = o.act };
        cx.parallelFor(common.ceilDiv(n, act_chunk), job, ActJob.run);
        return;
    }
    switch (o.act) {
        // The same arithmetic as the vector kernels: the gelu tanh approximation written as a sigmoid.
        .silu => for (0..n) |i| {
            out[i] = gate[i] / (1 + simd.expf(-gate[i])) * up[i];
        },
        .gelu => for (0..n) |i| {
            const g = gate[i];
            out[i] = g / (1 + simd.expf(-gelu_scale * (g + gelu_cubic * g * g * g))) * up[i];
        },
    }
}

pub fn add(o: common.Payload("add")) common.Error!void {
    try require(contiguousF32(o.out) and contiguousF32(o.a) and contiguousF32(o.b));
    try require(std.mem.eql(u32, &o.out.ne, &o.a.ne) and std.mem.eql(u32, &o.out.ne, &o.b.ne));
    const out = o.out.f32s();
    const a = o.a.f32s();
    const b = o.b.f32s();
    for (0..o.out.nelements()) |i| out[i] = a[i] + b[i];
}
