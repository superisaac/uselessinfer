//! Row gather, gated activation and residual add.
const std = @import("std");
const quant = @import("../../quant/formats.zig");
const backend = @import("../backend.zig");
const common = @import("common.zig");

const require = common.require;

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

pub fn actMul(o: common.Payload("act_mul")) common.Error!void {
    try require(contiguousF32(o.out) and contiguousF32(o.gate) and contiguousF32(o.up));
    try require(std.mem.eql(u32, &o.out.ne, &o.gate.ne) and std.mem.eql(u32, &o.out.ne, &o.up.ne));
    const n = o.out.nelements();
    const out = o.out.f32s();
    const gate = o.gate.f32s();
    const up = o.up.f32s();
    switch (o.act) {
        .silu => for (0..n) |i| {
            out[i] = gate[i] / (1 + @exp(-gate[i])) * up[i];
        },
        .gelu => for (0..n) |i| {
            const g = gate[i];
            out[i] = 0.5 * g * (1 + std.math.tanh(0.7978845608028654 * (g + 0.044715 * g * g * g))) * up[i];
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
