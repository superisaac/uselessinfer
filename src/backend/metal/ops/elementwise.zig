//! get_rows, act_mul and add on the GPU.
const std = @import("std");
const backend = @import("../../backend.zig");
const params = @import("../params.zig");
const encode = @import("../encode.zig");

const Encoder = encode.Encoder;
const Error = backend.Error;
const Op = backend.Op;
const Tensor = backend.Tensor;
const require = encode.require;
const Payload = encode.Payload;

fn contiguousF32(t: Tensor) bool {
    return t.dtype == .f32 and t.isContiguous();
}

pub fn supportsGetRows(o: Payload(.get_rows)) bool {
    return o.ids.dtype == .i32 and o.out.dtype == .f32 and o.out.nb[0] == 4 and o.table.dtype != .i32 and o.table.dtype != .q8_k;
}

pub fn getRows(e: *Encoder, o: Payload(.get_rows)) Error!void {
    const table = o.table;
    const ids = o.ids;
    const out = o.out;
    try require(ids.dtype == .i32 and ids.nb[0] == 4 and ids.nrows() == 1);
    try require(out.dtype == .f32 and out.nb[0] == 4 and table.dtype != .i32);
    try require(out.ne[0] == table.ne[0] and out.ne[1] == ids.ne[0]);
    try require(out.ne[2] == 1 and out.ne[3] == 1 and table.ne[2] == 1 and table.ne[3] == 1);
    // The ids are step inputs written by the host, so they can be checked here, before anything runs.
    const idp = ids.i32s();
    for (0..ids.ne[0]) |i| try require(idp[i] >= 0 and idp[i] < table.ne[1]);
    if (ids.ne[0] == 0) return;

    _ = try e.use("get_rows", &.{params.fc(.dtype, @intFromEnum(table.dtype))});
    e.bind(0, table);
    e.bind(1, ids);
    e.bind(2, out);
    e.args(3, params.GetRows{
        .ne0 = table.ne[0],
        .n_ids = ids.ne[0],
        .table_nb1 = @intCast(table.nb[1]),
        .out_nb1 = @intCast(out.nb[1]),
    });
    e.dispatch(.{ .x = encode.ceilDiv(table.ne[0], 256), .y = ids.ne[0] }, .{ .x = 256 });
}

pub fn supportsActMul(o: Payload(.act_mul)) bool {
    return contiguousF32(o.out) and contiguousF32(o.gate) and contiguousF32(o.up);
}

pub fn actMul(e: *Encoder, o: Payload(.act_mul)) Error!void {
    try require(contiguousF32(o.out) and contiguousF32(o.gate) and contiguousF32(o.up));
    try require(std.mem.eql(u32, &o.out.ne, &o.gate.ne) and std.mem.eql(u32, &o.out.ne, &o.up.ne));
    const n = try encode.u32Of(o.out.nelements());
    if (n == 0) return;
    _ = try e.use("act_mul", &.{});
    e.bind(0, o.gate);
    e.bind(1, o.up);
    e.bind(2, o.out);
    e.args(3, params.Elementwise{ .n = n, .act = if (o.act == .silu) 0 else 1 });
    e.dispatch(.{ .x = encode.ceilDiv(n, 256) }, .{ .x = 256 });
}

pub fn supportsAdd(o: Payload(.add)) bool {
    return contiguousF32(o.out) and contiguousF32(o.a) and contiguousF32(o.b);
}

pub fn add(e: *Encoder, o: Payload(.add)) Error!void {
    try require(contiguousF32(o.out) and contiguousF32(o.a) and contiguousF32(o.b));
    try require(std.mem.eql(u32, &o.out.ne, &o.a.ne) and std.mem.eql(u32, &o.out.ne, &o.b.ne));
    const n = try encode.u32Of(o.out.nelements());
    if (n == 0) return;
    _ = try e.use("add", &.{});
    e.bind(0, o.a);
    e.bind(1, o.b);
    e.bind(2, o.out);
    e.args(3, params.Elementwise{ .n = n, .act = 0 });
    e.dispatch(.{ .x = encode.ceilDiv(n, 256) }, .{ .x = 256 });
}
