//! Scalar reference matmul: every weight row is dotted with every activation row.
const quant = @import("../../quant/formats.zig");
const common = @import("common.zig");

const require = common.require;

pub fn run(o: common.Payload("matmul")) common.Error!void {
    const x = o.x;
    const w = o.w;
    const out = o.out;
    try require(x.dtype == .f32 and out.dtype == .f32 and w.dtype != .i32);
    try require(x.nb[0] == 4 and out.nb[0] == 4);
    try require(w.ne[2] == 1 and w.ne[3] == 1);
    try require(x.ne[0] == w.ne[0] and out.ne[0] == w.ne[1]);
    try require(x.ne[1] == out.ne[1] and x.ne[2] == 1 and x.ne[3] == 1 and out.ne[2] == 1 and out.ne[3] == 1);

    const fmt = quant.get(w.dtype);
    for (0..w.ne[1]) |r| {
        const wrow = w.row(r, 0, 0);
        for (0..x.ne[1]) |t| out.rowF32(t, 0, 0)[r] = fmt.dotF32(wrow, x.rowF32(t, 0, 0), w.ne[0]);
    }
}
