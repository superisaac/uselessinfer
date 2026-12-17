//! Which ops of a submit may overlap on the GPU. The encoder dispatches concurrently (a dispatch may start before the
//! ones before it have finished), so an op that reads what an earlier one writes, or writes what an earlier one reads or
//! writes, needs a barrier first; ops that touch disjoint memory (the three projections of attention, the two of a
//! gated FFN, the experts of a mixture) run side by side. The memory of an op is known from its tensors alone: a range
//! of bytes of a buffer for each, at the granularity of whole tensors.
const std = @import("std");
const backend = @import("../backend.zig");

const Op = backend.Op;
const Tensor = backend.Tensor;

/// Bytes `lo .. hi` of one buffer.
pub const Range = struct {
    buf: *anyopaque,
    lo: usize,
    hi: usize,

    pub fn overlaps(a: Range, b: Range) bool {
        return a.buf == b.buf and a.lo < b.hi and b.lo < a.hi;
    }

    /// The bytes a tensor covers, from its first to one past its last, with any strides; null when it has no element
    /// (or no device memory).
    pub fn of(t: Tensor) ?Range {
        const handle = t.buf.handle orelse return null;
        for (t.ne) |n| if (n == 0) return null;
        const last = (t.ne[1] - 1) * t.nb[1] + (t.ne[2] - 1) * t.nb[2] + (t.ne[3] - 1) * t.nb[3] + t.dtype.rowBytes(t.ne[0]);
        return .{ .buf = handle, .lo = t.off, .hi = t.off + last };
    }
};

/// What one op reads and what it writes.
pub const Access = struct {
    reads: [8]Range = undefined,
    n_reads: usize = 0,
    writes: [4]Range = undefined,
    n_writes: usize = 0,

    fn read(a: *Access, t: Tensor) void {
        if (Range.of(t)) |r| {
            a.reads[a.n_reads] = r;
            a.n_reads += 1;
        }
    }

    fn write(a: *Access, t: Tensor) void {
        if (Range.of(t)) |r| {
            a.writes[a.n_writes] = r;
            a.n_writes += 1;
        }
    }

    /// An op that updates a tensor in place both reads and writes it.
    fn update(a: *Access, t: Tensor) void {
        a.read(t);
        a.write(t);
    }

    /// The cache an op names is taken whole: which slots it touches is not known before the step runs.
    pub fn of(op: *const Op) Access {
        var a: Access = .{};
        switch (op.*) {
            .get_rows => |o| {
                a.read(o.table);
                a.read(o.ids);
                a.write(o.out);
            },
            .rmsnorm => |o| {
                a.read(o.x);
                if (o.w) |w| a.read(w);
                a.write(o.out);
            },
            .matmul => |o| {
                a.read(o.x);
                a.read(o.w);
                a.write(o.out);
            },
            .rope => |o| {
                a.read(o.pos);
                a.update(o.q);
                a.update(o.k);
            },
            .kv_write => |o| {
                a.read(o.k);
                a.read(o.v);
                a.read(o.slots);
                a.write(o.kv.k);
                a.write(o.kv.v);
            },
            .attention => |o| {
                a.read(o.q);
                a.read(o.kv.k);
                a.read(o.kv.v);
                a.read(o.meta.q_start);
                a.read(o.meta.ctx_len);
                a.read(o.meta.block_table);
                a.write(o.out);
            },
            .act_mul => |o| {
                a.read(o.gate);
                a.read(o.up);
                a.write(o.out);
            },
            .add => |o| {
                a.read(o.a);
                a.read(o.b);
                a.write(o.out);
            },
            .moe_route => |o| {
                a.read(o.logits);
                a.write(o.ids);
                a.write(o.weights);
            },
            .matmul_id => |o| {
                a.read(o.x);
                a.read(o.w);
                a.read(o.ids);
                a.write(o.out);
                // The pairs grouped by expert are scratch that the op both writes and reads.
                if (o.map) |m| a.update(m);
            },
            .moe_combine => |o| {
                a.read(o.y);
                a.read(o.weights);
                if (o.shared) |s| a.read(s);
                a.write(o.out);
            },
        }
        return a;
    }
};

/// The memory the ops since the last barrier have read and written.
pub const Tracker = struct {
    const cap = 48;

    reads: [cap]Range = undefined,
    n_reads: usize = 0,
    writes: [cap]Range = undefined,
    n_writes: usize = 0,

    /// Whether an op with access `a` has to wait for the ops recorded so far: it reads what one of them writes, or
    /// writes what one of them reads or writes (or the lists are full, which is treated as a conflict).
    pub fn needsBarrier(t: *const Tracker, a: Access) bool {
        if (t.n_reads + a.n_reads > cap or t.n_writes + a.n_writes > cap) return true;
        for (a.reads[0..a.n_reads]) |r| {
            for (t.writes[0..t.n_writes]) |w| if (r.overlaps(w)) return true;
        }
        for (a.writes[0..a.n_writes]) |w| {
            for (t.writes[0..t.n_writes]) |x| if (w.overlaps(x)) return true;
            for (t.reads[0..t.n_reads]) |x| if (w.overlaps(x)) return true;
        }
        return false;
    }

    pub fn record(t: *Tracker, a: Access) void {
        @memcpy(t.reads[t.n_reads..][0..a.n_reads], a.reads[0..a.n_reads]);
        t.n_reads += a.n_reads;
        @memcpy(t.writes[t.n_writes..][0..a.n_writes], a.writes[0..a.n_writes]);
        t.n_writes += a.n_writes;
    }

    /// A barrier was issued: everything before it is done.
    pub fn clear(t: *Tracker) void {
        t.n_reads = 0;
        t.n_writes = 0;
    }
};

// ---- tests -----------------------------------------------------------------------------------------------------

const testing = std.testing;
const Buffer = @import("../../core/tensor.zig").Buffer;

var fake_a: u8 = 0;
var fake_b: u8 = 0;

fn fakeBuffer(which: *u8) Buffer {
    return .{ .host = null, .len = 1 << 20, .handle = which };
}

/// A float tensor of `n` elements at byte offset `off` of the buffer.
fn tensor(buf: *const Buffer, off: usize, n: u32) Tensor {
    return Tensor.init(buf, off, .f32, &.{n});
}

test "ranges overlap only within one buffer and only where their bytes meet" {
    const a = fakeBuffer(&fake_a);
    const b = fakeBuffer(&fake_b);
    const r = Range.of(tensor(&a, 100, 10)).?; // bytes 100 .. 140
    try testing.expectEqual(@as(usize, 140), r.hi);
    try testing.expect(r.overlaps(Range.of(tensor(&a, 139, 1)).?));
    try testing.expect(!r.overlaps(Range.of(tensor(&a, 140, 4)).?)); // starts where r ends
    try testing.expect(!r.overlaps(Range.of(tensor(&a, 60, 10)).?)); // ends where r starts
    try testing.expect(!r.overlaps(Range.of(tensor(&b, 100, 10)).?)); // another buffer
    try testing.expect(Range.of(tensor(&a, 0, 0)) == null);
}

test "the range of a strided tensor is its hull, and of a quantized one whole blocks" {
    const a = fakeBuffer(&fake_a);
    // 2 rows of 4 floats, 64 bytes apart: the last byte is 64 + 16 after the first.
    var t = Tensor.init(&a, 8, .f32, &.{ 4, 2 });
    t.nb[1] = 64;
    const r = Range.of(t).?;
    try testing.expectEqual(@as(usize, 8), r.lo);
    try testing.expectEqual(@as(usize, 8 + 64 + 16), r.hi);
    const q = Tensor.init(&a, 0, .q8_0, &.{ 64, 3 }); // 3 rows of 2 blocks of 34 bytes
    try testing.expectEqual(@as(usize, 3 * 68), Range.of(q).?.hi);
}

fn matmulOp(buf: *const Buffer, x: usize, w: usize, out: usize) Op {
    return .{ .matmul = .{ .x = tensor(buf, x, 16), .w = tensor(buf, w, 16), .out = tensor(buf, out, 16) } };
}

test "an op that reads what an earlier one wrote waits; so does one that overwrites what was read or written" {
    const a = fakeBuffer(&fake_a);
    var t: Tracker = .{};
    const first = Access.of(&matmulOp(&a, 0, 1000, 2000)); // reads 0 and 1000, writes 2000
    try testing.expect(!t.needsBarrier(first));
    t.record(first);

    // Reads the output of the first (RAW).
    try testing.expect(t.needsBarrier(Access.of(&matmulOp(&a, 2000, 3000, 4000))));
    // Overwrites the input of the first (WAR).
    try testing.expect(t.needsBarrier(Access.of(&matmulOp(&a, 5000, 6000, 0))));
    // Writes the output of the first again (WAW).
    try testing.expect(t.needsBarrier(Access.of(&matmulOp(&a, 5000, 6000, 2000))));
    // Shares only an input, which is no conflict: the projections of one activation.
    try testing.expect(!t.needsBarrier(Access.of(&matmulOp(&a, 0, 7000, 8000))));
    // Disjoint from everything.
    try testing.expect(!t.needsBarrier(Access.of(&matmulOp(&a, 9000, 10000, 11000))));

    t.clear();
    try testing.expect(!t.needsBarrier(Access.of(&matmulOp(&a, 2000, 3000, 4000))));
}

test "an op that updates a tensor in place conflicts with both readers and writers of it" {
    const a = fakeBuffer(&fake_a);
    var t: Tracker = .{};
    const rope: Op = .{ .rope = .{ .q = tensor(&a, 0, 16), .k = tensor(&a, 100, 16), .pos = tensor(&a, 200, 4), .p = undefined } };
    const acc = Access.of(&rope);
    try testing.expectEqual(@as(usize, 3), acc.n_reads);
    try testing.expectEqual(@as(usize, 2), acc.n_writes);
    t.record(acc);
    // A matmul that reads q after it was rotated has to wait; one that only reads the positions need not.
    try testing.expect(t.needsBarrier(Access.of(&matmulOp(&a, 0, 1000, 2000))));
    try testing.expect(!t.needsBarrier(Access.of(&matmulOp(&a, 200, 1000, 2000))));
}

test "full lists force a barrier" {
    const a = fakeBuffer(&fake_a);
    var t: Tracker = .{};
    var i: usize = 0;
    while (i < Tracker.cap) : (i += 1) {
        const acc = Access.of(&matmulOp(&a, i * 4096, i * 4096 + 1024, i * 4096 + 2048));
        if (t.needsBarrier(acc)) break;
        t.record(acc);
    }
    try testing.expect(i < Tracker.cap);
    try testing.expect(i > 4);
}

test "kv_write writes, and attention reads, the whole of both caches" {
    const a = fakeBuffer(&fake_a);
    const kv: backend.KVLayer = .{ .k = tensor(&a, 0, 64), .v = tensor(&a, 1000, 64), .block_size = 16 };
    const meta: backend.AttnMeta = .{ .n_seqs = 1, .q_start = tensor(&a, 7000, 2), .ctx_len = tensor(&a, 7100, 1), .block_table = tensor(&a, 7200, 4) };
    const write: Op = .{ .kv_write = .{ .kv = kv, .k = tensor(&a, 2000, 16), .v = tensor(&a, 3000, 16), .slots = tensor(&a, 4000, 4) } };
    const attn: Op = .{ .attention = .{ .out = tensor(&a, 5000, 16), .q = tensor(&a, 6000, 16), .kv = kv, .meta = meta, .scale = 1 } };
    // Either cache alone is reason enough: a read of a slot in the middle of it waits for kv_write, a write of one for
    // attention.
    for ([_]usize{ 0, 1000 }) |cache| {
        var after_write: Tracker = .{};
        after_write.record(Access.of(&write));
        try testing.expect(after_write.needsBarrier(Access.of(&matmulOp(&a, cache + 128, 20000, 21000))));
        var after_attention: Tracker = .{};
        after_attention.record(Access.of(&attn));
        try testing.expect(after_attention.needsBarrier(Access.of(&matmulOp(&a, 20000, 21000, cache + 128))));
    }
}

fn idTensor(buf: *const Buffer, off: usize, n: u32) Tensor {
    return Tensor.init(buf, off, .i32, &.{n});
}

/// A `matmul_id` of the activation at byte 2000 with the experts at `w`, for the ids at byte 100.
fn idOp(buf: *const Buffer, w: usize, out: usize, map: ?usize) Op {
    return .{ .matmul_id = .{
        .out = tensor(buf, out, 16),
        .x = tensor(buf, 2000, 16),
        .w = tensor(buf, w, 16),
        .ids = idTensor(buf, 100, 8),
        .map = if (map) |m| idTensor(buf, m, 8) else null,
    } };
}

/// A `moe_route` of the logits at byte 300 into the ids at byte 100 and their weights at byte 200.
fn routeOp(buf: *const Buffer) Op {
    return .{ .moe_route = .{ .ids = idTensor(buf, 100, 8), .weights = tensor(buf, 200, 8), .logits = tensor(buf, 300, 16), .p = undefined } };
}

test "the expert ops read their inputs and write their outputs; the scratch of matmul_id is both" {
    const a = fakeBuffer(&fake_a);
    const route = Access.of(&routeOp(&a));
    try testing.expectEqual(@as(usize, 1), route.n_reads); // the logits
    try testing.expectEqual(@as(usize, 2), route.n_writes); // the ids and their weights

    const plain = Access.of(&idOp(&a, 3000, 5000, null));
    try testing.expectEqual(@as(usize, 3), plain.n_reads); // x, the experts, the ids
    try testing.expectEqual(@as(usize, 1), plain.n_writes);
    const grouped = Access.of(&idOp(&a, 3000, 5000, 7000));
    try testing.expectEqual(@as(usize, 4), grouped.n_reads);
    try testing.expectEqual(@as(usize, 2), grouped.n_writes);

    var combine: Op = .{ .moe_combine = .{ .out = tensor(&a, 9000, 16), .y = tensor(&a, 5000, 16), .weights = tensor(&a, 200, 8), .shared = null } };
    const without = Access.of(&combine);
    try testing.expectEqual(@as(usize, 2), without.n_reads);
    try testing.expectEqual(@as(usize, 1), without.n_writes);
    combine.moe_combine.shared = tensor(&a, 9000, 16);
    const with = Access.of(&combine);
    try testing.expectEqual(@as(usize, 3), with.n_reads);
    try testing.expectEqual(@as(usize, 1), with.n_writes);
}

test "the expert products wait for the router, and share a scratch only when they wait for each other" {
    const a = fakeBuffer(&fake_a);
    var t: Tracker = .{};
    t.record(Access.of(&routeOp(&a)));
    // The ids (and the weights, for the combination) are what the router writes.
    try testing.expect(t.needsBarrier(Access.of(&idOp(&a, 3000, 5000, null))));
    const combine: Op = .{ .moe_combine = .{ .out = tensor(&a, 9000, 16), .y = tensor(&a, 5000, 16), .weights = tensor(&a, 200, 8), .shared = null } };
    try testing.expect(t.needsBarrier(Access.of(&combine)));

    // After the barrier the gate and up products run side by side: they share the input and the ids, nothing else...
    t.clear();
    t.record(Access.of(&idOp(&a, 3000, 5000, 7000)));
    try testing.expect(!t.needsBarrier(Access.of(&idOp(&a, 4000, 6000, 8000))));
    try testing.expect(!t.needsBarrier(Access.of(&idOp(&a, 4000, 6000, null))));
    // ... unless they write the same scratch, or one reads what the other wrote.
    try testing.expect(t.needsBarrier(Access.of(&idOp(&a, 4000, 6000, 7000))));
    try testing.expect(t.needsBarrier(Access.of(&matmulOp(&a, 5000, 20000, 21000))));
    // The combination reads what the products wrote, and nothing else of it.
    try testing.expect(t.needsBarrier(Access.of(&combine)));
    const elsewhere: Op = .{ .moe_combine = .{ .out = tensor(&a, 9000, 16), .y = tensor(&a, 11000, 16), .weights = tensor(&a, 12000, 8), .shared = null } };
    try testing.expect(!t.needsBarrier(Access.of(&elsewhere)));
}

test "a combination in place waits for the shared block it adds to" {
    const a = fakeBuffer(&fake_a);
    var t: Tracker = .{};
    t.record(Access.of(&matmulOp(&a, 0, 1000, 9000))); // the shared block writes the output
    const in_place: Op = .{ .moe_combine = .{ .out = tensor(&a, 9000, 16), .y = tensor(&a, 5000, 16), .weights = tensor(&a, 200, 8), .shared = tensor(&a, 9000, 16) } };
    try testing.expect(t.needsBarrier(Access.of(&in_place)));
    t.clear();
    t.record(Access.of(&in_place));
    // Whatever reads the sum waits, and a later step's shared block may not overwrite it unnoticed.
    try testing.expect(t.needsBarrier(Access.of(&matmulOp(&a, 9000, 20000, 21000))));
    try testing.expect(t.needsBarrier(Access.of(&matmulOp(&a, 0, 1000, 9000))));
}
