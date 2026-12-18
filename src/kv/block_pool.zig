//! A fixed pool of KV-cache blocks: reference counts plus a free queue ordered by how long ago a block was released
//! (least recently released first), as in vLLM's block pool. The queue is intrusive and doubly linked, so taking a block
//! out of the middle (`touch`) is O(1). A block is in the queue exactly when its count is 0.
//!
//! Block ids are `0 .. n - 1`; there is no reserved null block (see docs/plans/m3-engine.md, 2.2).
const std = @import("std");
const Allocator = std.mem.Allocator;

const none = std.math.maxInt(u32);

const Block = struct {
    refs: u32 = 0,
    /// Neighbours in the free queue; meaningful only while `refs == 0`.
    prev: u32 = none,
    next: u32 = none,
    /// Prefix-cache hash of the block's contents once it is full; kept while the block sits free in the pool so that a
    /// later request can reuse it, and cleared when the block is taken out for new contents.
    hash: ?u64 = null,
};

pub const BlockPool = struct {
    gpa: Allocator,
    blocks: []Block,
    /// The least recently released free block, and the most recently released one.
    head: u32 = none,
    tail: u32 = none,
    n_free: u32,

    /// All `n` blocks start free, in id order.
    pub fn init(gpa: Allocator, n: u32) Allocator.Error!BlockPool {
        const blocks = try gpa.alloc(Block, n);
        var p: BlockPool = .{ .gpa = gpa, .blocks = blocks, .n_free = 0 };
        for (blocks) |*b| b.* = .{};
        for (0..n) |id| p.pushTail(@intCast(id));
        return p;
    }

    pub fn deinit(p: *BlockPool) void {
        p.gpa.free(p.blocks);
        p.* = undefined;
    }

    pub fn nBlocks(p: *const BlockPool) u32 {
        return @intCast(p.blocks.len);
    }

    pub fn nFree(p: *const BlockPool) u32 {
        return p.n_free;
    }

    pub fn refCount(p: *const BlockPool, id: u32) u32 {
        return p.blocks[id].refs;
    }

    pub fn hashOf(p: *const BlockPool, id: u32) ?u64 {
        return p.blocks[id].hash;
    }

    pub fn setHash(p: *BlockPool, id: u32, h: u64) void {
        p.blocks[id].hash = h;
    }

    pub fn clearHash(p: *BlockPool, id: u32) void {
        p.blocks[id].hash = null;
    }

    /// Take the least recently released block; its count becomes 1. Null when none is free.
    pub fn allocate(p: *BlockPool) ?u32 {
        const id = p.head;
        if (id == none) return null;
        p.unlink(id);
        p.blocks[id].refs = 1;
        return id;
    }

    /// Take another reference to a block (a free block leaves the queue). This is how a block gets shared.
    pub fn touch(p: *BlockPool, id: u32) void {
        const b = &p.blocks[id];
        if (b.refs == 0) p.unlink(id);
        b.refs += 1;
    }

    /// Drop a reference; a block nobody holds any more joins the tail of the free queue.
    pub fn release(p: *BlockPool, id: u32) void {
        const b = &p.blocks[id];
        std.debug.assert(b.refs > 0);
        b.refs -= 1;
        if (b.refs == 0) p.pushTail(id);
    }

    fn pushTail(p: *BlockPool, id: u32) void {
        const b = &p.blocks[id];
        b.prev = p.tail;
        b.next = none;
        if (p.tail != none) p.blocks[p.tail].next = id else p.head = id;
        p.tail = id;
        p.n_free += 1;
    }

    fn unlink(p: *BlockPool, id: u32) void {
        const b = &p.blocks[id];
        if (b.prev != none) p.blocks[b.prev].next = b.next else p.head = b.next;
        if (b.next != none) p.blocks[b.next].prev = b.prev else p.tail = b.prev;
        b.prev = none;
        b.next = none;
        p.n_free -= 1;
    }

    /// Check every invariant: the queue links agree in both directions, it holds exactly the blocks with a count of 0,
    /// and `n_free` is its length. For tests and debugging; O(n).
    pub fn verify(p: *const BlockPool) error{Corrupt}!void {
        var seen: u32 = 0;
        var prev: u32 = none;
        var id = p.head;
        while (id != none) : (id = p.blocks[id].next) {
            if (id >= p.blocks.len or seen >= p.blocks.len) return error.Corrupt;
            const b = p.blocks[id];
            if (b.refs != 0 or b.prev != prev) return error.Corrupt;
            prev = id;
            seen += 1;
        }
        if (prev != p.tail or seen != p.n_free) return error.Corrupt;
        var zero: u32 = 0;
        for (p.blocks) |b| zero += @intFromBool(b.refs == 0);
        if (zero != p.n_free) return error.Corrupt;
    }
};

const testing = std.testing;

test "blocks are handed out in id order and reused in release order" {
    var p = try BlockPool.init(testing.allocator, 4);
    defer p.deinit();
    try testing.expectEqual(@as(u32, 4), p.nFree());
    const a = p.allocate().?;
    const b = p.allocate().?;
    const c = p.allocate().?;
    try testing.expectEqual(@as(u32, 0), a);
    try testing.expectEqual(@as(u32, 1), b);
    try testing.expectEqual(@as(u32, 2), c);
    try testing.expectEqual(@as(u32, 1), p.refCount(b));
    // The one released last is taken last: block 3 was never used, so it comes first, then 1, then 0.
    p.release(b);
    p.release(a);
    try testing.expectEqual(@as(u32, 3), p.allocate().?);
    try testing.expectEqual(@as(u32, 1), p.allocate().?);
    try testing.expectEqual(@as(u32, 0), p.allocate().?);
    try testing.expect(p.allocate() == null);
    try testing.expectEqual(@as(u32, 0), p.nFree());
    try p.verify();
}

test "a shared block is free only after every holder released it" {
    var p = try BlockPool.init(testing.allocator, 3);
    defer p.deinit();
    const a = p.allocate().?;
    p.touch(a);
    try testing.expectEqual(@as(u32, 2), p.refCount(a));
    p.release(a);
    try testing.expectEqual(@as(u32, 2), p.nFree());
    p.release(a);
    try testing.expectEqual(@as(u32, 3), p.nFree());
    // Touching a free block takes it out of the middle of the queue.
    p.touch(1);
    try testing.expectEqual(@as(u32, 2), p.nFree());
    try p.verify();
    // The queue is now [2, 0]: block 2 was never used, block 0 was released last.
    try testing.expectEqual(@as(u32, 2), p.allocate().?);
    try testing.expectEqual(@as(u32, 0), p.allocate().?);
    try testing.expect(p.allocate() == null);
    p.release(1);
    try testing.expectEqual(@as(u32, 1), p.allocate().?);
}

test "a hash stays on the block while it is shared or free until it is cleared" {
    var p = try BlockPool.init(testing.allocator, 3);
    defer p.deinit();
    const a = p.allocate().?;
    try testing.expectEqual(@as(?u64, null), p.hashOf(a));
    p.setHash(a, 0xabc);
    p.touch(a);
    p.release(a);
    p.release(a);
    try testing.expectEqual(@as(u32, 3), p.nFree());
    try testing.expectEqual(@as(?u64, 0xabc), p.hashOf(a)); // still cached
    // The free block in the middle of the queue keeps its hash while another block is taken out.
    _ = p.allocate().?;
    try testing.expectEqual(@as(?u64, 0xabc), p.hashOf(a));
    p.clearHash(a);
    try testing.expectEqual(@as(?u64, null), p.hashOf(a));
    try p.verify();
}

test "an empty pool never allocates" {
    var p = try BlockPool.init(testing.allocator, 0);
    defer p.deinit();
    try testing.expect(p.allocate() == null);
    try p.verify();
}

test "random operations keep the pool consistent with a plain model" {
    const n = 24;
    var p = try BlockPool.init(testing.allocator, n);
    defer p.deinit();
    var prng = std.Random.DefaultPrng.init(99);
    const rng = prng.random();
    var refs: [n]u32 = @splat(0);
    // Free order as the model sees it: ids in the order they were released (initially all, ascending).
    var order: std.ArrayList(u32) = .empty;
    defer order.deinit(testing.allocator);
    for (0..n) |i| try order.append(testing.allocator, @intCast(i));
    for (0..20000) |_| {
        switch (rng.uintLessThan(u8, 3)) {
            0 => { // allocate
                const got = p.allocate();
                if (order.items.len == 0) {
                    try testing.expect(got == null);
                } else {
                    const want = order.orderedRemove(0);
                    try testing.expectEqual(want, got.?);
                    refs[want] = 1;
                }
            },
            1 => { // touch a random block
                const id = rng.uintLessThan(u32, n);
                p.touch(id);
                if (refs[id] == 0) {
                    const at = std.mem.indexOfScalar(u32, order.items, id).?;
                    _ = order.orderedRemove(at);
                }
                refs[id] += 1;
            },
            else => { // release a random held block
                const id = rng.uintLessThan(u32, n);
                if (refs[id] == 0) continue;
                p.release(id);
                refs[id] -= 1;
                if (refs[id] == 0) try order.append(testing.allocator, id);
            },
        }
        try p.verify();
        try testing.expectEqual(@as(u32, @intCast(order.items.len)), p.nFree());
        for (refs, 0..) |r, id| try testing.expectEqual(r, p.refCount(@intCast(id)));
    }
}
