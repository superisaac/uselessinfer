//! Block accounting of the KV cache, on the scheduler side: which blocks each sequence holds, group by group.
//!
//! A sequence has one block table per KV group. Tables are append-only (position `p` lives in entry `p / block_size`);
//! a sliding-window group additionally releases the entries that fell out of the window (`trim`), which then read as 0
//! on the device (entries outside the attended range are never read; docs/plans/m3-engine.md, 2.2). All of the work is
//! done on host integers: nothing here touches the cache memory itself.
const std = @import("std");
const Allocator = std.mem.Allocator;
const BlockPool = @import("block_pool.zig").BlockPool;

pub const SeqId = u32;

pub const GroupConfig = struct {
    block_size: u32,
    n_blocks: u32,
    /// Sliding-window length; 0 for full attention.
    window: u32,
    /// Table entries needed to cover the longest sequence; sizes the tables up front (no growth during steps).
    table_len: u32,
};

pub const Table = struct {
    blocks: std.ArrayList(u32) = .empty,
    /// Entries below this index were released by the window.
    first_live: u32 = 0,
};

/// Called with a block that still carries a prefix-cache hash just before the pool hands it out for new contents
/// (see `cache.zig`: the cache drops the block from its index and lets the tiers keep the contents).
pub const Evict = struct {
    ctx: *anyopaque,
    f: *const fn (ctx: *anyopaque, group: usize, block: u32) void,
};

pub const Manager = struct {
    gpa: Allocator,
    cfgs: []GroupConfig,
    pools: []BlockPool,
    /// `tables[seq * n_groups + group]`.
    tables: []Table,
    open_seqs: []bool,
    evict: ?Evict = null,

    pub fn init(gpa: Allocator, cfgs: []const GroupConfig, max_seqs: u32) Allocator.Error!Manager {
        var m: Manager = .{
            .gpa = gpa,
            .cfgs = try gpa.dupe(GroupConfig, cfgs),
            .pools = undefined,
            .tables = undefined,
            .open_seqs = undefined,
        };
        errdefer gpa.free(m.cfgs);
        m.pools = try gpa.alloc(BlockPool, cfgs.len);
        errdefer gpa.free(m.pools);
        var made: usize = 0;
        errdefer for (m.pools[0..made]) |*p| p.deinit();
        for (cfgs) |c| {
            m.pools[made] = try BlockPool.init(gpa, c.n_blocks);
            made += 1;
        }
        m.tables = try gpa.alloc(Table, cfgs.len * max_seqs);
        errdefer gpa.free(m.tables);
        @memset(m.tables, .{});
        var tabled: usize = 0;
        errdefer for (m.tables[0..tabled]) |*t| t.blocks.deinit(gpa);
        for (m.tables, 0..) |*t, i| {
            try t.blocks.ensureTotalCapacityPrecise(gpa, cfgs[i % cfgs.len].table_len);
            tabled += 1;
        }
        m.open_seqs = try gpa.alloc(bool, max_seqs);
        @memset(m.open_seqs, false);
        return m;
    }

    pub fn deinit(m: *Manager) void {
        for (m.tables) |*t| t.blocks.deinit(m.gpa);
        for (m.pools) |*p| p.deinit();
        m.gpa.free(m.tables);
        m.gpa.free(m.pools);
        m.gpa.free(m.cfgs);
        m.gpa.free(m.open_seqs);
        m.* = undefined;
    }

    pub fn nGroups(m: *const Manager) usize {
        return m.cfgs.len;
    }

    pub fn table(m: *const Manager, seq: SeqId, g: usize) *Table {
        return &m.tables[@as(usize, seq) * m.cfgs.len + g];
    }

    /// Claim a sequence slot; null when all `max_seqs` are in use.
    pub fn open(m: *Manager) ?SeqId {
        for (m.open_seqs, 0..) |*used, i| {
            if (!used.*) {
                used.* = true;
                return @intCast(i);
            }
        }
        return null;
    }

    /// Release every block of the sequence (newest first) and its slot.
    pub fn close(m: *Manager, seq: SeqId) void {
        std.debug.assert(m.open_seqs[seq]);
        for (0..m.cfgs.len) |g| {
            const t = m.table(seq, g);
            var i = t.blocks.items.len;
            while (i > t.first_live) {
                i -= 1;
                m.pools[g].release(t.blocks.items[i]);
            }
            t.blocks.clearRetainingCapacity();
            t.first_live = 0;
        }
        m.open_seqs[seq] = false;
    }

    /// Blocks needed to cover `n_tokens` positions of group `g`.
    pub fn blocksFor(m: *const Manager, g: usize, n_tokens: u32) u32 {
        const bs = m.cfgs[g].block_size;
        return (n_tokens + bs - 1) / bs;
    }

    /// Entries of the sequence's table in group `g` (released ones included).
    pub fn tableLen(m: *const Manager, seq: SeqId, g: usize) u32 {
        return @intCast(m.table(seq, g).blocks.items.len);
    }

    /// Blocks the sequence holds in group `g`.
    pub fn liveBlocks(m: *const Manager, seq: SeqId, g: usize) u32 {
        const t = m.table(seq, g);
        return @intCast(t.blocks.items.len - t.first_live);
    }

    pub fn freeBlocks(m: *const Manager, g: usize) u32 {
        return m.pools[g].nFree();
    }

    /// Can the tables of `seq` be extended to cover positions `0 .. n_tokens` in every group?
    pub fn canGrow(m: *const Manager, seq: SeqId, n_tokens: u32) bool {
        for (0..m.cfgs.len) |g| {
            const have = m.tableLen(seq, g);
            const want = m.blocksFor(g, n_tokens);
            if (want > m.cfgs[g].table_len) return false;
            if (want > have and want - have > m.pools[g].nFree()) return false;
        }
        return true;
    }

    /// The least recently released block of group `g`, for new contents; null when none is free.
    pub fn take(m: *Manager, g: usize) ?u32 {
        const id = m.pools[g].allocate() orelse return null;
        if (m.evict) |e| if (m.pools[g].hashOf(id) != null) e.f(e.ctx, g, id);
        return id;
    }

    /// Extend the tables to cover positions `0 .. n_tokens` in every group, or change nothing.
    pub fn grow(m: *Manager, seq: SeqId, n_tokens: u32) error{OutOfBlocks}!void {
        if (!m.canGrow(seq, n_tokens)) return error.OutOfBlocks;
        for (0..m.cfgs.len) |g| {
            const t = m.table(seq, g);
            const want = m.blocksFor(g, n_tokens);
            while (t.blocks.items.len < want) t.blocks.appendAssumeCapacity(m.take(g).?);
        }
    }

    /// Release the blocks of sliding-window groups that lie wholly before the window of the next position to compute,
    /// `n_computed`: the earliest key that token (or any later one) reads is `n_computed + 1 - window`.
    pub fn trim(m: *Manager, seq: SeqId, n_computed: u32) void {
        for (m.cfgs, 0..) |c, g| {
            if (c.window == 0 or n_computed + 1 <= c.window) continue;
            const t = m.table(seq, g);
            const dead: u32 = @min((n_computed + 1 - c.window) / c.block_size, @as(u32, @intCast(t.blocks.items.len)));
            while (t.first_live < dead) : (t.first_live += 1) m.pools[g].release(t.blocks.items[t.first_live]);
        }
    }

    /// Write the table of group `g` as device entries into `out` (at least `tableLen` long): released entries are 0.
    /// Returns the number of entries.
    pub fn fillTable(m: *const Manager, seq: SeqId, g: usize, out: []i32) usize {
        const t = m.table(seq, g);
        for (t.blocks.items, 0..) |b, i| out[i] = if (i < t.first_live) 0 else @intCast(b);
        return t.blocks.items.len;
    }

    /// The cache slot of position `pos` (its block must be live).
    pub fn slot(m: *const Manager, seq: SeqId, g: usize, pos: u32) u32 {
        const t = m.table(seq, g);
        const bs = m.cfgs[g].block_size;
        std.debug.assert(pos / bs >= t.first_live and pos / bs < t.blocks.items.len);
        return t.blocks.items[pos / bs] * bs + pos % bs;
    }

    /// Check the pools and that every block of every table has exactly the references the tables account for.
    /// For tests and debugging.
    pub fn verify(m: *const Manager) !void {
        var counts: std.ArrayList(u32) = .empty;
        defer counts.deinit(m.gpa);
        for (0..m.cfgs.len) |g| {
            try m.pools[g].verify();
            counts.clearRetainingCapacity();
            try counts.appendNTimes(m.gpa, 0, m.cfgs[g].n_blocks);
            for (0..m.open_seqs.len) |seq| {
                const t = m.table(@intCast(seq), g);
                if (!m.open_seqs[seq] and (t.blocks.items.len != 0 or t.first_live != 0)) return error.Corrupt;
                if (t.first_live > t.blocks.items.len) return error.Corrupt;
                for (t.blocks.items[t.first_live..]) |b| counts.items[b] += 1;
            }
            for (counts.items, 0..) |c, id| if (c != m.pools[g].refCount(@intCast(id))) return error.Corrupt;
        }
    }
};

const testing = std.testing;

fn singleGroup(n_blocks: u32, window: u32) GroupConfig {
    return .{ .block_size = 4, .n_blocks = n_blocks, .window = window, .table_len = 16 };
}

test "tables grow append-only and slots follow the table" {
    var m = try Manager.init(testing.allocator, &.{singleGroup(8, 0)}, 2);
    defer m.deinit();
    const a = m.open().?;
    const b = m.open().?;
    try testing.expect(m.open() == null);
    try m.grow(a, 5); // 2 blocks: ids 0, 1
    try m.grow(b, 3); // 1 block: id 2
    try m.grow(a, 9); // a third block for a
    try testing.expectEqual(@as(u32, 3), m.tableLen(a, 0));
    try testing.expectEqual(@as(u32, 1), m.tableLen(b, 0));
    var t: [16]i32 = undefined;
    try testing.expectEqual(@as(usize, 3), m.fillTable(a, 0, &t));
    try testing.expectEqualSlices(i32, &.{ 0, 1, 3 }, t[0..3]);
    try testing.expectEqual(@as(u32, 0 * 4 + 0), m.slot(a, 0, 0));
    try testing.expectEqual(@as(u32, 1 * 4 + 3), m.slot(a, 0, 7));
    try testing.expectEqual(@as(u32, 3 * 4 + 0), m.slot(a, 0, 8));
    try testing.expectEqual(@as(u32, 2 * 4 + 2), m.slot(b, 0, 2));
    try m.grow(a, 9); // already covered: nothing changes
    try testing.expectEqual(@as(u32, 3), m.tableLen(a, 0));
    try m.verify();
}

test "close returns every block and the slot" {
    var m = try Manager.init(testing.allocator, &.{singleGroup(6, 0)}, 2);
    defer m.deinit();
    const a = m.open().?;
    try m.grow(a, 24);
    try testing.expectEqual(@as(u32, 0), m.freeBlocks(0));
    m.close(a);
    try testing.expectEqual(@as(u32, 6), m.freeBlocks(0));
    try m.verify();
    const again = m.open().?;
    try testing.expectEqual(a, again);
    try testing.expectEqual(@as(u32, 0), m.tableLen(again, 0));
    // Released newest first, so the first block of the old sequence is the last to be reused.
    try m.grow(again, 4);
    try testing.expectEqual(@as(u32, 5), m.slot(again, 0, 0) / 4);
}

test "grow is all or nothing across groups" {
    const cfgs = [_]GroupConfig{ singleGroup(10, 0), singleGroup(2, 0) };
    var m = try Manager.init(testing.allocator, &cfgs, 2);
    defer m.deinit();
    const a = m.open().?;
    try m.grow(a, 8); // 2 blocks in each group: the second pool is now empty
    try testing.expectEqual(@as(u32, 0), m.freeBlocks(1));
    try testing.expect(!m.canGrow(a, 9));
    try testing.expectError(error.OutOfBlocks, m.grow(a, 9));
    try testing.expectEqual(@as(u32, 2), m.tableLen(a, 0)); // group 0 had room but was left alone
    try testing.expectEqual(@as(u32, 8), m.freeBlocks(0));
    try m.verify();
    // A table cannot outgrow its configured length either.
    try testing.expect(!m.canGrow(a, 16 * 4 + 1));
}

test "trim releases the blocks before the window and only those" {
    var m = try Manager.init(testing.allocator, &.{singleGroup(16, 6)}, 2);
    defer m.deinit();
    // Another sequence takes block 0, so that "released" (0 on the device) differs from every real block id here.
    const other = m.open().?;
    try m.grow(other, 4);
    const s = m.open().?;
    try m.grow(s, 20); // 5 blocks (ids 1..5) cover positions 0..19
    var t: [16]i32 = undefined;
    // Position 8 reads keys 3..8: block 0 of the sequence (positions 0..3) still holds key 3, so nothing can go.
    m.trim(s, 8);
    try testing.expectEqual(@as(u32, 5), m.liveBlocks(s, 0));
    // Position 9 reads keys 4..9: the first block is dead.
    m.trim(s, 9);
    try testing.expectEqual(@as(u32, 4), m.liveBlocks(s, 0));
    try testing.expectEqual(@as(usize, 5), m.fillTable(s, 0, &t));
    try testing.expectEqual(@as(i32, 0), t[0]); // released entries read as 0
    try testing.expectEqual(@as(i32, 2), t[1]);
    try testing.expectEqual(@as(u32, 2 * 4 + 1), m.slot(s, 0, 5));
    // Far ahead, in one call: position 19 reads keys 14..19, so entries 0..2 (positions 0..11) are dead and the
    // entries 3 and 4 stay (positions 12..19).
    m.trim(s, 19);
    try testing.expectEqual(@as(u32, 2), m.liveBlocks(s, 0));
    try m.verify();
    try testing.expectEqual(@as(u32, 16 - 1 - 2), m.freeBlocks(0));
    // Trimming is idempotent and never goes backwards.
    m.trim(s, 19);
    m.trim(s, 3);
    try testing.expectEqual(@as(u32, 2), m.liveBlocks(s, 0));
    // The freed blocks can be reused by a growing sequence.
    try m.grow(s, 64);
    try m.verify();
    m.close(s);
    try testing.expectEqual(@as(u32, 16 - 1), m.freeBlocks(0));
}

test "a full-attention group ignores trim" {
    var m = try Manager.init(testing.allocator, &.{singleGroup(8, 0)}, 1);
    defer m.deinit();
    const s = m.open().?;
    try m.grow(s, 30);
    m.trim(s, 29);
    try testing.expectEqual(@as(u32, 8), m.liveBlocks(s, 0));
}

test "random mixes of open, grow, trim and close keep every pool consistent" {
    const cfgs = [_]GroupConfig{
        .{ .block_size = 4, .n_blocks = 40, .window = 0, .table_len = 30 },
        .{ .block_size = 2, .n_blocks = 30, .window = 7, .table_len = 60 },
    };
    const max_seqs = 5;
    var m = try Manager.init(testing.allocator, &cfgs, max_seqs);
    defer m.deinit();
    var prng = std.Random.DefaultPrng.init(2024);
    const rng = prng.random();
    // Per open sequence: positions covered so far.
    var cover: [max_seqs]?u32 = @splat(null);
    var grown: usize = 0;
    var refused: usize = 0;
    for (0..20000) |_| {
        const s = rng.uintLessThan(u32, max_seqs);
        if (cover[s] == null) {
            if (m.open()) |id| {
                // `open` hands out the lowest free slot, which may differ from the random pick: use what it gave.
                cover[id] = 0;
            }
        } else switch (rng.uintLessThan(u8, 10)) {
            0 => {
                m.close(s);
                cover[s] = null;
            },
            1...2 => m.trim(s, cover[s].?),
            else => {
                const target = @min(cover[s].? + 1 + rng.uintLessThan(u32, 6), 100);
                if (m.canGrow(s, target)) {
                    try m.grow(s, target);
                    cover[s] = target;
                    grown += 1;
                } else {
                    try testing.expectError(error.OutOfBlocks, m.grow(s, target));
                    refused += 1;
                }
            },
        }
        try m.verify();
        // Verify counted one reference per live table entry, so no two sequences share a block. The tables cover
        // exactly what was grown, and the window group never released a block that a position inside the window needs.
        for (0..max_seqs) |q| if (cover[q]) |c| {
            const seq: SeqId = @intCast(q);
            try testing.expectEqual(m.blocksFor(0, c), m.tableLen(seq, 0));
            try testing.expectEqual(m.blocksFor(1, c), m.tableLen(seq, 1));
            const released = m.tableLen(seq, 1) - m.liveBlocks(seq, 1);
            if (released > 0) try testing.expect(released * 2 + 7 <= c + 1);
        };
    }
    try testing.expect(grown > 1000 and refused > 10); // both outcomes were exercised
    for (0..max_seqs) |q| if (cover[q] != null) m.close(@intCast(q));
    try m.verify();
    try testing.expectEqual(@as(u32, 40), m.freeBlocks(0));
    try testing.expectEqual(@as(u32, 30), m.freeBlocks(1));
}
