//! Tests of the prefix cache: targeted cases, and random workloads checked against a model in which the contents of a
//! block are a function of the tokens up to its end, so that sharing a stale or wrong block shows at once.
const std = @import("std");
const Allocator = std.mem.Allocator;
const manager = @import("manager.zig");
const prefix = @import("prefix.zig");
const cache = @import("cache.zig");

const Manager = manager.Manager;
const SeqId = manager.SeqId;
const PrefixCache = cache.PrefixCache;
const Chain = cache.Chain;
const Hooks = cache.Hooks;

const testing = std.testing;
const GroupConfig = manager.GroupConfig;

const bs_t = 4;
const partial_marker: u64 = 0xdead_beef;

/// The contents a block of group `g` has once the tokens up to its end are computed: a function of the whole prefix,
/// like real K and V, and independent of the hash chain the cache uses.
fn tag(g: usize, tokens: []const u32) u64 {
    return std.hash.Wyhash.hash(g + 1, std.mem.sliceAsBytes(tokens)) | 1;
}

const SavedKey = struct { g: u32, h: u64 };
const Saved = struct { parent: u64, tokens: [bs_t]u32, content: u64 };

/// A manager and a cache over a fake store (one u64 per block standing for its contents) and a fake tier.
const Rig = struct {
    m: Manager,
    c: *PrefixCache,
    store: [2][]u64 = .{ &.{}, &.{} },
    saved: std.AutoHashMap(SavedKey, Saved),
    n_saves: usize = 0,
    n_fetches: usize = 0,

    fn create(cfgs: []const GroupConfig, max_seqs: u32, tier: bool) !*Rig {
        const r = try testing.allocator.create(Rig);
        errdefer testing.allocator.destroy(r);
        r.* = .{ .m = try Manager.init(testing.allocator, cfgs, max_seqs), .c = undefined, .saved = .init(testing.allocator) };
        errdefer r.m.deinit();
        for (cfgs, 0..) |c, g| {
            r.store[g] = try testing.allocator.alloc(u64, c.n_blocks);
            @memset(r.store[g], 0);
        }
        const hooks: Hooks = .{ .ctx = r, .has = hasHook, .fetch = fetchHook, .save = saveHook, .persistent = true };
        r.c = try PrefixCache.create(testing.allocator, &r.m, if (tier) hooks else null);
        return r;
    }

    fn destroy(r: *Rig) void {
        r.c.destroy();
        for (r.store) |s| testing.allocator.free(s);
        r.saved.deinit();
        r.m.deinit();
        testing.allocator.destroy(r);
    }

    fn hasHook(ctx: *anyopaque, g: usize, h: u64, parent: u64) bool {
        const r: *Rig = @ptrCast(@alignCast(ctx));
        const e = r.saved.get(.{ .g = @intCast(g), .h = h }) orelse return false;
        return e.parent == parent;
    }

    fn fetchHook(ctx: *anyopaque, g: usize, h: u64, parent: u64, tokens: []const u32, block: u32) bool {
        const r: *Rig = @ptrCast(@alignCast(ctx));
        const e = r.saved.get(.{ .g = @intCast(g), .h = h }) orelse return false;
        if (e.parent != parent or !std.mem.eql(u32, &e.tokens, tokens)) return false;
        r.store[g][block] = e.content;
        r.n_fetches += 1;
        return true;
    }

    fn saveHook(ctx: *anyopaque, g: usize, h: u64, parent: u64, tokens: []const u32, block: u32, evicting: bool) void {
        _ = evicting;
        const r: *Rig = @ptrCast(@alignCast(ctx));
        const key: SavedKey = .{ .g = @intCast(g), .h = h };
        if (r.saved.contains(key)) return;
        var e: Saved = .{ .parent = parent, .tokens = undefined, .content = r.store[g][block] };
        @memcpy(&e.tokens, tokens);
        r.saved.put(key, e) catch unreachable;
        r.n_saves += 1;
    }

    /// Positions `from .. to` of the sequence get computed: a block that becomes full gets the contents of its prefix.
    fn compute(r: *Rig, seq: SeqId, tokens: []const u32, from: u32, to: u32) void {
        var i: u32 = from / bs_t;
        while (i * bs_t < to) : (i += 1) {
            for (0..r.m.nGroups()) |g| {
                const t = r.m.table(seq, g);
                if (i < t.first_live) continue;
                r.store[g][t.blocks.items[i]] = if ((i + 1) * bs_t <= to) tag(g, tokens[0 .. (i + 1) * bs_t]) else partial_marker;
            }
        }
    }

    /// Every live full block the sequence holds has the contents of its prefix: nothing stale was shared.
    fn expectContents(r: *Rig, seq: SeqId, tokens: []const u32, n_computed: u32) !void {
        for (0..r.m.nGroups()) |g| {
            const t = r.m.table(seq, g);
            var i: u32 = t.first_live;
            while ((i + 1) * bs_t <= n_computed) : (i += 1) {
                try testing.expectEqual(tag(g, tokens[0 .. (i + 1) * bs_t]), r.store[g][t.blocks.items[i]]);
            }
        }
    }

    fn check(r: *Rig) !void {
        try r.m.verify();
        try r.c.verify();
    }
};

fn full(n_blocks: u32) GroupConfig {
    return .{ .block_size = bs_t, .n_blocks = n_blocks, .window = 0, .table_len = 16 };
}

fn windowed(n_blocks: u32, window: u32) GroupConfig {
    return .{ .block_size = bs_t, .n_blocks = n_blocks, .window = window, .table_len = 16 };
}

/// Run a sequence over `tokens` from the cached prefix to the end, in one step, and register it.
fn runWhole(r: *Rig, tokens: []const u32, salt: u64) !struct { seq: SeqId, chain: Chain } {
    const seq = r.m.open().?;
    var chain = r.c.attach(seq, tokens, salt);
    const cached = chain.blocks * bs_t;
    try testing.expect(r.m.canGrow(seq, @intCast(tokens.len)));
    try r.m.grow(seq, @intCast(tokens.len));
    try r.expectContents(seq, tokens, cached);
    r.compute(seq, tokens, cached, @intCast(tokens.len));
    r.c.register(seq, tokens, @intCast(tokens.len), &chain);
    try r.check();
    return .{ .seq = seq, .chain = chain };
}

test "a later sequence takes the full blocks of an earlier one and computes the rest" {
    const r = try Rig.create(&.{full(20)}, 3, false);
    defer r.destroy();
    const a = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 }; // 2 full blocks and 2 tokens
    const first = try runWhole(r, &a, 0);
    try testing.expectEqual(@as(u32, 2), first.chain.blocks); // two blocks were hashed on the way
    const ids = [2]u32{ r.m.table(first.seq, 0).blocks.items[0], r.m.table(first.seq, 0).blocks.items[1] };
    r.m.close(first.seq);
    try r.check();
    // The same prompt: both full blocks are shared (the partial third is not cached), the third is a new one.
    const second = try runWhole(r, &a, 0);
    try testing.expectEqual(@as(u32, 2), second.chain.blocks);
    try testing.expectEqualSlices(u32, &ids, r.m.table(second.seq, 0).blocks.items[0..2]);
    try testing.expectEqual(@as(u32, 3), r.m.tableLen(second.seq, 0));
    // A longer prompt with the same start shares them too, even while the second sequence still holds them.
    const b = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15, 16 };
    const third = r.m.open().?;
    try testing.expectEqual(@as(u32, 2), r.c.attach(third, &b, 0).blocks);
    try testing.expectEqual(@as(u32, 2), r.m.pools[0].refCount(ids[0]));
    try r.check();
    r.m.close(third);
    // A different start shares nothing.
    const c = [_]u32{ 9, 2, 3, 4, 5, 6, 7, 8, 11 };
    const fourth = r.m.open().?;
    try testing.expectEqual(@as(u32, 0), r.c.attach(fourth, &c, 0).blocks);
    try testing.expectEqual(@as(u32, 0), r.m.tableLen(fourth, 0));
    r.m.close(fourth);
    r.m.close(second.seq);
    try r.check();
}

test "one token always stays to be computed" {
    const r = try Rig.create(&.{full(20)}, 2, false);
    defer r.destroy();
    const a = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const first = try runWhole(r, &a, 0);
    r.m.close(first.seq);
    // 8 tokens, 2 full blocks cached, but the last token must be computed: only one block can be taken.
    const s = r.m.open().?;
    try testing.expectEqual(@as(u32, 1), r.c.attach(s, &a, 0).blocks);
    r.m.close(s);
    // 9 tokens: both blocks.
    const s2 = r.m.open().?;
    try testing.expectEqual(@as(u32, 2), r.c.attach(s2, &(a ++ [_]u32{9}), 0).blocks);
    r.m.close(s2);
    // Fewer tokens than a block never match.
    const s3 = r.m.open().?;
    try testing.expectEqual(@as(u32, 0), r.c.attach(s3, a[0..4], 0).blocks);
    r.m.close(s3);
    try r.check();
}

test "salts keep requests apart and the chain depends on every earlier block" {
    const r = try Rig.create(&.{full(20)}, 2, false);
    defer r.destroy();
    const a = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    const s1 = prefix.saltHash("tenant-1");
    const first = try runWhole(r, &a, s1);
    r.m.close(first.seq);
    const other = r.m.open().?;
    try testing.expectEqual(@as(u32, 0), r.c.attach(other, &a, prefix.saltHash("tenant-2")).blocks);
    r.m.close(other);
    const none_salt = r.m.open().?;
    try testing.expectEqual(@as(u32, 0), r.c.attach(none_salt, &a, 0).blocks);
    r.m.close(none_salt);
    const same = r.m.open().?;
    try testing.expectEqual(@as(u32, 2), r.c.attach(same, &a, s1).blocks);
    r.m.close(same);
    // The second block's tokens alone do not find it behind a different first block.
    const shifted = [_]u32{ 0, 0, 0, 0, 5, 6, 7, 8, 9 };
    const sh = r.m.open().?;
    try testing.expectEqual(@as(u32, 0), r.c.attach(sh, &shifted, s1).blocks);
    r.m.close(sh);
    try r.check();
}

test "a block whose recorded tokens or parent differ is not a hit, whatever its hash says" {
    const r = try Rig.create(&.{full(20)}, 2, false);
    defer r.destroy();
    const a = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    const first = try runWhole(r, &a, 0);
    r.m.close(first.seq);
    const gi = &r.c.groups[0];
    const id0 = gi.find(&r.m.pools[0], prefix.blockHash(0, a[0..4])).?;
    const id1 = gi.find(&r.m.pools[0], first.chain.hash).?;
    // Pretend that other tokens (or the same tokens behind another prefix) collided into the same hash.
    gi.tokens[@as(usize, id1) * bs_t] = 99;
    const s1 = r.m.open().?;
    try testing.expectEqual(@as(u32, 1), r.c.attach(s1, &a, 0).blocks); // the second block is not trusted
    r.m.close(s1);
    gi.tokens[@as(usize, id1) * bs_t] = 5;
    gi.tokens[@as(usize, id0) * bs_t] = 99;
    const s2 = r.m.open().?;
    try testing.expectEqual(@as(u32, 0), r.c.attach(s2, &a, 0).blocks); // nor is the first, and the chain ends there
    r.m.close(s2);
    gi.tokens[@as(usize, id0) * bs_t] = 1;
    gi.parent[id1] ^= 1;
    const s3 = r.m.open().?;
    try testing.expectEqual(@as(u32, 1), r.c.attach(s3, &a, 0).blocks);
    r.m.close(s3);
    gi.parent[id1] ^= 1;
    const s4 = r.m.open().?;
    try testing.expectEqual(@as(u32, 2), r.c.attach(s4, &a, 0).blocks);
    r.m.close(s4);
    try r.check();
}

test "two sequences that compute the same prefix at once leave one cached block per hash" {
    const r = try Rig.create(&.{full(20)}, 3, false);
    defer r.destroy();
    const a = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    // Both are admitted before either has registered anything.
    const s1 = r.m.open().?;
    const s2 = r.m.open().?;
    var c1 = r.c.attach(s1, &a, 0);
    var c2 = r.c.attach(s2, &a, 0);
    try testing.expect(c1.blocks == 0 and c2.blocks == 0);
    try r.m.grow(s1, 9);
    try r.m.grow(s2, 9);
    r.compute(s1, &a, 0, 9);
    r.compute(s2, &a, 0, 9);
    r.c.register(s1, &a, 9, &c1);
    r.c.register(s2, &a, 9, &c2);
    try testing.expectEqual(@as(u32, 2), c1.blocks);
    try testing.expectEqual(@as(u32, 2), c2.blocks);
    try testing.expectEqual(c1.hash, c2.hash);
    try r.check();
    // The first one's blocks are the cached ones; the second one's are plain blocks that go back to the pool unnamed.
    try testing.expect(r.m.pools[0].hashOf(r.m.table(s1, 0).blocks.items[0]) != null);
    try testing.expect(r.m.pools[0].hashOf(r.m.table(s2, 0).blocks.items[0]) == null);
    r.m.close(s2);
    r.m.close(s1);
    try r.check();
    const s3 = r.m.open().?;
    try testing.expectEqual(@as(u32, 2), r.c.attach(s3, &a, 0).blocks);
    r.m.close(s3);
}

test "a cached block is recycled in least-recently-released order and leaves the index" {
    const r = try Rig.create(&.{full(6)}, 2, false);
    defer r.destroy();
    const a = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9 }; // 3 blocks (ids 0, 1, 2), the first two cached
    const first = try runWhole(r, &a, 0);
    r.m.close(first.seq);
    try testing.expectEqual(@as(u32, 6), r.m.freeBlocks(0));
    // The free queue is now 3, 4, 5 (never used), 2 (partial), 1, 0: a sequence that takes 4 blocks leaves both cached
    // ones alone; one that takes 5 recycles block 1, the newer of the two, and the chain ends before it.
    const s = r.m.open().?;
    try r.m.grow(s, 16);
    try r.check();
    const t = r.m.open().?;
    try testing.expectEqual(@as(u32, 2), r.c.attach(t, &a, 0).blocks);
    r.m.close(t);
    try r.m.grow(s, 20);
    try r.check();
    try testing.expect(r.m.pools[0].hashOf(1) == null);
    const u = r.m.open().?;
    try testing.expectEqual(@as(u32, 1), r.c.attach(u, &a, 0).blocks);
    try testing.expectEqual(@as(u32, 0), r.m.table(u, 0).blocks.items[0]);
    r.m.close(u);
    r.m.close(s);
    try r.check();
}

test "a sliding window group needs only the blocks the next token can see" {
    // Window 6 over blocks of 4: the next token after 6 blocks (24 tokens) reads positions 19 .. 24, blocks 4 and 5.
    // The window group's pool is so small that its early blocks are recycled along the way.
    const r = try Rig.create(&.{ full(30), windowed(5, 6) }, 2, false);
    defer r.destroy();
    var tokens: [26]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 1);
    const s = r.m.open().?;
    var chain = r.c.attach(s, &tokens, 0);
    // Step by step, as the scheduler would, with the window group releasing what it no longer needs.
    var n: u32 = 0;
    while (n < 24) : (n += 4) {
        r.m.trim(s, n);
        try r.m.grow(s, n + 4);
        r.compute(s, &tokens, n, n + 4);
        r.c.register(s, &tokens, n + 4, &chain);
        try r.check();
    }
    try testing.expectEqual(@as(u32, 6), chain.blocks);
    r.m.close(s);
    try r.check();
    // The first block of the window group is gone (its pool has 5 blocks), the full group still has all six.
    try testing.expect(r.c.groups[1].find(&r.m.pools[1], prefix.blockHash(0, tokens[0..4])) == null);
    try testing.expect(r.c.groups[0].find(&r.m.pools[0], prefix.blockHash(0, tokens[0..4])) != null);
    const t = r.m.open().?;
    const hit = r.c.attach(t, &tokens, 0);
    try testing.expectEqual(@as(u32, 6), hit.blocks);
    // The window group's entries before the window are released ones; the others are live and hold the right contents.
    const wt = r.m.table(t, 1);
    try testing.expectEqual(@as(u32, 4), r.c.firstLive(1, 6));
    try testing.expectEqual(@as(u32, 4), wt.first_live);
    try testing.expectEqual(@as(usize, 6), wt.blocks.items.len);
    try r.expectContents(t, &tokens, 24);
    try r.check();
    r.m.close(t);
    try r.check();
}

const World = struct {
    r: *Rig,
    prng: std.Random.DefaultPrng,
    docs: [3][40]u32,
    reqs: [6]Req = @splat(.{ .salt = 0 }),
    hit_blocks: usize = 0,
    admissions: usize = 0,
    preemptions: usize = 0,

    const Req = struct {
        tokens: std.ArrayList(u32) = .empty,
        n_computed: u32 = 0,
        chain: Chain = .{},
        seq: ?SeqId = null,
        salt: u64,
        max_len: u32 = 0,
    };

    fn init(r: *Rig, seed: u64) World {
        var w: World = .{ .r = r, .prng = .init(seed), .docs = undefined };
        const rng = w.prng.random();
        for (&w.docs) |*d| for (d) |*t| {
            t.* = rng.uintLessThan(u32, 8);
        };
        return w;
    }

    fn deinit(w: *World) void {
        for (&w.reqs) |*q| q.tokens.deinit(testing.allocator);
    }

    fn fresh(w: *World, q: *Req) !void {
        const rng = w.prng.random();
        q.tokens.clearRetainingCapacity();
        const doc = &w.docs[rng.uintLessThan(usize, w.docs.len)];
        const shared = 1 + rng.uintLessThan(usize, doc.len);
        try q.tokens.appendSlice(testing.allocator, doc[0..shared]);
        for (0..rng.uintLessThan(usize, 12)) |_| try q.tokens.append(testing.allocator, 8 + rng.uintLessThan(u32, 8));
        q.salt = if (rng.uintLessThan(u8, 6) == 0) prefix.saltHash("other") else 0;
        q.max_len = @intCast(@min(q.tokens.items.len + 1 + rng.uintLessThan(usize, 10), 56));
        q.n_computed = 0;
        q.seq = null;
    }

    fn admit(w: *World, q: *Req) !void {
        const r = w.r;
        const rng = w.prng.random();
        const seq = r.m.open() orelse return;
        const chain = r.c.attach(seq, q.tokens.items, q.salt);
        const cached = chain.blocks * bs_t;
        try r.expectContents(seq, q.tokens.items, cached);
        const n_new = @min(@as(u32, @intCast(q.tokens.items.len)) - cached, 1 + rng.uintLessThan(u32, 9));
        if (!r.m.canGrow(seq, cached + n_new)) {
            r.m.close(seq);
            return;
        }
        try r.m.grow(seq, cached + n_new);
        q.seq = seq;
        q.n_computed = cached;
        q.chain = chain;
        w.hit_blocks += chain.blocks;
        w.admissions += 1;
        try w.finishStep(q, n_new);
    }

    fn step(w: *World, q: *Req) !void {
        const r = w.r;
        const rng = w.prng.random();
        const seq = q.seq.?;
        r.m.trim(seq, q.n_computed);
        const n_new = @min(@as(u32, @intCast(q.tokens.items.len)) - q.n_computed, 1 + rng.uintLessThan(u32, 6));
        if (!r.m.canGrow(seq, q.n_computed + n_new)) return w.preempt(q);
        try r.m.grow(seq, q.n_computed + n_new);
        try w.finishStep(q, n_new);
    }

    fn preempt(w: *World, q: *Req) void {
        w.r.m.close(q.seq.?);
        q.seq = null;
        q.n_computed = 0;
        w.preemptions += 1;
    }

    fn finishStep(w: *World, q: *Req, n_new: u32) !void {
        const r = w.r;
        const rng = w.prng.random();
        const seq = q.seq.?;
        r.compute(seq, q.tokens.items, q.n_computed, q.n_computed + n_new);
        q.n_computed += n_new;
        r.c.register(seq, q.tokens.items, q.n_computed, &q.chain);
        if (q.n_computed == q.tokens.items.len) {
            if (q.tokens.items.len >= q.max_len) {
                r.m.close(seq);
                try w.fresh(q);
            } else {
                try q.tokens.append(testing.allocator, 8 + rng.uintLessThan(u32, 8)); // the sampled token
            }
        }
    }

    fn run(w: *World, iterations: usize) !void {
        const rng = w.prng.random();
        for (&w.reqs) |*q| try w.fresh(q);
        for (0..iterations) |_| {
            const q = &w.reqs[rng.uintLessThan(usize, w.reqs.len)];
            if (q.seq == null) {
                try w.admit(q);
            } else if (rng.uintLessThan(u8, 12) == 0) {
                w.preempt(q);
            } else {
                try w.step(q);
            }
            try w.r.check();
            for (&w.reqs) |*p| if (p.seq) |s| try w.r.expectContents(s, p.tokens.items, p.n_computed);
        }
        for (&w.reqs) |*q| if (q.seq) |s| {
            w.r.m.close(s);
            q.seq = null;
        };
        try w.r.check();
    }
};

test "random workloads share blocks without ever holding stale contents (full groups, no tier)" {
    const r = try Rig.create(&.{full(26)}, 4, false);
    defer r.destroy();
    var w = World.init(r, 7);
    defer w.deinit();
    try w.run(6000);
    try testing.expect(w.hit_blocks > 200 and w.admissions > 200 and w.preemptions > 20);
    try testing.expectEqual(@as(u32, 26), r.m.freeBlocks(0));
}

test "random workloads on a hybrid cache, with a tier that keeps every evicted block" {
    const r = try Rig.create(&.{ full(24), windowed(14, 6) }, 4, true);
    defer r.destroy();
    var w = World.init(r, 99);
    defer w.deinit();
    try w.run(8000);
    try testing.expect(w.hit_blocks > 200 and w.admissions > 200);
    try testing.expect(r.n_saves > 20 and r.n_fetches > 5); // blocks went to the tier and some came back from it
    // Flushing hands every block that is not saved yet to the tier (which skips the ones it has from an earlier eviction),
    // and only once.
    const before = r.n_saves;
    const dirty = r.c.n_dirty;
    const flushed = r.c.flush(std.math.maxInt(usize));
    try testing.expectEqual(dirty, flushed);
    try testing.expect(r.n_saves - before <= flushed);
    try testing.expectEqual(@as(u32, 0), r.c.n_dirty);
    try testing.expectEqual(@as(usize, 0), r.c.flush(10));
    try r.check();
}

test "a sequence that cannot be given its blocks leaves the cache as it was" {
    const r = try Rig.create(&.{full(4)}, 2, true);
    defer r.destroy();
    const a = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13 }; // 3 full blocks
    const first = try runWhole(r, &a, 0);
    r.m.close(first.seq);
    _ = r.c.flush(100);
    // Evict everything with a sequence of other tokens that fills the pool.
    const other = [_]u32{ 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64 };
    const filler = try runWhole(r, &other, 0);
    try testing.expectEqual(@as(u32, 0), r.m.freeBlocks(0));
    // A third sequence matches in the tier but no block is free to load into: no match, nothing leaked.
    const s = r.m.open().?;
    const blocked = r.c.attach(s, &a, 0);
    try testing.expectEqual(@as(u32, 0), blocked.blocks);
    try testing.expectEqual(@as(u32, 0), r.m.tableLen(s, 0));
    r.m.close(s);
    r.m.close(filler.seq);
    try r.check();
    // With room, the tier supplies the blocks.
    const s2 = r.m.open().?;
    const hit = r.c.attach(s2, &a, 0);
    try testing.expect(hit.blocks >= 1);
    try r.expectContents(s2, &a, hit.blocks * bs_t);
    try testing.expect(r.n_fetches >= 1);
    r.m.close(s2);
    try r.check();
}

test "the first block a window group needs is the one the manager's trim would keep, for every block size and window" {
    // `attach` takes only the blocks from `firstLive` on and enters the rest as released; `trim` decides what a running sequence
    // releases. The two must agree, or a matched sequence would drop or need blocks that the other side did not.
    for ([_]u32{ 1, 2, 3, 4, 7 }) |bs| for ([_]u32{ 1, 2, 5, 6, 8, 13, 40 }) |w| {
        const cfg: GroupConfig = .{ .block_size = bs, .n_blocks = 40, .window = w, .table_len = 40 };
        var m = try Manager.init(testing.allocator, &.{cfg}, 1);
        defer m.deinit();
        const c = try PrefixCache.create(testing.allocator, &m, null);
        defer c.destroy();
        for (0..30) |n| {
            errdefer std.debug.print("block size {d}, window {d}, {d} blocks\n", .{ bs, w, n });
            const s = m.open().?;
            try m.grow(s, @intCast(n * bs));
            m.trim(s, @intCast(n * bs));
            try testing.expectEqual(m.table(s, 0).first_live, c.firstLive(0, @intCast(n)));
            m.close(s);
        }
    };
}

test "blocks loaded from the tier are cached in the pool afterwards, like any other" {
    const r = try Rig.create(&.{full(4)}, 2, true);
    defer r.destroy();
    const a = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13 }; // three full blocks and one token
    const other = [_]u32{ 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62 };
    const first = try runWhole(r, &a, 0);
    r.m.close(first.seq);
    // Another request takes the whole pool: what `a` cached is in the tier now, and no longer in the pool.
    const filler = try runWhole(r, &other, 0);
    r.m.close(filler.seq);
    try testing.expect(r.c.groups[0].find(&r.m.pools[0], prefix.blockHash(0, a[0..4])) == null);
    const before = r.n_fetches;
    const s = r.m.open().?;
    try testing.expectEqual(@as(u32, 3), r.c.attach(s, &a, 0).blocks);
    const loaded = r.n_fetches - before;
    try testing.expectEqual(@as(usize, 3), loaded);
    try r.expectContents(s, &a, 12);
    r.m.close(s);
    // Asked again, the blocks are found where they were put, and nothing is loaded.
    const s2 = r.m.open().?;
    try testing.expectEqual(@as(u32, 3), r.c.attach(s2, &a, 0).blocks);
    try testing.expectEqual(before + loaded, r.n_fetches);
    r.m.close(s2);
    try r.check();
}
