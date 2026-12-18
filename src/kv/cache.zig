//! The prefix cache: full blocks of the KV cache that carry the hash of the tokens they hold, so that a later request
//! with the same token prefix (and the same salt) takes references on them instead of computing them again.
//!
//! The hash of a block chains the hash of the block before it, so it stands for the whole prefix ending there
//! (`prefix.zig`). A hashed block keeps its hash while it sits free in the pool: it stays cached until the pool hands
//! it out for new contents (`Manager.take`), which first lets the tiers keep it (`Hooks.save`). Each cached block also
//! records its parent hash and its tokens, and a lookup checks both, so a hash collision can never share a wrong block.
//!
//! Blocks are matched per KV group. A full-attention group needs every block of the prefix; a sliding-window group
//! only the blocks the next token can still see, the others are entered in the table as released. The match is the
//! longest prefix every group can supply, and one token is always left to compute (its logits start the generation).
//! Everything is sized at creation: matching and registering allocate nothing.
const std = @import("std");
const Allocator = std.mem.Allocator;
const manager = @import("manager.zig");
const prefix = @import("prefix.zig");
const spec = @import("spec.zig");
const BlockPool = @import("block_pool.zig").BlockPool;

const Manager = manager.Manager;
const SeqId = manager.SeqId;

const none = std.math.maxInt(u32);

/// How far the hashing of a request's tokens has got: `blocks` full blocks are behind it, `hash` is that of the last.
pub const Chain = struct {
    blocks: u32 = 0,
    hash: u64 = prefix.salt_seed,
};

/// What the cache asks of a tier that keeps blocks outside the pool (`tier.zig`). Blocks are named by group, hash
/// and parent hash; the contents move between the tier and block `block` of the group's pool in the store.
pub const Hooks = struct {
    ctx: *anyopaque,
    /// Does the tier hold the block? (Cheap; the tokens are checked by `fetch`.)
    has: *const fn (ctx: *anyopaque, group: usize, hash: u64, parent: u64) bool,
    /// Load the contents into `block` after checking them against `tokens`; false when that cannot be done.
    fetch: *const fn (ctx: *anyopaque, group: usize, hash: u64, parent: u64, tokens: []const u32, block: u32) bool,
    /// Keep the contents of `block`. `evicting` is true when the pool is about to reuse the block.
    save: *const fn (ctx: *anyopaque, group: usize, hash: u64, parent: u64, tokens: []const u32, block: u32, evicting: bool) void,
    /// The tier outlives the process: new blocks count as dirty until `save` has been called for them (`flush`).
    persistent: bool,
};

pub const Group = struct {
    /// Chains of the blocks with a hash, by the low bits of the hash: heads here, links in `next`.
    buckets: []u32,
    next: []u32,
    /// What each block holds: the tokens of its positions and the hash of the block before it. Valid while hashed.
    tokens: []u32,
    parent: []u64,
    /// Hashed, and not yet saved to a persistent tier.
    dirty: []bool,

    fn bucket(g: *const Group, h: u64) usize {
        return @intCast(h & (g.buckets.len - 1));
    }

    pub fn find(g: *const Group, pool: *const BlockPool, h: u64) ?u32 {
        var id = g.buckets[g.bucket(h)];
        while (id != none) : (id = g.next[id]) if (pool.hashOf(id) == h) return id;
        return null;
    }

    fn insert(g: *Group, id: u32, h: u64) void {
        const b = g.bucket(h);
        g.next[id] = g.buckets[b];
        g.buckets[b] = id;
    }

    fn remove(g: *Group, id: u32, h: u64) void {
        var at = &g.buckets[g.bucket(h)];
        while (at.* != id) at = &g.next[at.*];
        at.* = g.next[id];
        g.next[id] = none;
    }
};

const Pending = struct { g: u32, i: u32 };

pub const PrefixCache = struct {
    gpa: Allocator,
    m: *Manager,
    hooks: ?Hooks,
    groups: []Group,
    block_size: u32,
    /// Scratch of `attach`: the chain hashes of the blocks being matched, and the blocks to load from the tier.
    hashes: []u64,
    pending: std.ArrayList(Pending),
    n_dirty: u32 = 0,
    /// Where `flush` resumes.
    cursor_g: usize = 0,
    cursor_id: u32 = 0,

    /// The cache lives on the heap: the manager holds a pointer to it (to tell it about evictions).
    pub fn create(gpa: Allocator, m: *Manager, hooks: ?Hooks) (Allocator.Error || error{InvalidArgument})!*PrefixCache {
        const bs = m.cfgs[0].block_size;
        var table_len: u32 = std.math.maxInt(u32);
        for (m.cfgs) |c| {
            if (c.block_size != bs) return error.InvalidArgument;
            table_len = @min(table_len, c.table_len);
        }
        const c = try gpa.create(PrefixCache);
        errdefer gpa.destroy(c);
        const groups = try gpa.alloc(Group, m.cfgs.len);
        errdefer gpa.free(groups);
        var made: usize = 0;
        errdefer for (groups[0..made]) |g| freeGroup(gpa, g);
        for (groups, m.cfgs) |*g, cfg| {
            const n: usize = cfg.n_blocks;
            const n_buckets = std.math.ceilPowerOfTwo(usize, @max(n, 1)) catch return error.InvalidArgument;
            g.buckets = try gpa.alloc(u32, n_buckets);
            errdefer gpa.free(g.buckets);
            g.next = try gpa.alloc(u32, n);
            errdefer gpa.free(g.next);
            g.tokens = try gpa.alloc(u32, n * bs);
            errdefer gpa.free(g.tokens);
            g.parent = try gpa.alloc(u64, n);
            errdefer gpa.free(g.parent);
            g.dirty = try gpa.alloc(bool, n);
            @memset(g.buckets, none);
            @memset(g.next, none);
            @memset(g.dirty, false);
            made += 1;
        }
        const hashes = try gpa.alloc(u64, table_len);
        errdefer gpa.free(hashes);
        var pending = try std.ArrayList(Pending).initCapacity(gpa, @as(usize, table_len) * m.cfgs.len);
        errdefer pending.deinit(gpa);
        c.* = .{ .gpa = gpa, .m = m, .hooks = hooks, .groups = groups, .block_size = bs, .hashes = hashes, .pending = pending };
        m.evict = .{ .ctx = c, .f = onEvict };
        return c;
    }

    fn freeGroup(gpa: Allocator, g: Group) void {
        gpa.free(g.buckets);
        gpa.free(g.next);
        gpa.free(g.tokens);
        gpa.free(g.parent);
        gpa.free(g.dirty);
    }

    /// Stop caching: the blocks keep their hashes in the pools but nothing refers to them any more.
    pub fn destroy(c: *PrefixCache) void {
        const gpa = c.gpa;
        c.m.evict = null;
        for (c.groups) |g| freeGroup(gpa, g);
        gpa.free(c.groups);
        gpa.free(c.hashes);
        c.pending.deinit(gpa);
        gpa.destroy(c);
    }

    fn blockTokens(c: *const PrefixCache, g: usize, id: u32) []const u32 {
        return c.groups[g].tokens[@as(usize, id) * c.block_size ..][0..c.block_size];
    }

    /// The pool block of group `g` that holds exactly this block, if any.
    fn lookup(c: *const PrefixCache, g: usize, h: u64, parent: u64, toks: []const u32) ?u32 {
        const id = c.groups[g].find(&c.m.pools[g], h) orelse return null;
        if (c.groups[g].parent[id] != parent or !std.mem.eql(u32, c.blockTokens(g, id), toks)) return null;
        return id;
    }

    fn has(c: *const PrefixCache, g: usize, h: u64, parent: u64, toks: []const u32) bool {
        if (c.lookup(g, h, parent, toks) != null) return true;
        const hk = c.hooks orelse return false;
        return hk.has(hk.ctx, g, h, parent);
    }

    /// First table entry of group `g` that a sequence with `n` full blocks computed still needs.
    pub fn firstLive(c: *const PrefixCache, g: usize, n: u32) u32 {
        const w = c.m.cfgs[g].window;
        const covered = @as(u64, n) * c.block_size;
        if (w == 0 or covered + 1 <= w) return 0;
        return @intCast(@min(@as(u64, n), (covered + 1 - w) / c.block_size));
    }

    /// Give block `id` of group `g` the identity (hash, parent, tokens) and enter it in the index.
    fn adopt(c: *PrefixCache, g: usize, id: u32, h: u64, parent: u64, toks: []const u32, dirty: bool) void {
        const gi = &c.groups[g];
        c.m.pools[g].setHash(id, h);
        gi.insert(id, h);
        gi.parent[id] = parent;
        @memcpy(gi.tokens[@as(usize, id) * c.block_size ..][0..c.block_size], toks);
        if (dirty) {
            gi.dirty[id] = true;
            c.n_dirty += 1;
        }
    }

    /// The manager is about to reuse a block that is still cached: let the tiers keep its contents, then forget it.
    fn onEvict(ctx: *anyopaque, g: usize, id: u32) void {
        const c: *PrefixCache = @ptrCast(@alignCast(ctx));
        const gi = &c.groups[g];
        const pool = &c.m.pools[g];
        const h = pool.hashOf(id).?;
        if (c.hooks) |hk| hk.save(hk.ctx, g, h, gi.parent[id], c.blockTokens(g, id), id, true);
        if (gi.dirty[id]) {
            gi.dirty[id] = false;
            c.n_dirty -= 1;
        }
        gi.remove(id, h);
        pool.clearHash(id);
    }

    /// Look for the longest cached prefix of `tokens` (which must be a request's whole list of tokens) and make it the
    /// start of the tables of the freshly opened sequence `seq`: the blocks are referenced (or loaded from the tier),
    /// the result says how many full blocks it covers and where the hash chain stands. Zero blocks leave the tables
    /// empty. The caller computes the tokens after `blocks * block_size` and then registers what it computed.
    pub fn attach(c: *PrefixCache, seq: SeqId, tokens: []const u32, salt: u64) Chain {
        const m = c.m;
        const bs: usize = c.block_size;
        const ng = m.cfgs.len;
        var chain: Chain = .{ .hash = salt };
        if (tokens.len <= bs) return chain; // one token must stay to be computed
        const max: usize = @min((tokens.len - 1) / bs, c.hashes.len);

        // Which prefixes could be supplied? `runs[g]` counts the consecutive blocks group g has up to the current one.
        // A full group that misses a block ends the search; a window group may pick up again further on.
        var runs: [spec.max_groups]u32 = @splat(0);
        var best: u32 = 0;
        var parent = salt;
        for (0..max) |i| {
            const toks = tokens[i * bs ..][0..bs];
            const h = prefix.blockHash(parent, toks);
            c.hashes[i] = h;
            var ended = false;
            for (0..ng) |g| {
                if (c.has(g, h, parent, toks)) {
                    runs[g] += 1;
                } else {
                    runs[g] = 0;
                    if (m.cfgs[g].window == 0) ended = true;
                }
            }
            if (ended) break;
            const n: u32 = @intCast(i + 1);
            var usable = true;
            for (0..ng) |g| {
                if (runs[g] < n - c.firstLive(g, n)) usable = false;
            }
            if (usable) best = n;
            parent = h;
        }
        if (best == 0) return chain;

        // Take the blocks. Those in the pool are referenced first, so that loading from the tier cannot evict one.
        c.pending.clearRetainingCapacity();
        for (0..ng) |g| {
            const t = m.table(seq, g);
            std.debug.assert(t.blocks.items.len == 0 and t.first_live == 0);
            const lo = c.firstLive(g, best);
            t.blocks.appendNTimesAssumeCapacity(0, lo); // released entries read as 0 on the device
            t.first_live = lo;
            for (lo..best) |i| {
                const par = if (i == 0) salt else c.hashes[i - 1];
                if (c.lookup(g, c.hashes[i], par, tokens[i * bs ..][0..bs])) |id| {
                    m.pools[g].touch(id);
                    t.blocks.appendAssumeCapacity(id);
                } else {
                    t.blocks.appendAssumeCapacity(none);
                    c.pending.appendAssumeCapacity(.{ .g = @intCast(g), .i = @intCast(i) });
                }
            }
        }
        var loaded = true;
        for (c.pending.items) |p| {
            const par = if (p.i == 0) salt else c.hashes[p.i - 1];
            const toks = tokens[@as(usize, p.i) * bs ..][0..bs];
            const hk = c.hooks.?;
            const id = m.take(p.g) orelse {
                loaded = false;
                break;
            };
            if (!hk.fetch(hk.ctx, p.g, c.hashes[p.i], par, toks, id)) {
                m.pools[p.g].release(id);
                loaded = false;
                break;
            }
            c.adopt(p.g, id, c.hashes[p.i], par, toks, false);
            m.table(seq, p.g).blocks.items[p.i] = id;
        }
        if (!loaded) {
            // Give everything back; what was loaded stays cached.
            for (0..ng) |g| {
                const t = m.table(seq, g);
                var i = t.blocks.items.len;
                while (i > t.first_live) {
                    i -= 1;
                    if (t.blocks.items[i] != none) m.pools[g].release(t.blocks.items[i]);
                }
                t.blocks.clearRetainingCapacity();
                t.first_live = 0;
            }
            return chain;
        }
        chain.blocks = best;
        chain.hash = c.hashes[best - 1];
        return chain;
    }

    /// The tokens of a sequence now have their K and V in the cache up to `n_computed`: hash the blocks that became
    /// full, in order, and make each one findable unless another block already holds the same contents.
    pub fn register(c: *PrefixCache, seq: SeqId, tokens: []const u32, n_computed: u32, chain: *Chain) void {
        const bs: usize = c.block_size;
        const persistent = if (c.hooks) |hk| hk.persistent else false;
        while ((@as(usize, chain.blocks) + 1) * bs <= n_computed) {
            const i = chain.blocks;
            const toks = tokens[@as(usize, i) * bs ..][0..bs];
            const h = prefix.blockHash(chain.hash, toks);
            for (0..c.m.cfgs.len) |g| {
                const t = c.m.table(seq, g);
                if (i < t.first_live or i >= t.blocks.items.len) continue;
                const id = t.blocks.items[i];
                if (c.m.pools[g].hashOf(id) != null) continue; // it is a cached block already
                if (c.groups[g].find(&c.m.pools[g], h) != null) continue; // another block holds these contents
                c.adopt(g, id, h, chain.hash, toks, persistent);
            }
            chain.hash = h;
            chain.blocks += 1;
        }
    }

    /// Hand at most `limit` not yet saved blocks to the persistent tier; returns how many it saved. Cheap when there
    /// are none. Blocks are immutable once hashed, so this may run at any time (the engine does it when idle).
    pub fn flush(c: *PrefixCache, limit: usize) usize {
        const hk = c.hooks orelse return 0;
        var done: usize = 0;
        while (c.n_dirty > 0 and done < limit) {
            const gi = &c.groups[c.cursor_g];
            if (c.cursor_id < gi.dirty.len) {
                const id = c.cursor_id;
                c.cursor_id += 1;
                if (!gi.dirty[id]) continue;
                gi.dirty[id] = false;
                c.n_dirty -= 1;
                hk.save(hk.ctx, c.cursor_g, c.m.pools[c.cursor_g].hashOf(id).?, gi.parent[id], c.blockTokens(c.cursor_g, id), id, false);
                done += 1;
            } else {
                c.cursor_g = (c.cursor_g + 1) % c.groups.len;
                c.cursor_id = 0;
            }
        }
        return done;
    }

    /// Check that the index and the pools agree: a block has a hash exactly when it is in its bucket's chain, no two
    /// blocks share a hash, and the dirty marks add up. For tests and debugging.
    pub fn verify(c: *const PrefixCache) error{Corrupt}!void {
        var dirty: u32 = 0;
        for (c.groups, 0..) |gi, g| {
            const pool = &c.m.pools[g];
            var hashed: u32 = 0;
            for (0..pool.nBlocks()) |id| {
                const b: u32 = @intCast(id);
                if (pool.hashOf(b)) |h| {
                    hashed += 1;
                    if (gi.find(pool, h) != b) return error.Corrupt;
                    if (gi.dirty[id]) dirty += 1;
                } else if (gi.dirty[id]) return error.Corrupt;
            }
            var chained: u32 = 0;
            for (gi.buckets, 0..) |head, bi| {
                var id = head;
                while (id != none) : (id = gi.next[id]) {
                    chained += 1;
                    if (chained > pool.nBlocks()) return error.Corrupt;
                    const h = pool.hashOf(id) orelse return error.Corrupt;
                    if (gi.bucket(h) != bi) return error.Corrupt;
                }
            }
            if (chained != hashed) return error.Corrupt;
        }
        if (dirty != c.n_dirty) return error.Corrupt;
    }
};
