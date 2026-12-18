//! A map from keys to values that remembers the order of use: the least recently used entry can be taken out. Entries
//! live in an array with a free list and are linked by index, so inserting and removing allocate only when the array
//! grows. The hash map underneath keeps a tombstone for every removal, so it is rehashed from time to time: a cache that
//! inserts and removes all day would otherwise end up with a table that has no free slots and slow lookups.
const std = @import("std");
const Allocator = std.mem.Allocator;

const none = std.math.maxInt(u32);

pub fn Lru(comptime K: type, comptime V: type) type {
    return struct {
        const Self = @This();

        const Node = struct { key: K, val: V, older: u32, newer: u32 };

        pub const Entry = struct { key: K, val: V };

        gpa: Allocator,
        map: std.AutoHashMapUnmanaged(K, u32) = .empty,
        nodes: std.ArrayList(Node) = .empty,
        free: std.ArrayList(u32) = .empty,
        oldest: u32 = none,
        newest: u32 = none,
        removals: usize = 0,

        pub fn init(gpa: Allocator) Self {
            return .{ .gpa = gpa };
        }

        pub fn deinit(l: *Self) void {
            l.map.deinit(l.gpa);
            l.nodes.deinit(l.gpa);
            l.free.deinit(l.gpa);
            l.* = undefined;
        }

        pub fn count(l: *const Self) usize {
            return l.map.count();
        }

        pub fn contains(l: *const Self, key: K) bool {
            return l.map.contains(key);
        }

        /// The value of `key` without changing its place in the order.
        pub fn get(l: *const Self, key: K) ?*V {
            const at = l.map.get(key) orelse return null;
            return &l.nodes.items[at].val;
        }

        fn unlink(l: *Self, at: u32) void {
            const n = &l.nodes.items[at];
            if (n.older != none) l.nodes.items[n.older].newer = n.newer else l.oldest = n.newer;
            if (n.newer != none) l.nodes.items[n.newer].older = n.older else l.newest = n.older;
        }

        fn linkNewest(l: *Self, at: u32) void {
            const n = &l.nodes.items[at];
            n.older = l.newest;
            n.newer = none;
            if (l.newest != none) l.nodes.items[l.newest].newer = at else l.oldest = at;
            l.newest = at;
        }

        /// Make `key` the most recently used entry.
        pub fn touch(l: *Self, key: K) void {
            const at = l.map.get(key) orelse return;
            if (l.newest == at) return;
            l.unlink(at);
            l.linkNewest(at);
        }

        /// Insert `key`, or replace its value; either way it becomes the most recently used entry.
        pub fn put(l: *Self, key: K, val: V) Allocator.Error!void {
            if (l.map.get(key)) |at| {
                l.nodes.items[at].val = val;
                l.touch(key);
                return;
            }
            const at: u32 = if (l.free.pop()) |id| id else blk: {
                try l.nodes.append(l.gpa, undefined);
                break :blk @intCast(l.nodes.items.len - 1);
            };
            errdefer l.free.append(l.gpa, at) catch {};
            try l.map.put(l.gpa, key, at);
            l.nodes.items[at] = .{ .key = key, .val = val, .older = none, .newer = none };
            l.linkNewest(at);
        }

        pub fn remove(l: *Self, key: K) ?V {
            const at = l.map.get(key) orelse return null;
            const val = l.nodes.items[at].val;
            l.unlink(at);
            _ = l.map.remove(key);
            l.free.append(l.gpa, at) catch {}; // the slot is merely not reused if this fails
            l.removals += 1;
            if (l.removals >= @max(64, l.map.capacity() / 4)) {
                l.map.rehash(std.hash_map.AutoContext(K){});
                l.removals = 0;
            }
            return val;
        }

        /// The least recently used entry, still in the map.
        pub fn peekOldest(l: *const Self) ?Entry {
            if (l.oldest == none) return null;
            const n = l.nodes.items[l.oldest];
            return .{ .key = n.key, .val = n.val };
        }

        pub fn popOldest(l: *Self) ?Entry {
            const e = l.peekOldest() orelse return null;
            _ = l.remove(e.key);
            return e;
        }
    };
}

const testing = std.testing;

test "the least recently used entry goes first, and touching changes the order" {
    var l = Lru(u32, u32).init(testing.allocator);
    defer l.deinit();
    try l.put(1, 10);
    try l.put(2, 20);
    try l.put(3, 30);
    try testing.expectEqual(@as(usize, 3), l.count());
    l.touch(1);
    try testing.expectEqual(@as(u32, 2), l.peekOldest().?.key);
    try testing.expectEqual(@as(u32, 20), l.popOldest().?.val);
    try testing.expectEqual(@as(u32, 3), l.popOldest().?.key);
    try testing.expectEqual(@as(u32, 1), l.popOldest().?.key);
    try testing.expect(l.popOldest() == null);
    // Replacing a value keeps one entry and makes it the newest.
    try l.put(5, 1);
    try l.put(6, 2);
    try l.put(5, 3);
    try testing.expectEqual(@as(usize, 2), l.count());
    try testing.expectEqual(@as(u32, 3), l.get(5).?.*);
    try testing.expectEqual(@as(u32, 6), l.peekOldest().?.key);
    try testing.expect(l.remove(9) == null);
    try testing.expectEqual(@as(u32, 2), l.remove(6).?);
    try testing.expect(!l.contains(6));
}

test "random operations agree with a plain model, through many removals" {
    var l = Lru(u32, u32).init(testing.allocator);
    defer l.deinit();
    var order: std.ArrayList(u32) = .empty; // oldest first
    defer order.deinit(testing.allocator);
    var prng = std.Random.DefaultPrng.init(5);
    const rng = prng.random();
    for (0..30000) |step| {
        const key = rng.uintLessThan(u32, 200);
        const at = std.mem.indexOfScalar(u32, order.items, key);
        switch (rng.uintLessThan(u8, 4)) {
            0, 1 => {
                try l.put(key, @intCast(step));
                if (at) |i| _ = order.orderedRemove(i);
                try order.append(testing.allocator, key);
            },
            2 => {
                try testing.expectEqual(at != null, l.remove(key) != null);
                if (at) |i| _ = order.orderedRemove(i);
            },
            else => {
                l.touch(key);
                if (at) |i| {
                    _ = order.orderedRemove(i);
                    try order.append(testing.allocator, key);
                }
            },
        }
        try testing.expectEqual(order.items.len, l.count());
        if (order.items.len > 0) try testing.expectEqual(order.items[0], l.peekOldest().?.key);
    }
    while (order.items.len > 0) try testing.expectEqual(order.orderedRemove(0), l.popOldest().?.key);
}
