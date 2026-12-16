//! Picks the next token from logits: greedy, or sampling with top-k, top-p and temperature
//! applied in the order llama.cpp uses (top-k, top-p, then temperature). Everything it needs is
//! allocated up front, so sampling does not allocate.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Params = struct {
    /// At or below zero: greedy decoding (the other fields are ignored).
    temp: f32 = 0,
    /// Keep only the k most likely tokens; 0 keeps all.
    top_k: u32 = 0,
    /// Keep the smallest set of likeliest tokens whose probability reaches `top_p`; 1 keeps all.
    top_p: f32 = 1,
    seed: u64 = 0,
};

const Candidate = struct { id: u32, logit: f32, weight: f32 = 0 };

pub const Sampler = struct {
    gpa: Allocator,
    params: Params,
    prng: std.Random.DefaultPrng,
    cands: []Candidate,

    pub fn init(gpa: Allocator, n_vocab: u32, params: Params) Allocator.Error!Sampler {
        return .{
            .gpa = gpa,
            .params = params,
            .prng = std.Random.DefaultPrng.init(params.seed),
            .cands = try gpa.alloc(Candidate, n_vocab),
        };
    }

    pub fn deinit(s: *Sampler) void {
        s.gpa.free(s.cands);
        s.* = undefined;
    }

    pub fn sample(s: *Sampler, logits: []const f32) u32 {
        std.debug.assert(logits.len == s.cands.len and logits.len > 0);
        const p = s.params;
        if (!(p.temp > 0)) return argmax(logits);

        for (logits, s.cands, 0..) |x, *c, i| c.* = .{ .id = @intCast(i), .logit = if (std.math.isNan(x)) -std.math.inf(f32) else x };
        var live: []Candidate = s.cands;
        const sorted = (p.top_k > 0 and p.top_k < live.len) or p.top_p < 1;
        if (p.top_k > 0 and p.top_k < live.len) {
            live = selectTop(live, p.top_k);
        } else if (p.top_p < 1) {
            std.mem.sort(Candidate, live, {}, ranksHigher);
        }
        if (sorted and p.top_p < 1) live = live[0..nucleus(live, p.top_p)];

        // temperature, then draw from the remaining set
        var top = live[0].logit; // best first when `sorted`; otherwise find the maximum
        if (!sorted) for (live[1..]) |c| {
            top = @max(top, c.logit);
        };
        var total: f64 = 0;
        for (live) |*c| {
            c.weight = @exp((c.logit - top) / p.temp);
            total += c.weight;
        }
        var r = s.prng.random().float(f64) * total;
        for (live) |c| {
            r -= c.weight;
            if (r < 0) return c.id;
        }
        return live[live.len - 1].id; // rounding left a sliver
    }
};

/// Index of the largest logit; the first one wins ties and NaNs never win.
pub fn argmax(logits: []const f32) u32 {
    var best: usize = 0;
    for (logits[1..], 1..) |x, i| {
        if (x > logits[best] or std.math.isNan(logits[best])) best = i;
    }
    return @intCast(best);
}

/// Candidate order: higher logit first, lower id first on ties (so results are deterministic).
fn ranksHigher(_: void, a: Candidate, b: Candidate) bool {
    return a.logit > b.logit or (a.logit == b.logit and a.id < b.id);
}

fn ranksLower(a: Candidate, b: Candidate) bool {
    return ranksHigher({}, b, a);
}

fn siftDown(heap: []Candidate, start: usize) void {
    var i = start;
    while (true) {
        const left = 2 * i + 1;
        if (left >= heap.len) return;
        var child = left;
        if (left + 1 < heap.len and ranksLower(heap[left + 1], heap[left])) child = left + 1;
        if (!ranksLower(heap[child], heap[i])) return;
        std.mem.swap(Candidate, &heap[i], &heap[child]);
        i = child;
    }
}

/// Moves the `k` best candidates to the front, best first, without sorting the rest (a min-heap
/// of size k: O(n log k)). Returns that prefix.
fn selectTop(c: []Candidate, k: usize) []Candidate {
    const heap = c[0..k];
    var i = k / 2;
    while (i > 0) {
        i -= 1;
        siftDown(heap, i);
    }
    for (c[k..]) |x| {
        if (ranksLower(heap[0], x)) {
            heap[0] = x;
            siftDown(heap, 0);
        }
    }
    // Repeatedly parking the minimum at the end leaves the heap ordered best first.
    var n = k;
    while (n > 1) {
        n -= 1;
        std.mem.swap(Candidate, &heap[0], &heap[n]);
        siftDown(heap[0..n], 0);
    }
    return heap;
}

/// How many of the best-first candidates make up the nucleus: the shortest prefix whose softmax
/// probability reaches `top_p` (at least one).
fn nucleus(sorted: []Candidate, top_p: f32) usize {
    const top = sorted[0].logit;
    var total: f64 = 0;
    for (sorted) |*c| {
        c.weight = @exp(c.logit - top);
        total += c.weight;
    }
    var cum: f64 = 0;
    for (sorted, 1..) |c, n| {
        cum += c.weight / total;
        if (cum >= top_p) return n;
    }
    return sorted.len;
}

const testing = std.testing;

test "argmax takes the first of equal maxima and ignores NaN" {
    try testing.expectEqual(@as(u32, 1), argmax(&.{ 1, 5, 5, 2 }));
    try testing.expectEqual(@as(u32, 2), argmax(&.{ std.math.nan(f32), 1, 3 }));
    try testing.expectEqual(@as(u32, 0), argmax(&.{-1}));
}

test "selectTop agrees with a full sort" {
    var prng = std.Random.DefaultPrng.init(7);
    const r = prng.random();
    var all: [300]Candidate = undefined;
    var work: [300]Candidate = undefined;
    for ([_]usize{ 1, 2, 5, 40, 299, 300 }) |k| {
        for (&all, 0..) |*c, i| c.* = .{ .id = @intCast(i), .logit = @floatFromInt(r.intRangeAtMost(i32, -20, 20)) }; // many ties
        work = all;
        const top = selectTop(&work, k);
        std.mem.sort(Candidate, &all, {}, ranksHigher);
        for (top, all[0..k]) |a, b| {
            try testing.expectEqual(b.id, a.id);
            try testing.expectEqual(b.logit, a.logit);
        }
    }
}

test "greedy ignores the other settings" {
    var s = try Sampler.init(testing.allocator, 4, .{ .temp = 0, .top_k = 2, .top_p = 0.1, .seed = 9 });
    defer s.deinit();
    try testing.expectEqual(@as(u32, 2), s.sample(&.{ 0.1, 0.2, 3, 0.4 }));
}

test "top-k 1 and a tiny top-p are deterministic" {
    const logits = [_]f32{ 0.5, 2.5, 1, 2.4 };
    for ([_]Params{ .{ .temp = 1.5, .top_k = 1 }, .{ .temp = 1.5, .top_p = 0.01 } }) |p| {
        var s = try Sampler.init(testing.allocator, 4, p);
        defer s.deinit();
        for (0..50) |_| try testing.expectEqual(@as(u32, 1), s.sample(&logits));
    }
}

test "samples follow the softmax distribution" {
    var s = try Sampler.init(testing.allocator, 3, .{ .temp = 1, .seed = 42 });
    defer s.deinit();
    const logits = [_]f32{ 0, @log(2.0), @log(1.0) }; // probabilities 0.25, 0.5, 0.25
    var counts = [_]u32{ 0, 0, 0 };
    const n = 20000;
    for (0..n) |_| counts[s.sample(&logits)] += 1;
    try testing.expectApproxEqAbs(@as(f32, 0.25), @as(f32, @floatFromInt(counts[0])) / n, 0.015);
    try testing.expectApproxEqAbs(@as(f32, 0.5), @as(f32, @floatFromInt(counts[1])) / n, 0.015);
    try testing.expectApproxEqAbs(@as(f32, 0.25), @as(f32, @floatFromInt(counts[2])) / n, 0.015);
}

test "top-k and top-p cut the tail, temperature sharpens" {
    // probabilities 0.5, 0.3, 0.15, 0.05
    const logits = [_]f32{ @log(0.5), @log(0.3), @log(0.15), @log(0.05) };
    var counts = [_]u32{ 0, 0, 0, 0 };
    var s = try Sampler.init(testing.allocator, 4, .{ .temp = 1, .top_p = 0.7, .seed = 1 });
    defer s.deinit();
    for (0..4000) |_| counts[s.sample(&logits)] += 1;
    // 0.5 < 0.7 <= 0.8: the nucleus is the two best tokens.
    try testing.expectEqual(@as(u32, 0), counts[2] + counts[3]);
    try testing.expect(counts[0] > counts[1]);

    var k2 = try Sampler.init(testing.allocator, 4, .{ .temp = 1, .top_k = 3, .seed = 1 });
    defer k2.deinit();
    counts = .{ 0, 0, 0, 0 };
    for (0..4000) |_| counts[k2.sample(&logits)] += 1;
    try testing.expectEqual(@as(u32, 0), counts[3]);
    try testing.expect(counts[2] > 0);

    var cold = try Sampler.init(testing.allocator, 4, .{ .temp = 0.02, .seed = 1 });
    defer cold.deinit();
    for (0..200) |_| try testing.expectEqual(@as(u32, 0), cold.sample(&logits));
}

test "the same seed repeats, another seed differs" {
    var logits: [50]f32 = undefined;
    for (&logits, 0..) |*x, i| x.* = @as(f32, @floatFromInt(i % 7)) * 0.3;
    var draws: [3][20]u32 = undefined;
    for (&draws, [_]u64{ 5, 5, 6 }) |*d, seed| {
        var s = try Sampler.init(testing.allocator, 50, .{ .temp = 1, .top_k = 20, .top_p = 0.9, .seed = seed });
        defer s.deinit();
        for (d) |*t| t.* = s.sample(&logits);
    }
    try testing.expectEqualSlices(u32, &draws[0], &draws[1]);
    try testing.expect(!std.mem.eql(u32, &draws[0], &draws[2]));
}
