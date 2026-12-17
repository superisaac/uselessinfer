//! Picks the next token from logits. Greedy, or sampling with the stages applied in llama.cpp's order: penalties, top-k,
//! top-p, min-p, then temperature and the draw. A request owns a `Sampler` (its parameters and its random stream); the
//! memory every sample needs lives in one `Scratch` shared by all requests of an engine, so sampling does not allocate
//! and many concurrent requests do not each hold a vocabulary-sized buffer.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Params = struct {
    /// At or below zero: greedy decoding (top-k, top-p, min-p and the seed are ignored; penalties still apply).
    temp: f32 = 0,
    /// Keep only the k most likely tokens; 0 keeps all.
    top_k: u32 = 0,
    /// Keep the smallest set of likeliest tokens whose probability reaches `top_p`; 1 keeps all.
    top_p: f32 = 1,
    /// Drop tokens less likely than `min_p` times the most likely one; 0 keeps all.
    min_p: f32 = 0,
    seed: u64 = 0,
    /// Divide positive logits and multiply negative ones by this for every token of the prompt or the output (the
    /// repetition penalty of Hugging Face and vLLM); 1 disables.
    repetition_penalty: f32 = 1,
    /// Subtract this from the logit of every token that occurs in the output (OpenAI semantics).
    presence_penalty: f32 = 0,
    /// Subtract this times the number of occurrences in the output from a token's logit (OpenAI semantics).
    frequency_penalty: f32 = 0,

    pub fn validate(p: Params) error{InvalidArgument}!void {
        if (!(std.math.isFinite(p.temp) and p.temp >= 0)) return error.InvalidArgument;
        if (!(p.top_p > 0 and p.top_p <= 1)) return error.InvalidArgument;
        if (!(p.min_p >= 0 and p.min_p <= 1)) return error.InvalidArgument;
        if (!(std.math.isFinite(p.repetition_penalty) and p.repetition_penalty > 0)) return error.InvalidArgument;
        if (!(std.math.isFinite(p.presence_penalty) and std.math.isFinite(p.frequency_penalty))) return error.InvalidArgument;
    }

    fn usesHistory(p: Params) bool {
        return p.repetition_penalty != 1 or p.presence_penalty != 0 or p.frequency_penalty != 0;
    }
};

/// The tokens a request has seen: the penalties look at them.
pub const History = struct {
    prompt: []const u32 = &.{},
    output: []const u32 = &.{},
};

const Candidate = struct { id: u32, logit: f32, weight: f32 = 0 };

/// Working memory of all samplers of an engine; one vocabulary-sized array each.
pub const Scratch = struct {
    gpa: Allocator,
    cands: []Candidate,
    /// The logits after the penalties.
    adjusted: []f32,
    /// Occurrences of a token in the output, and whether a token was already penalized; both are put back to zero
    /// after every use, so they are zero between calls.
    count: []u32,
    seen: []bool,

    pub fn init(gpa: Allocator, n_vocab: u32) Allocator.Error!Scratch {
        const cands = try gpa.alloc(Candidate, n_vocab);
        errdefer gpa.free(cands);
        const adjusted = try gpa.alloc(f32, n_vocab);
        errdefer gpa.free(adjusted);
        const count = try gpa.alloc(u32, n_vocab);
        errdefer gpa.free(count);
        const seen = try gpa.alloc(bool, n_vocab);
        @memset(count, 0);
        @memset(seen, false);
        return .{ .gpa = gpa, .cands = cands, .adjusted = adjusted, .count = count, .seen = seen };
    }

    pub fn deinit(sc: *Scratch) void {
        sc.gpa.free(sc.cands);
        sc.gpa.free(sc.adjusted);
        sc.gpa.free(sc.count);
        sc.gpa.free(sc.seen);
        sc.* = undefined;
    }

    /// `logits` with the penalties of `p` applied (a copy in the scratch; `logits` itself is left alone). Without any
    /// penalty it is `logits` as it is. Token ids at or above the vocabulary are ignored.
    pub fn penalize(sc: *Scratch, p: Params, logits: []const f32, hist: History) []const f32 {
        if (!p.usesHistory()) return logits;
        const x = sc.adjusted[0..logits.len];
        @memcpy(x, logits);
        const n = logits.len;
        if (p.repetition_penalty != 1) {
            for ([_][]const u32{ hist.prompt, hist.output }) |tokens| for (tokens) |t| {
                if (t >= n or sc.seen[t]) continue;
                sc.seen[t] = true;
                x[t] = if (x[t] > 0) x[t] / p.repetition_penalty else x[t] * p.repetition_penalty;
            };
            for ([_][]const u32{ hist.prompt, hist.output }) |tokens| for (tokens) |t| {
                if (t < n) sc.seen[t] = false;
            };
        }
        if (p.presence_penalty != 0 or p.frequency_penalty != 0) {
            for (hist.output) |t| {
                if (t < n) sc.count[t] += 1;
            }
            for (hist.output) |t| {
                if (t >= n or sc.count[t] == 0) continue;
                x[t] -= p.frequency_penalty * @as(f32, @floatFromInt(sc.count[t])) + p.presence_penalty;
                sc.count[t] = 0;
            }
        }
        return x;
    }
};

pub const Sampler = struct {
    params: Params,
    prng: std.Random.DefaultPrng,

    pub fn init(params: Params) Sampler {
        return .{ .params = params, .prng = std.Random.DefaultPrng.init(params.seed) };
    }

    pub fn sample(s: *Sampler, sc: *Scratch, logits: []const f32, hist: History) u32 {
        std.debug.assert(logits.len == sc.cands.len and logits.len > 0);
        const p = s.params;
        const x = sc.penalize(p, logits, hist);
        if (!(p.temp > 0)) return argmax(x);

        for (x, sc.cands, 0..) |l, *c, i| c.* = .{ .id = @intCast(i), .logit = if (std.math.isNan(l)) -std.math.inf(f32) else l };
        var live: []Candidate = sc.cands;
        const sorted = (p.top_k > 0 and p.top_k < live.len) or p.top_p < 1;
        if (p.top_k > 0 and p.top_k < live.len) {
            live = selectTop(live, p.top_k);
        } else if (p.top_p < 1) {
            std.mem.sort(Candidate, live, {}, ranksHigher);
        }
        if (sorted and p.top_p < 1) live = live[0..nucleus(live, p.top_p)];

        var top = live[0].logit; // best first when `sorted`; otherwise find the maximum
        if (!sorted) for (live[1..]) |c| {
            top = @max(top, c.logit);
        };
        if (p.min_p > 0) live = minP(live, top, p.min_p, sorted);

        // temperature, then draw from the remaining set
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

/// Keep the candidates whose probability is at least `min_p` times the best one's: `logit >= top + ln(min_p)`, whatever
/// the normalization. Best-first input (`sorted`) is cut; otherwise the survivors are moved to the front.
fn minP(live: []Candidate, top: f32, min_p: f32, sorted: bool) []Candidate {
    const floor = top + @log(min_p);
    if (sorted) {
        var n: usize = 1; // the best always stays
        while (n < live.len and live[n].logit >= floor) n += 1;
        return live[0..n];
    }
    var n: usize = 0;
    for (live) |c| {
        if (c.logit >= floor) {
            live[n] = c;
            n += 1;
        }
    }
    return live[0..n];
}

pub const TokenLogprob = struct { token: u32, logprob: f32 };

/// Log-probabilities from the raw logits (before penalties and temperature): the one of `chosen`, and the `top.len`
/// likeliest tokens, best first, written to `top` (fewer when the vocabulary is smaller). Accumulated in f64.
pub fn logprobs(sc: *Scratch, logits: []const f32, chosen: u32, top: []TokenLogprob) struct { chosen: f32, n_top: usize } {
    var max: f64 = -std.math.inf(f64);
    for (logits) |x| {
        if (!std.math.isNan(x)) max = @max(max, x);
    }
    var sum: f64 = 0;
    for (logits) |x| {
        if (!std.math.isNan(x)) sum += @exp(@as(f64, x) - max);
    }
    const log_z = max + @log(sum);
    const n_top = @min(top.len, logits.len);
    if (n_top > 0) {
        for (logits, sc.cands, 0..) |x, *c, i| c.* = .{ .id = @intCast(i), .logit = if (std.math.isNan(x)) -std.math.inf(f32) else x };
        const best = selectTop(sc.cands, n_top);
        for (best, top[0..n_top]) |c, *out| out.* = .{ .token = c.id, .logprob = @floatCast(@as(f64, c.logit) - log_z) };
    }
    return .{ .chosen = @floatCast(@as(f64, logits[chosen]) - log_z), .n_top = n_top };
}

/// Index of the largest logit; the first one wins ties and NaNs never win (if every logit is NaN, the last index).
/// Two vector passes over the logits, which a step runs once per request: the largest value (`@max` ignores a NaN
/// operand), then the first element equal to it.
pub fn argmax(logits: []const f32) u32 {
    const L = 16;
    const V = @Vector(L, f32);
    var most: V = @splat(-std.math.inf(f32));
    var i: usize = 0;
    while (i + L <= logits.len) : (i += L) most = @max(most, @as(V, logits[i..][0..L].*));
    var m = @reduce(.Max, most);
    for (logits[i..]) |x| m = @max(m, x);

    i = 0;
    while (i + L <= logits.len) : (i += L) {
        const hits = @as(V, logits[i..][0..L].*) == @as(V, @splat(m));
        if (@reduce(.Or, hits)) return @intCast(i + std.mem.indexOfScalar(bool, &@as([L]bool, hits), true).?);
    }
    for (logits[i..], i..) |x, j| if (x == m) return @intCast(j);
    return @intCast(logits.len - 1);
}

/// The plain loop `argmax` replaced, as its oracle.
fn argmaxScalar(logits: []const f32) u32 {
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

/// A scratch and a sampler for tests.
const Rig = struct {
    sc: Scratch,
    s: Sampler,

    fn init(n_vocab: u32, p: Params) !Rig {
        return .{ .sc = try Scratch.init(testing.allocator, n_vocab), .s = Sampler.init(p) };
    }

    fn deinit(r: *Rig) void {
        r.sc.deinit();
    }

    fn sample(r: *Rig, logits: []const f32) u32 {
        return r.s.sample(&r.sc, logits, .{});
    }
};

test "argmax takes the first of equal maxima and ignores NaN" {
    try testing.expectEqual(@as(u32, 1), argmax(&.{ 1, 5, 5, 2 }));
    try testing.expectEqual(@as(u32, 2), argmax(&.{ std.math.nan(f32), 1, 3 }));
    try testing.expectEqual(@as(u32, 0), argmax(&.{-1}));
    try testing.expectEqual(@as(u32, 0), argmax(&.{ -std.math.inf(f32), -std.math.inf(f32) }));
    try testing.expectEqual(@as(u32, 2), argmax(&.{ std.math.nan(f32), std.math.nan(f32), std.math.nan(f32) })); // nothing wins
}

test "the vector argmax is the scalar loop, ties and NaNs and infinities included" {
    var prng = std.Random.DefaultPrng.init(7);
    const rng = prng.random();
    var buf: [200]f32 = undefined;
    // Few distinct values, so that ties are everywhere; lengths on both sides of the vector width and of its multiples.
    const specials = [_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32), 0, -0.0 };
    for (0..2000) |_| {
        const n = rng.intRangeAtMost(usize, 1, buf.len);
        const x = buf[0..n];
        for (x) |*v| v.* = @floatFromInt(rng.intRangeAtMost(i32, -3, 3));
        for (0..rng.uintLessThan(usize, 4)) |_| x[rng.uintLessThan(usize, n)] = specials[rng.uintLessThan(usize, specials.len)];
        try testing.expectEqual(argmaxScalar(x), argmax(x));
    }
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
    var s = try Rig.init(4, .{ .temp = 0, .top_k = 2, .top_p = 0.1, .min_p = 0.5, .seed = 9 });
    defer s.deinit();
    try testing.expectEqual(@as(u32, 2), s.sample(&.{ 0.1, 0.2, 3, 0.4 }));
}

test "top-k 1 and a tiny top-p are deterministic" {
    const logits = [_]f32{ 0.5, 2.5, 1, 2.4 };
    for ([_]Params{ .{ .temp = 1.5, .top_k = 1 }, .{ .temp = 1.5, .top_p = 0.01 }, .{ .temp = 1.5, .min_p = 1 } }) |p| {
        var s = try Rig.init(4, p);
        defer s.deinit();
        for (0..50) |_| try testing.expectEqual(@as(u32, 1), s.sample(&logits));
    }
}

test "samples follow the softmax distribution" {
    var s = try Rig.init(3, .{ .temp = 1, .seed = 42 });
    defer s.deinit();
    const logits = [_]f32{ 0, @log(2.0), @log(1.0) }; // probabilities 0.25, 0.5, 0.25
    var counts = [_]u32{ 0, 0, 0 };
    const n = 20000;
    for (0..n) |_| counts[s.sample(&logits)] += 1;
    try testing.expectApproxEqAbs(@as(f32, 0.25), @as(f32, @floatFromInt(counts[0])) / n, 0.015);
    try testing.expectApproxEqAbs(@as(f32, 0.5), @as(f32, @floatFromInt(counts[1])) / n, 0.015);
    try testing.expectApproxEqAbs(@as(f32, 0.25), @as(f32, @floatFromInt(counts[2])) / n, 0.015);
}

test "top-k, top-p and min-p cut the tail, temperature sharpens" {
    // probabilities 0.5, 0.3, 0.15, 0.05
    const logits = [_]f32{ @log(0.5), @log(0.3), @log(0.15), @log(0.05) };
    var counts = [_]u32{ 0, 0, 0, 0 };
    var s = try Rig.init(4, .{ .temp = 1, .top_p = 0.7, .seed = 1 });
    defer s.deinit();
    for (0..4000) |_| counts[s.sample(&logits)] += 1;
    // 0.5 < 0.7 <= 0.8: the nucleus is the two best tokens.
    try testing.expectEqual(@as(u32, 0), counts[2] + counts[3]);
    try testing.expect(counts[0] > counts[1]);

    var k2 = try Rig.init(4, .{ .temp = 1, .top_k = 3, .seed = 1 });
    defer k2.deinit();
    counts = .{ 0, 0, 0, 0 };
    for (0..4000) |_| counts[k2.sample(&logits)] += 1;
    try testing.expectEqual(@as(u32, 0), counts[3]);
    try testing.expect(counts[2] > 0);

    // min-p 0.4: the bar is 0.4 * 0.5 = 0.2, so only the first two tokens clear it; 0.25 lets the third in (0.125).
    for ([_]struct { min_p: f32, kept: usize }{ .{ .min_p = 0.4, .kept = 2 }, .{ .min_p = 0.25, .kept = 3 }, .{ .min_p = 0.05, .kept = 4 } }) |c| {
        // Both with the sort of top-k / top-p in front and without.
        for ([_]Params{ .{ .temp = 1, .min_p = c.min_p, .seed = 3 }, .{ .temp = 1, .min_p = c.min_p, .top_k = 4, .seed = 3 }, .{ .temp = 1, .min_p = c.min_p, .top_p = 0.999, .seed = 3 } }) |p| {
            var mp = try Rig.init(4, p);
            defer mp.deinit();
            counts = .{ 0, 0, 0, 0 };
            for (0..4000) |_| counts[mp.sample(&logits)] += 1;
            for (counts, 0..) |n, i| try testing.expect((i < c.kept) == (n > 0));
        }
    }

    var cold = try Rig.init(4, .{ .temp = 0.02, .seed = 1 });
    defer cold.deinit();
    for (0..200) |_| try testing.expectEqual(@as(u32, 0), cold.sample(&logits));
}

test "the same seed repeats, another seed differs" {
    var logits: [50]f32 = undefined;
    for (&logits, 0..) |*x, i| x.* = @as(f32, @floatFromInt(i % 7)) * 0.3;
    var draws: [3][20]u32 = undefined;
    for (&draws, [_]u64{ 5, 5, 6 }) |*d, seed| {
        var s = try Rig.init(50, .{ .temp = 1, .top_k = 20, .top_p = 0.9, .min_p = 0.01, .seed = seed });
        defer s.deinit();
        for (d) |*t| t.* = s.sample(&logits);
    }
    try testing.expectEqualSlices(u32, &draws[0], &draws[1]);
    try testing.expect(!std.mem.eql(u32, &draws[0], &draws[2]));
}

test "penalties adjust the logits as defined" {
    var sc = try Scratch.init(testing.allocator, 5);
    defer sc.deinit();
    const logits = [_]f32{ 2, -2, 1, 0.5, 4 };
    const hist: History = .{ .prompt = &.{ 0, 1 }, .output = &.{ 1, 1, 2, 9 } }; // 9 is outside the vocabulary
    // No penalty: the very same slice.
    try testing.expect((sc.penalize(.{}, &logits, hist)).ptr == &logits);
    // Repetition 2 over prompt and output (each token once): 0 and 2 are positive and halve, 1 is negative and doubles.
    try testing.expectEqualSlices(f32, &.{ 1, -4, 0.5, 0.5, 4 }, sc.penalize(.{ .repetition_penalty = 2 }, &logits, hist));
    // Presence 0.5 and frequency 0.25 look at the output only: token 1 occurs twice, token 2 once.
    try testing.expectEqualSlices(f32, &.{ 2, -3, 0.25, 0.5, 4 }, sc.penalize(.{ .presence_penalty = 0.5, .frequency_penalty = 0.25 }, &logits, hist));
    // All three at once; the multiplicative one comes first.
    try testing.expectEqualSlices(f32, &.{ 1, -5, -0.25, 0.5, 4 }, sc.penalize(.{ .repetition_penalty = 2, .presence_penalty = 0.5, .frequency_penalty = 0.25 }, &logits, hist));
    // The scratch counters are back to zero, so the result does not depend on earlier calls.
    try testing.expectEqualSlices(f32, &.{ 2, -3, 0.25, 0.5, 4 }, sc.penalize(.{ .presence_penalty = 0.5, .frequency_penalty = 0.25 }, &logits, hist));
    for (sc.count, sc.seen) |c, v| try testing.expect(c == 0 and !v);
    try testing.expectEqualSlices(f32, &.{ 2, -2, 1, 0.5, 4 }, &logits); // the input is never modified
}

test "greedy decoding applies the penalties" {
    var rig = try Rig.init(3, .{ .repetition_penalty = 4 });
    defer rig.deinit();
    const logits = [_]f32{ 3, 1, 0.9 };
    try testing.expectEqual(@as(u32, 0), rig.s.sample(&rig.sc, &logits, .{}));
    // Token 0 was seen: 3 / 4 = 0.75 drops below the others.
    try testing.expectEqual(@as(u32, 1), rig.s.sample(&rig.sc, &logits, .{ .output = &.{0} }));
}

test "log-probabilities against a direct computation" {
    var sc = try Scratch.init(testing.allocator, 6);
    defer sc.deinit();
    const logits = [_]f32{ 1, 3, -1, 2.5, 0, 3 };
    var z: f64 = 0;
    for (logits) |x| z += @exp(@as(f64, x));
    var top: [3]TokenLogprob = undefined;
    const r = logprobs(&sc, &logits, 3, &top);
    try testing.expectApproxEqAbs(@as(f32, @floatCast(2.5 - @log(z))), r.chosen, 1e-6);
    try testing.expectEqual(@as(usize, 3), r.n_top);
    // Best first, the lower id first among equals (tokens 1 and 5 both have the logit 3).
    try testing.expectEqual(@as(u32, 1), top[0].token);
    try testing.expectEqual(@as(u32, 5), top[1].token);
    try testing.expectEqual(@as(u32, 3), top[2].token);
    try testing.expectApproxEqAbs(@as(f32, @floatCast(3 - @log(z))), top[0].logprob, 1e-6);
    // More requested than the vocabulary has.
    var many: [9]TokenLogprob = undefined;
    const all = logprobs(&sc, &logits, 0, &many);
    try testing.expectEqual(@as(usize, 6), all.n_top);
    var total: f64 = 0;
    for (many[0..all.n_top]) |t| total += @exp(@as(f64, t.logprob));
    try testing.expectApproxEqAbs(@as(f64, 1), total, 1e-6);
    // Nothing requested: just the chosen token's.
    try testing.expectEqual(@as(usize, 0), logprobs(&sc, &logits, 2, &.{}).n_top);
}

test "parameters are validated" {
    try (Params{}).validate();
    try (Params{ .temp = 0.8, .top_k = 40, .top_p = 0.95, .min_p = 0.05, .repetition_penalty = 1.1, .presence_penalty = -0.5 }).validate();
    for ([_]Params{
        .{ .temp = -1 },
        .{ .temp = std.math.nan(f32) },
        .{ .top_p = 0 },
        .{ .top_p = 1.5 },
        .{ .min_p = -0.1 },
        .{ .min_p = 1.1 },
        .{ .repetition_penalty = 0 },
        .{ .repetition_penalty = std.math.inf(f32) },
        .{ .presence_penalty = std.math.nan(f32) },
        .{ .frequency_penalty = std.math.inf(f32) },
    }) |p| try testing.expectError(error.InvalidArgument, p.validate());
}
