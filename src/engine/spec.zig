//! Speculative decoding by prompt lookup: where the drafts come from, and the per-request controller that keeps them
//! cheap. A draft is a guess of the tokens that follow a request's tokens; the engine computes it together with the real
//! next token and keeps as much of it as the model agrees with (docs/plans/m7-speculative.md).
const std = @import("std");

/// Most tokens that may be drafted for one request in one step.
pub const max_draft_limit = 64;
/// Longest n-gram the lookup tries (it is only a bound on the work per step).
pub const max_ngram_limit = 32;

/// Anything that can guess what follows `tokens`: write at most `out.len` tokens to `out` and return how many. The lookup
/// below is the default; a draft model would be another one, and the tests script one.
pub const Source = struct {
    ctx: ?*anyopaque = null,
    propose: *const fn (ctx: ?*anyopaque, tokens: []const u32, out: []u32) usize,
};

pub const Config = struct {
    /// Most tokens drafted for one request in one step; 0 turns speculation off.
    max_draft: u32 = 0,
    /// The lookup tries the last `ngram_max` tokens of a request, then fewer, down to `ngram_min`. 0 leaves it to the model
    /// (`resolved`).
    ngram_max: u32 = 0,
    ngram_min: u32 = 0,
    /// Replaces the lookup.
    source: ?Source = null,

    /// A wrong guess costs more in a model with experts (the extra tokens of the step wake more of them), so there the
    /// lookup asks for more evidence: measured on OLMoE, n-grams of 4 to 6 turn a loss of 5% on ordinary text into a gain
    /// where 2 to 3 are best for a dense model.
    pub const dense_ngrams = [2]u32{ 2, 3 };
    pub const moe_ngrams = [2]u32{ 4, 6 };

    /// The n-gram lengths filled in for a model with (`moe`) or without experts, where the settings left them at 0.
    pub fn resolved(c: Config, moe: bool) Config {
        var r = c;
        const auto = if (moe) moe_ngrams else dense_ngrams;
        if (r.ngram_min == 0) r.ngram_min = auto[0];
        if (r.ngram_max == 0) r.ngram_max = @max(r.ngram_min, auto[1]);
        return r;
    }

    /// Settings that make no sense (also fine on a config that is not resolved yet; check again once it is).
    pub fn validate(c: Config) error{InvalidArgument}!void {
        if (c.max_draft > max_draft_limit) return error.InvalidArgument;
        if (c.max_draft == 0 or c.source != null) return;
        if (c.ngram_max > max_ngram_limit) return error.InvalidArgument;
        if (c.ngram_min != 0 and c.ngram_max != 0 and c.ngram_max < c.ngram_min) return error.InvalidArgument;
    }

    /// A draft for a request whose tokens are `tokens`, at most `out.len` of them; returns its length. The config must be
    /// resolved (the engine does it): an n-gram length of 0 would silently draft nothing.
    pub fn propose(c: Config, tokens: []const u32, out: []u32) usize {
        if (c.source) |s| return @min(s.propose(s.ctx, tokens, out), out.len);
        std.debug.assert(c.ngram_min > 0 and c.ngram_max >= c.ngram_min);
        return lookup(tokens, c.ngram_max, c.ngram_min, out);
    }
};

/// Prompt lookup: find where the last `n` tokens occurred before, for `n` from `ngram_max` down to `ngram_min`, and
/// guess that what followed them then follows them now. Of the earlier occurrences of the longest `n` that has any, the
/// one with the longest continuation wins (the latest on a tie, and the search stops at one that fills `out`): a text
/// that repeats with period `p` drafts `p` tokens from the latest copy and more from an older one. The continuation may
/// run up to the end of `tokens`. Nothing is allocated; the search is linear in `tokens.len` per `n`.
pub fn lookup(tokens: []const u32, ngram_max: u32, ngram_min: u32, out: []u32) usize {
    const len = tokens.len;
    if (out.len == 0 or ngram_min == 0 or len < 2) return 0;
    var n: usize = @min(ngram_max, len - 1);
    while (n >= ngram_min) : (n -= 1) {
        const tail = tokens[len - n ..];
        var best_start: usize = 0;
        var best_len: usize = 0;
        var i = len - n; // the occurrences start at len - n - 1 and before
        while (i > 0) {
            i -= 1;
            if (tokens[i] != tail[0] or !std.mem.eql(u32, tokens[i..][0..n], tail)) continue;
            const start = i + n;
            const avail = @min(len - start, out.len);
            if (avail > best_len) {
                best_len = avail;
                best_start = start;
                if (avail == out.len) break;
            }
        }
        if (best_len > 0) {
            @memcpy(out[0..best_len], tokens[best_start..][0..best_len]);
            return best_len;
        }
    }
    return 0;
}

/// What the engine remembers of how drafting went for one request, so that drafts that do not work stop costing.
/// The next draft is as long as what was accepted last time plus one (twice as long when all of it was accepted, up to
/// `max_draft`); a draft that is rejected in full makes the request skip the next 1, 3, 7 and then 15 steps (it is
/// tried again after that), and the first accepted token clears it.
pub const State = struct {
    /// Longest draft to ask for next; starts unbounded (the scheduler clips it to `max_draft`).
    cap: u32 = std.math.maxInt(u32),
    /// Steps still to go without a draft.
    skip: u32 = 0,
    /// Drafts rejected in full, one after the other.
    fails: u32 = 0,

    /// After a step that carried a draft of `drafted` (> 0) tokens, of which the model agreed with `accepted`.
    pub fn record(st: *State, drafted: u32, accepted: u32, max_draft: u32) void {
        std.debug.assert(drafted > 0 and accepted <= drafted);
        if (accepted == 0) {
            st.fails +|= 1;
            st.skip = (@as(u32, 1) << @intCast(@min(st.fails, 4))) - 1;
            st.cap = 1;
            return;
        }
        st.fails = 0;
        st.skip = 0;
        st.cap = if (accepted == drafted) @min(max_draft, 2 * drafted) else accepted + 1;
    }

    /// The scheduler has an occasion to draft for this request: false while it is backing off (and counts the step).
    pub fn ready(st: *State) bool {
        if (st.skip == 0) return true;
        st.skip -= 1;
        return false;
    }
};

const testing = std.testing;

fn expectLookup(tokens: []const u32, ngram_max: u32, ngram_min: u32, room: usize, want: []const u32) !void {
    var out: [16]u32 = undefined;
    const n = lookup(tokens, ngram_max, ngram_min, out[0..room]);
    try testing.expectEqualSlices(u32, want, out[0..n]);
}

test "the tokens after the last earlier occurrence of the tail are the draft" {
    // The tail 1 2 3 occurred at the start, followed by 4 5 1 2 3; the draft is cut where `out` ends.
    try expectLookup(&.{ 1, 2, 3, 4, 5, 1, 2, 3 }, 3, 2, 4, &.{ 4, 5, 1, 2 });
    try expectLookup(&.{ 1, 2, 3, 4, 5, 1, 2, 3 }, 3, 2, 16, &.{ 4, 5, 1, 2, 3 }); // or up to the end of the tokens
    try expectLookup(&.{ 7, 7, 1, 2, 9, 9, 1, 2 }, 2, 2, 8, &.{ 9, 9, 1, 2 });
}

test "a longer n-gram wins over a shorter one, and a shorter one is tried when the longer has no match" {
    // The tail 6 1 2 never occurred, but 1 2 did, twice; the latest one with a full-length continuation is taken.
    const tokens = [_]u32{ 9, 1, 2, 7, 8, 1, 2, 6, 6, 1, 2 };
    try expectLookup(&tokens, 3, 2, 4, &.{ 6, 6, 1, 2 });
    // With a longer tail that does occur, that occurrence decides: 5 1 2 (at 0) is followed by 3, not by 4.
    try expectLookup(&.{ 5, 1, 2, 3, 0, 1, 2, 4, 5, 1, 2 }, 3, 1, 1, &.{3});
    try expectLookup(&.{ 5, 1, 2, 3, 0, 1, 2, 4, 5, 1, 2 }, 2, 1, 1, &.{4}); // the latest 1 2 is followed by 4
    // No occurrence of any tail of length >= ngram_min: nothing.
    try expectLookup(&.{ 1, 2, 3, 4 }, 3, 1, 4, &.{});
    try expectLookup(&.{ 1, 2, 3, 1 }, 3, 2, 4, &.{}); // 3 1 occurred once, and 1 alone is below ngram_min
    try expectLookup(&.{ 1, 2, 3, 1 }, 3, 1, 4, &.{ 2, 3, 1 }); // with ngram_min 1 the single 1 will do
}

test "the longest continuation beats the latest copy, and ties go to the latest" {
    // Period 1: the latest copy of the tail 5 5 is followed by one token, the oldest by four.
    try expectLookup(&.{ 5, 5, 5, 5, 5, 5 }, 2, 2, 4, &.{ 5, 5, 5, 5 });
    try expectLookup(&.{ 5, 5, 5, 5, 5, 5 }, 2, 2, 2, &.{ 5, 5 });
    // Period 3 (1 2 3 1 2 3 1 2): n = 3 tail 3 1 2 at 2, then at 5 (the tail itself); only the first is earlier.
    try expectLookup(&.{ 1, 2, 3, 1, 2, 3, 1, 2 }, 3, 3, 8, &.{ 3, 1, 2 });
    try expectLookup(&.{ 1, 2, 3, 1, 2, 3, 1, 2 }, 2, 2, 8, &.{ 3, 1, 2, 3, 1, 2 }); // the oldest 1 2 reaches furthest
    // Two copies with equal continuations: the later one.
    try expectLookup(&.{ 1, 2, 7, 0, 1, 2, 8, 0, 3, 1, 2 }, 2, 2, 1, &.{8});
}

test "degenerate inputs give no draft" {
    try expectLookup(&.{}, 3, 1, 4, &.{});
    try expectLookup(&.{1}, 3, 1, 4, &.{});
    try expectLookup(&.{ 1, 1 }, 3, 1, 4, &.{1}); // the smallest repetition there is
    try expectLookup(&.{ 1, 2, 1, 2 }, 3, 2, 0, &.{}); // no room
    try expectLookup(&.{ 1, 2, 1, 2 }, 3, 0, 4, &.{}); // ngram_min 0 is not an n-gram
    try expectLookup(&.{ 1, 2, 1, 2 }, 1, 2, 4, &.{}); // ngram_max below ngram_min
}

test "the lookup agrees with a plain search on random tokens" {
    var prng = std.Random.DefaultPrng.init(3);
    const rng = prng.random();
    var out: [8]u32 = undefined;
    for (0..3000) |_| {
        var buf: [40]u32 = undefined;
        const len = rng.intRangeAtMost(usize, 0, buf.len);
        const alphabet = rng.intRangeAtMost(u32, 1, 4);
        for (buf[0..len]) |*t| t.* = rng.uintLessThan(u32, alphabet);
        const tokens = buf[0..len];
        const nmax = rng.intRangeAtMost(u32, 1, 4);
        const nmin = rng.intRangeAtMost(u32, 1, nmax);
        const room = rng.intRangeAtMost(usize, 1, out.len);
        const got = lookup(tokens, nmax, nmin, out[0..room]);
        // The plain version: every (n, start) in the order of the definition.
        var want: usize = 0;
        var want_from: usize = 0;
        var n: usize = nmax;
        while (n >= nmin and want == 0) : (n -= 1) {
            if (len < n + 1) continue;
            var start = len; // scan the occurrences from the latest
            while (start > n) {
                start -= 1; // `start` is where the continuation would begin: the occurrence is tokens[start - n .. start]
                if (!std.mem.eql(u32, tokens[start - n .. start], tokens[len - n ..])) continue;
                const avail = @min(len - start, room);
                if (avail > want) {
                    want = avail;
                    want_from = start;
                }
            }
        }
        try testing.expectEqual(want, got);
        if (got > 0) try testing.expectEqualSlices(u32, tokens[want_from..][0..got], out[0..got]);
    }
}

fn echo(_: ?*anyopaque, tokens: []const u32, out: []u32) usize {
    for (out, 0..) |*o, i| o.* = tokens[tokens.len - 1] + @as(u32, @intCast(i)) + 1;
    return out.len + 5; // more than it was given: the caller must cut it
}

test "a source replaces the lookup, and its answer is cut to the room" {
    const cfg: Config = .{ .max_draft = 4, .source = .{ .propose = echo } };
    var out: [3]u32 = undefined;
    try testing.expectEqual(@as(usize, 3), cfg.propose(&.{ 10, 20 }, &out));
    try testing.expectEqualSlices(u32, &.{ 21, 22, 23 }, &out);
    // Without a source the lookup answers.
    const plain = (Config{ .max_draft = 4 }).resolved(false);
    try testing.expectEqual(@as(usize, 2), plain.propose(&.{ 1, 2, 3, 1, 2 }, out[0..2]));
}

test "a configuration is checked only when drafting is on and the lookup is used" {
    try (Config{}).validate();
    try (Config{ .max_draft = 8 }).validate();
    try (Config{ .max_draft = 0, .ngram_max = 99, .ngram_min = 7 }).validate(); // off: nothing to check
    try (Config{ .max_draft = 4, .ngram_max = 99, .ngram_min = 7, .source = .{ .propose = echo } }).validate(); // a source has no n-grams
    try testing.expectError(error.InvalidArgument, (Config{ .max_draft = 65 }).validate());
    try testing.expectError(error.InvalidArgument, (Config{ .max_draft = 4, .ngram_max = 1, .ngram_min = 2 }).validate());
    try testing.expectError(error.InvalidArgument, (Config{ .max_draft = 4, .ngram_max = 33, .ngram_min = 1 }).validate());
}

test "n-gram lengths left at 0 depend on the model, and what was set is kept" {
    const dense = (Config{ .max_draft = 4 }).resolved(false);
    try testing.expectEqual(@as(u32, 2), dense.ngram_min);
    try testing.expectEqual(@as(u32, 3), dense.ngram_max);
    const moe = (Config{ .max_draft = 4 }).resolved(true);
    try testing.expectEqual(@as(u32, 4), moe.ngram_min);
    try testing.expectEqual(@as(u32, 6), moe.ngram_max);
    const set = (Config{ .max_draft = 4, .ngram_min = 1, .ngram_max = 2 }).resolved(true);
    try testing.expectEqual(@as(u32, 1), set.ngram_min);
    try testing.expectEqual(@as(u32, 2), set.ngram_max);
    // One of the two set: the other follows, never below it.
    const min_only = (Config{ .max_draft = 4, .ngram_min = 5 }).resolved(false);
    try testing.expectEqual(@as(u32, 5), min_only.ngram_min);
    try testing.expectEqual(@as(u32, 5), min_only.ngram_max);
    const max_only = (Config{ .max_draft = 4, .ngram_max = 4 }).resolved(false);
    try testing.expectEqual(@as(u32, 2), max_only.ngram_min);
    try testing.expectEqual(@as(u32, 4), max_only.ngram_max);
    // A maximum below the minimum that the model's default gives: it passes as it is, and not once it is resolved.
    try (Config{ .max_draft = 4, .ngram_max = 1 }).validate();
    try testing.expectError(error.InvalidArgument, (Config{ .max_draft = 4, .ngram_max = 1 }).resolved(false).validate());
}

test "the controller: lengths follow what was accepted, failures back off and a success clears them" {
    var st: State = .{};
    try testing.expect(st.ready());
    st.record(8, 8, 8); // everything accepted: as long as allowed
    try testing.expectEqual(@as(u32, 8), st.cap);
    st.record(8, 3, 8); // three accepted: try four
    try testing.expectEqual(@as(u32, 4), st.cap);
    st.record(4, 4, 8); // all four: twice as many
    try testing.expectEqual(@as(u32, 8), st.cap);
    st.record(2, 2, 3); // and never more than the limit
    try testing.expectEqual(@as(u32, 3), st.cap);
    // Rejected in full: one token next time, after skipping 1, 3, 7, 15, 15 steps.
    const skips = [_]u32{ 1, 3, 7, 15, 15, 15 };
    for (skips) |want| {
        st.record(5, 0, 8);
        try testing.expectEqual(@as(u32, 1), st.cap);
        try testing.expectEqual(want, st.skip);
        for (0..want) |_| try testing.expect(!st.ready());
        try testing.expect(st.ready());
    }
    st.record(1, 1, 8); // the first success clears the failures
    try testing.expectEqual(@as(u32, 0), st.fails);
    try testing.expectEqual(@as(u32, 0), st.skip);
    st.record(5, 0, 8);
    try testing.expectEqual(@as(u32, 1), st.skip); // the count starts over
}
