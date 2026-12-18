//! The scheduler: which requests compute how many tokens in the next step (vLLM v1's design). Every step has a budget
//! of `max_num_batched_tokens`. Running requests come first, in admission order, each with its pending tokens (one for
//! a request that is decoding, a chunk of the prompt for one that is still prefilling); then waiting requests are
//! admitted first come first served while budget, sequence slots and blocks last, the last one truncated by the budget
//! (chunked prefill). There are no separate prefill and decode phases.
//!
//! What the budget has left after that goes to drafts (speculative decoding, `spec.zig`): a request that reaches the end
//! of its tokens in this step may carry guessed tokens, which the engine verifies. A draft takes only budget and blocks
//! that nobody else needs: it never preempts, and it is shorter, or none, when the cache is short of blocks.
//!
//! When the cache runs out of blocks the youngest running request is preempted: its blocks are released, it goes back
//! to the head of the waiting queue, and it will recompute its tokens (prompt and output so far) when it is admitted
//! again. The oldest running request can always preempt all the others, and a pool holds at least one full-length
//! sequence, so some request always finishes.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Manager = @import("../kv/manager.zig").Manager;
const PrefixCache = @import("../kv/cache.zig").PrefixCache;
const Chain = @import("../kv/cache.zig").Chain;
const request = @import("request.zig");
const spec = @import("spec.zig");

const Request = request.Request;

pub const Config = struct {
    max_num_seqs: u32,
    max_num_batched_tokens: u32,
    /// Longest sequence; a draft never goes past the room a request has left before it.
    max_model_len: u32 = std.math.maxInt(u32),
    spec: spec.Config = .{},
};

/// What one request computes in a step: its tokens `n_computed .. n_computed + n_new`, and then its `draft`, which is
/// guessed (it lives in the scheduler until the next `schedule`).
pub const Entry = struct {
    req: *Request,
    n_new: u32,
    draft: []const u32 = &.{},
};

pub const Stats = struct {
    steps: u64 = 0,
    /// Tokens computed, recomputation after preemptions included.
    tokens: u64 = 0,
    preemptions: u64 = 0,
    /// Most tokens in one step, and most requests running at once.
    peak_tokens: u32 = 0,
    peak_running: u32 = 0,
    /// The prefix cache, per admission: admissions that looked for a cached prefix, those that found one, and the
    /// tokens they had (preempted requests count all their tokens) and the tokens found.
    prefix_lookups: u64 = 0,
    prefix_hits: u64 = 0,
    prefix_tokens: u64 = 0,
    prefix_hit_tokens: u64 = 0,
    /// Speculative decoding: steps of a request that carried a draft, the tokens drafted, and those the model agreed with.
    draft_steps: u64 = 0,
    draft_tokens: u64 = 0,
    draft_accepted: u64 = 0,
};

pub const Scheduler = struct {
    gpa: Allocator,
    cfg: Config,
    mgr: *Manager,
    /// Set when the engine has a prefix cache: admission starts a request after the cached part of its tokens.
    cache: ?*PrefixCache = null,
    waiting: std.Deque(*Request),
    /// In admission order; the last one is the preemption victim.
    running: std.ArrayList(*Request),
    entries: std.ArrayList(Entry),
    /// `max_draft` tokens for every entry: where the drafts of a step live.
    draft_buf: []u32,
    stats: Stats = .{},

    pub fn init(gpa: Allocator, mgr: *Manager, cfg: Config) Allocator.Error!Scheduler {
        var waiting = try std.Deque(*Request).initCapacity(gpa, 16);
        errdefer waiting.deinit(gpa);
        var running = try std.ArrayList(*Request).initCapacity(gpa, cfg.max_num_seqs);
        errdefer running.deinit(gpa);
        const draft_buf = try gpa.alloc(u32, @as(usize, cfg.max_num_seqs) * cfg.spec.max_draft);
        errdefer gpa.free(draft_buf);
        const entries = try std.ArrayList(Entry).initCapacity(gpa, cfg.max_num_seqs);
        return .{ .gpa = gpa, .cfg = cfg, .mgr = mgr, .waiting = waiting, .running = running, .entries = entries, .draft_buf = draft_buf };
    }

    /// Releases the queues, not the requests in them (the caller owns those; see `drain`).
    pub fn deinit(s: *Scheduler) void {
        s.waiting.deinit(s.gpa);
        s.running.deinit(s.gpa);
        s.entries.deinit(s.gpa);
        s.gpa.free(s.draft_buf);
        s.* = undefined;
    }

    pub fn hasWork(s: *const Scheduler) bool {
        return s.waiting.len > 0 or s.running.items.len > 0;
    }

    pub fn nWaiting(s: *const Scheduler) usize {
        return s.waiting.len;
    }

    /// Queue a request behind the others.
    pub fn add(s: *Scheduler, req: *Request) Allocator.Error!void {
        try s.waiting.pushBack(s.gpa, req);
    }

    /// Decide the next step. The entries (valid until the next call) are in running order, then newly admitted
    /// requests; blocks for their tokens are already reserved. `error.NoProgress` means that work exists but nothing
    /// fits: the cache is too small for the request at the head, which the engine's planning rules out.
    pub fn schedule(s: *Scheduler) (Allocator.Error || error{NoProgress})![]const Entry {
        s.entries.clearRetainingCapacity();
        var budget = s.cfg.max_num_batched_tokens;
        var preempted = false;

        var i: usize = 0;
        while (i < s.running.items.len and budget > 0) {
            const req = s.running.items[i];
            const seq = req.seq.?;
            const n_new = @min(req.pending(), budget);
            while (true) {
                s.mgr.trim(seq, req.n_computed);
                if (s.mgr.canGrow(seq, req.n_computed + n_new)) break;
                const victim = s.running.items[s.running.items.len - 1];
                try s.preempt(victim);
                preempted = true;
                if (victim == req) break;
            }
            if (req.status != .running) break; // it was the youngest: nothing behind it is left
            s.mgr.grow(seq, req.n_computed + n_new) catch unreachable;
            s.entries.appendAssumeCapacity(.{ .req = req, .n_new = n_new });
            budget -= n_new;
            i += 1;
        }

        // A step that had to preempt does not admit anyone: the blocks it freed are for the requests that are running.
        while (!preempted and budget > 0 and s.running.items.len < s.cfg.max_num_seqs) {
            const req = s.waiting.front() orelse break;
            const seq = s.mgr.open() orelse break;
            // The cached start of the tokens (if the engine has a prefix cache) is not computed again.
            const chain: Chain = if (s.cache) |c| c.attach(seq, req.tokens.items, req.salt_hash) else .{ .hash = req.salt_hash };
            const cached = chain.blocks * s.mgr.cfgs[0].block_size;
            const n_new = @min(req.pending() - cached, budget);
            if (!s.mgr.canGrow(seq, cached + n_new)) {
                s.mgr.close(seq);
                break; // first come, first served: the head blocks the queue
            }
            s.mgr.grow(seq, cached + n_new) catch unreachable;
            _ = s.waiting.popFront();
            req.seq = seq;
            req.status = .running;
            req.n_computed = cached;
            req.chain = chain;
            if (s.cache != null) {
                s.stats.prefix_lookups += 1;
                s.stats.prefix_hits += @intFromBool(cached > 0);
                s.stats.prefix_tokens += req.tokens.items.len;
                s.stats.prefix_hit_tokens += cached;
            }
            s.running.appendAssumeCapacity(req);
            s.entries.appendAssumeCapacity(.{ .req = req, .n_new = n_new });
            budget -= n_new;
        }

        if (s.entries.items.len == 0) {
            if (s.hasWork()) return error.NoProgress;
            return s.entries.items;
        }
        if (s.cfg.spec.max_draft > 0 and budget > 0) budget = s.addDrafts(budget);
        var total: u32 = 0;
        for (s.entries.items) |e| total += e.n_new + @as(u32, @intCast(e.draft.len));
        s.stats.steps += 1;
        s.stats.tokens += total;
        s.stats.peak_tokens = @max(s.stats.peak_tokens, total);
        s.stats.peak_running = @max(s.stats.peak_running, @as(u32, @intCast(s.running.items.len)));
        return s.entries.items;
    }

    /// Give drafts to the entries that will sample, out of the `budget_in` tokens that the real work left; returns what is
    /// left of the budget. The request must reach the end of its tokens in this step, have room for more than one more
    /// token before `max_tokens` and the model length, and not be backing off. (Any sampler will do: the engine samples
    /// every token itself, from its own row and with its own random stream, so a draft changes nothing but how many steps
    /// it takes.)
    fn addDrafts(s: *Scheduler, budget_in: u32) u32 {
        const cfg = s.cfg.spec;
        var budget = budget_in;
        for (s.entries.items, 0..) |*en, i| {
            if (budget == 0) break;
            const req = en.req;
            if (req.n_computed + en.n_new != req.tokens.items.len) continue;
            const room = @min(req.params.max_tokens -| req.nOutput(), s.cfg.max_model_len -| @as(u32, @intCast(req.tokens.items.len)));
            if (room <= 1 or !req.spec.ready()) continue;
            const want = @min(@min(cfg.max_draft, req.spec.cap), @min(budget, room - 1));
            const out = s.draft_buf[i * cfg.max_draft ..][0..want];
            var k: u32 = @intCast(cfg.propose(req.tokens.items, out));
            // Blocks for the draft positions, if there are free ones: a draft is never worth another request's blocks.
            const seq = req.seq.?;
            while (k > 0 and !s.mgr.canGrow(seq, req.n_computed + en.n_new + k)) k -= 1;
            if (k == 0) continue;
            s.mgr.grow(seq, req.n_computed + en.n_new + k) catch unreachable;
            en.draft = out[0..k];
            budget -= k;
        }
        return budget;
    }

    /// The youngest running request gives up its blocks and returns to the head of the waiting queue.
    fn preempt(s: *Scheduler, victim: *Request) Allocator.Error!void {
        std.debug.assert(s.running.items[s.running.items.len - 1] == victim);
        try s.waiting.pushFront(s.gpa, victim); // may allocate: nothing has changed yet if it fails
        _ = s.running.pop();
        s.mgr.close(victim.seq.?);
        victim.seq = null;
        victim.n_computed = 0;
        victim.status = .waiting;
        victim.n_preempted += 1;
        s.stats.preemptions += 1;
    }

    /// The step ran: `n` more of the request's tokens are in the cache now (what it computed, and the drafted tokens that
    /// were confirmed), and the blocks they filled become findable by other requests. The request's `tokens` must
    /// already hold them all.
    pub fn advanceBy(s: *Scheduler, req: *Request, n: u32) void {
        req.n_computed += n;
        if (s.cache) |c| c.register(req.seq.?, req.tokens.items, req.n_computed, &req.chain);
    }

    /// `advanceBy` for every entry of a step whose entries carried no drafts.
    pub fn advance(s: *Scheduler, entries: []const Entry) void {
        for (entries) |e| {
            std.debug.assert(e.draft.len == 0);
            s.advanceBy(e.req, e.n_new);
        }
    }

    /// What the step found out about the draft of `req`: the model agreed with `accepted` of its `drafted` tokens.
    pub fn settleDraft(s: *Scheduler, req: *Request, drafted: u32, accepted: u32) void {
        s.stats.draft_steps += 1;
        s.stats.draft_tokens += drafted;
        s.stats.draft_accepted += accepted;
        req.spec.record(drafted, accepted, s.cfg.spec.max_draft);
    }

    /// A running request is done: release its blocks and take it off the queue (the caller destroys it).
    pub fn finish(s: *Scheduler, req: *Request) void {
        const at = std.mem.indexOfScalar(*Request, s.running.items, req).?;
        _ = s.running.orderedRemove(at);
        s.mgr.close(req.seq.?);
        req.seq = null;
    }

    /// Remove a request wherever it is; returns it for the caller to destroy, or null if there is no such request.
    pub fn abort(s: *Scheduler, id: request.RequestId) Allocator.Error!?*Request {
        for (s.running.items) |req| {
            if (req.id == id) {
                s.finish(req);
                return req;
            }
        }
        var found: ?*Request = null;
        var i: usize = 0;
        const n = s.waiting.len;
        while (i < n) : (i += 1) { // rotate the queue once, dropping the match
            const req = s.waiting.popFront().?;
            if (req.id == id and found == null) {
                found = req;
            } else {
                try s.waiting.pushBack(s.gpa, req);
            }
        }
        return found;
    }
};

const testing = std.testing;
const GroupConfig = @import("../kv/manager.zig").GroupConfig;

/// A scheduler over a small cache and requests whose tokens are all 0 (there is no model).
const Rig = struct {
    mgr: *Manager,
    cache: ?*PrefixCache = null,
    sched: Scheduler,
    reqs: std.ArrayList(*Request) = .empty,
    max_model_len: u32 = 64,
    next_id: u64 = 1,

    fn init(cfgs: []const GroupConfig, max_seqs: u32, budget: u32) !Rig {
        return initWith(cfgs, max_seqs, budget, .{});
    }

    /// With speculative decoding configured: the lookup finds the zeros of the fake model in every prompt.
    fn initWith(cfgs: []const GroupConfig, max_seqs: u32, budget: u32, sc: spec.Config) !Rig {
        const mgr = try testing.allocator.create(Manager);
        errdefer testing.allocator.destroy(mgr);
        mgr.* = try Manager.init(testing.allocator, cfgs, max_seqs);
        errdefer mgr.deinit();
        return .{ .mgr = mgr, .sched = try Scheduler.init(testing.allocator, mgr, .{
            .max_num_seqs = max_seqs,
            .max_num_batched_tokens = budget,
            .max_model_len = 64,
            .spec = sc,
        }) };
    }

    fn deinit(r: *Rig) void {
        if (r.cache) |c| c.destroy();
        for (r.reqs.items) |q| q.destroy();
        r.reqs.deinit(testing.allocator);
        r.sched.deinit();
        r.mgr.deinit();
        testing.allocator.destroy(r.mgr);
    }

    fn submit(r: *Rig, n_prompt: u32, max_tokens: u32) !*Request {
        return r.submitWith(n_prompt, .{ .max_tokens = max_tokens });
    }

    fn submitWith(r: *Rig, n_prompt: u32, params: request.Params) !*Request {
        const prompt = try testing.allocator.alloc(u32, n_prompt);
        defer testing.allocator.free(prompt);
        @memset(prompt, 0);
        const q = try Request.create(testing.allocator, r.next_id, prompt, params, r.max_model_len);
        r.next_id += 1;
        try r.reqs.append(testing.allocator, q);
        try r.sched.add(q);
        return q;
    }

    /// One step of the fake model: schedule, compute, "sample" a token for every request that reached the end of its
    /// tokens, finish the ones that hit their limit. Returns the entries of the step (valid until the next call).
    fn step(r: *Rig) ![]const Entry {
        const entries = try r.sched.schedule();
        r.sched.advance(entries);
        for (entries) |e| {
            const q = e.req;
            if (q.n_computed != q.tokens.items.len) continue;
            q.tokens.appendAssumeCapacity(0);
            if (q.nOutput() >= q.params.max_tokens) r.sched.finish(q);
        }
        return entries;
    }
};

fn pool(n_blocks: u32, window: u32) GroupConfig {
    return .{ .block_size = 4, .n_blocks = n_blocks, .window = window, .table_len = 16 };
}

test "a long prompt is chunked by the budget, then decodes one token per step" {
    var r = try Rig.init(&.{pool(16, 0)}, 2, 4);
    defer r.deinit();
    const q = try r.submit(10, 3);
    const expect = [_]u32{ 4, 4, 2, 1, 1 }; // prefill 4 + 4 + 2 (samples the first token), then two decode steps
    for (expect) |n| {
        const entries = try r.step();
        try testing.expectEqual(@as(usize, 1), entries.len);
        try testing.expectEqual(n, entries[0].n_new);
    }
    try testing.expect(!r.sched.hasWork()); // the third token finished it
    try testing.expectEqual(@as(u32, 3), q.nOutput());
    try testing.expectEqual(@as(u32, 16), r.mgr.freeBlocks(0));
    try r.mgr.verify();
}

test "running requests come first and waiting ones fill the rest of the budget" {
    var r = try Rig.init(&.{pool(32, 0)}, 4, 8);
    defer r.deinit();
    const a = try r.submit(3, 20);
    _ = try r.step(); // a prefills and samples
    const b = try r.submit(20, 2);
    const c = try r.submit(2, 2);
    const entries = try r.step();
    // a decodes one token, b takes the other seven of the budget; c has to wait (first come, first served)
    try testing.expectEqual(@as(usize, 2), entries.len);
    try testing.expect(entries[0].req == a and entries[0].n_new == 1);
    try testing.expect(entries[1].req == b and entries[1].n_new == 7);
    try testing.expect(c.status == .waiting);
    const next = try r.step();
    try testing.expectEqual(@as(usize, 2), next.len); // a (1) and b (7 of its remaining 13)
    try testing.expectEqual(@as(u32, 7), next[1].n_new);
}

test "requests are admitted in order and limited by the number of sequences" {
    var r = try Rig.init(&.{pool(32, 0)}, 1, 16);
    defer r.deinit();
    const a = try r.submit(2, 2);
    const b = try r.submit(2, 2);
    var entries = try r.step();
    try testing.expect(entries.len == 1 and entries[0].req == a);
    try testing.expect(b.status == .waiting);
    entries = try r.step(); // a's second token finishes it
    try testing.expect(entries[0].req == a);
    entries = try r.step();
    try testing.expect(entries.len == 1 and entries[0].req == b);
}

test "the youngest running request is preempted when the cache is full, and recomputes later" {
    // 6 blocks of 4 slots. Two requests of 6 prompt tokens and 8 output tokens each take 2 blocks, grow to 3 at the same
    // time (the pool is full), and when the first one needs a 4th block the second one has to give its blocks back.
    var r = try Rig.init(&.{pool(6, 0)}, 2, 16);
    defer r.deinit();
    const a = try r.submit(6, 8);
    const b = try r.submit(6, 8);
    for (0..7) |_| {
        const entries = try r.step();
        try testing.expectEqual(@as(usize, 2), entries.len);
        try r.mgr.verify();
    }
    try testing.expectEqual(@as(u32, 0), r.mgr.freeBlocks(0));
    try testing.expectEqual(@as(u64, 0), r.sched.stats.preemptions);
    // Step 8: a computes position 12 and needs a 4th block; b is preempted and does not run. a also finishes here.
    const entries = try r.step();
    try testing.expectEqual(@as(usize, 1), entries.len);
    try testing.expect(entries[0].req == a);
    try testing.expectEqual(@as(u64, 1), r.sched.stats.preemptions);
    try testing.expect(b.status == .waiting and b.n_computed == 0 and b.seq == null and b.n_preempted == 1);
    try testing.expect(r.sched.waiting.front().? == b);
    try testing.expectEqual(@as(u32, 8), a.nOutput());
    try testing.expectEqual(@as(u32, 6), r.mgr.freeBlocks(0)); // a finished, b was preempted: all free
    try r.mgr.verify();
    // Step 9: b is admitted again and recomputes everything it had: the prompt and its seven output tokens.
    const again = try r.step();
    try testing.expectEqual(@as(usize, 1), again.len);
    try testing.expect(again[0].req == b);
    try testing.expectEqual(@as(u32, 13), again[0].n_new);
    try testing.expect(!r.sched.hasWork());
    try testing.expectEqual(@as(u32, 8), b.nOutput());
    try testing.expectEqual(@as(u32, 6), r.mgr.freeBlocks(0));
}

test "a request admitted behind a cached prefix starts after it, with the hash chain of that prefix" {
    var r = try Rig.init(&.{pool(16, 0)}, 1, 64);
    defer r.deinit();
    r.cache = try PrefixCache.create(testing.allocator, r.mgr, null);
    r.sched.cache = r.cache;
    // Ten tokens make two full blocks of 4; once the first request has run, both are cached.
    const first = try r.submit(10, 1);
    while (r.sched.hasWork()) _ = try r.step();
    try testing.expectEqual(@as(u32, 1), first.nOutput());
    try testing.expectEqual(@as(u64, 0), r.sched.stats.prefix_hit_tokens);
    try r.cache.?.verify();
    // The second asks for the same ten tokens: 8 of them are found, and only the last 2 are computed.
    const second = try r.submit(10, 1);
    const entries = try r.sched.schedule();
    try testing.expectEqual(@as(usize, 1), entries.len);
    try testing.expectEqual(@as(u32, 8), second.n_computed);
    try testing.expectEqual(@as(u32, 2), entries[0].n_new);
    try testing.expectEqual(@as(u32, 2), second.chain.blocks);
    try testing.expectEqual(@as(u64, 8), r.sched.stats.prefix_hit_tokens);
    try testing.expectEqual(@as(u64, 2), r.sched.stats.prefix_lookups);
    try testing.expectEqual(@as(u64, 1), r.sched.stats.prefix_hits);
    try r.mgr.verify();
    // The step ran: the two tokens it computed do not fill a block, so the chain has not moved.
    r.sched.advance(entries);
    try testing.expectEqual(@as(u32, 2), second.chain.blocks);
    try r.cache.?.verify();
}

test "the head of the queue blocks the ones behind it" {
    var r = try Rig.init(&.{pool(5, 0)}, 3, 64);
    defer r.deinit();
    _ = try r.submit(10, 1); // 3 blocks, running
    const big = try r.submit(12, 1); // needs 3 blocks, only 2 are free
    const small = try r.submit(2, 1); // would fit, but must not jump ahead of `big`
    const entries = try r.step();
    try testing.expectEqual(@as(usize, 1), entries.len);
    try testing.expect(big.status == .waiting and small.status == .waiting);
    try testing.expect(r.sched.waiting.front().? == big);
}

test "abort removes a request wherever it is and releases its blocks" {
    var r = try Rig.init(&.{pool(8, 0)}, 2, 16);
    defer r.deinit();
    const a = try r.submit(6, 50);
    const b = try r.submit(6, 50);
    const c = try r.submit(2, 50);
    _ = try r.step();
    _ = try r.step();
    try testing.expect(a.status == .running and b.status == .running and c.status == .waiting);
    // A waiting request is just unqueued.
    try testing.expect((try r.sched.abort(c.id)).? == c);
    try testing.expectEqual(@as(usize, 0), r.sched.nWaiting());
    // A running one gives its blocks back and its slot.
    const before = r.mgr.freeBlocks(0);
    try testing.expect((try r.sched.abort(b.id)).? == b);
    try testing.expect(b.seq == null);
    try testing.expect(r.mgr.freeBlocks(0) > before);
    try testing.expect((try r.sched.abort(9999)) == null);
    try r.mgr.verify();
    for (0..3) |_| {
        const entries = try r.step();
        try testing.expect(entries.len == 1 and entries[0].req == a);
    }
}

test "work that can never fit is reported, not spun on" {
    var r = try Rig.init(&.{pool(2, 0)}, 1, 16); // 8 slots
    defer r.deinit();
    _ = try r.submit(12, 1); // needs 3 blocks
    try testing.expectError(error.NoProgress, r.sched.schedule());
}

test "a sliding window group frees blocks as the window moves, so a long sequence fits a small pool" {
    // Window 6 over blocks of 4: a sequence holds at most 3 blocks (chunk of 4 plus the window), the pool has 4.
    var r = try Rig.init(&.{pool(4, 6)}, 1, 4);
    defer r.deinit();
    r.max_model_len = 64;
    const q = try r.submit(5, 50);
    for (0..80) |_| {
        _ = try r.step();
        try testing.expect(r.mgr.liveBlocks(q.seq orelse break, 0) <= 3);
        if (!r.sched.hasWork()) break;
    }
    try testing.expectEqual(@as(u32, 50), q.nOutput());
    try testing.expectEqual(@as(u64, 0), r.sched.stats.preemptions);
}

test "random workloads on a tight cache always finish, within the budget, without leaking blocks" {
    var prng = std.Random.DefaultPrng.init(31337);
    const rng = prng.random();
    var total_preemptions: u64 = 0;
    for (0..40) |round| {
        const budget = 1 + rng.uintLessThan(u32, 12);
        const max_seqs = 1 + rng.uintLessThan(u32, 5);
        // Enough for one sequence of the longest length (3 + 16 + 12 -> 8 blocks), little more.
        const n_blocks = 8 + rng.uintLessThan(u32, 6);
        const window: u32 = if (round % 3 == 0) 7 else 0;
        const cfg: GroupConfig = .{ .block_size = 4, .n_blocks = n_blocks, .window = window, .table_len = 16 };
        var r = try Rig.init(&.{cfg}, max_seqs, budget);
        defer r.deinit();
        r.max_model_len = 64;
        const n_req = 1 + rng.uintLessThan(usize, 8);
        var work: u64 = 0;
        for (0..n_req) |_| {
            const n_prompt = 1 + rng.uintLessThan(u32, 16);
            const max_tokens = 1 + rng.uintLessThan(u32, 12);
            _ = try r.submit(n_prompt, max_tokens);
            work += n_prompt + max_tokens;
        }
        var steps: u64 = 0;
        while (r.sched.hasWork()) : (steps += 1) {
            // Every step is bounded by the budget and the sequence limit, never asks for more than a request has,
            // and the accounting stays consistent.
            const entries = try r.step();
            var total: u32 = 0;
            for (entries) |e| total += e.n_new;
            try testing.expect(total <= budget and entries.len <= max_seqs and total > 0);
            try r.mgr.verify();
            // Preemptions recompute, so allow a generous (but finite) multiple of the useful work.
            try testing.expect(steps < 40 * work);
        }
        for (r.reqs.items) |q| try testing.expectEqual(q.params.max_tokens, q.nOutput());
        try testing.expectEqual(n_blocks, r.mgr.freeBlocks(0));
        total_preemptions += r.sched.stats.preemptions;
    }
    try testing.expect(total_preemptions > 0); // the tight pools did force preemptions somewhere
}

const lookup_cfg = (spec.Config{ .max_draft = 4 }).resolved(false);

test "a request that reaches the end of its tokens carries a draft, out of the budget that the real work left" {
    var r = try Rig.initWith(&.{pool(32, 0)}, 2, 10, lookup_cfg);
    defer r.deinit();
    const q = try r.submit(6, 20);
    var entries = try r.sched.schedule();
    try testing.expectEqual(@as(usize, 1), entries.len);
    try testing.expectEqual(@as(u32, 6), entries[0].n_new);
    // The tail 0 0 0 occurred before, followed by up to three more zeros (the whole prompt is six): a draft of three.
    try testing.expectEqual(@as(usize, 3), entries[0].draft.len);
    try testing.expectEqual(@as(u64, 9), r.sched.stats.tokens); // the real tokens and the draft
    try testing.expectEqual(@as(u32, 3), r.mgr.tableLen(q.seq.?, 0)); // blocks for the 9 positions
    try r.mgr.verify();
    // The budget bounds the draft: room for one more token only.
    var tight = try Rig.initWith(&.{pool(32, 0)}, 2, 7, lookup_cfg);
    defer tight.deinit();
    _ = try tight.submit(6, 20);
    entries = try tight.sched.schedule();
    try testing.expectEqual(@as(usize, 1), entries[0].draft.len);
    // And a step that the real work fills has none.
    var full = try Rig.initWith(&.{pool(32, 0)}, 2, 6, lookup_cfg);
    defer full.deinit();
    _ = try full.submit(6, 20);
    entries = try full.sched.schedule();
    try testing.expectEqual(@as(usize, 0), entries[0].draft.len);
}

test "a request is drafted for if it can emit another token after the next, whatever its sampler" {
    var r = try Rig.initWith(&.{pool(64, 0)}, 8, 64, lookup_cfg);
    defer r.deinit();
    const sampled = try r.submitWith(6, .{ .max_tokens = 20, .sampling = .{ .temp = 0.8, .seed = 1 } });
    const one = try r.submit(6, 1); // max_tokens 1: the token that the step samples is the last
    const two = try r.submit(6, 2); // room for one drafted token
    const long = try r.submit(6, 20);
    const entries = try r.sched.schedule();
    try testing.expectEqual(@as(usize, 4), entries.len);
    for (entries) |e| {
        if (e.req == one) try testing.expectEqual(@as(usize, 0), e.draft.len);
        if (e.req == two) try testing.expectEqual(@as(usize, 1), e.draft.len);
        if (e.req == long or e.req == sampled) try testing.expectEqual(@as(usize, 3), e.draft.len);
    }
    // The model length bounds it too: a prompt of 62 tokens leaves room for two, so for one drafted token.
    var edge = try Rig.initWith(&.{pool(64, 0)}, 2, 80, lookup_cfg);
    defer edge.deinit();
    _ = try edge.submit(62, 20);
    try testing.expectEqual(@as(usize, 1), (try edge.sched.schedule())[0].draft.len);
}

test "a draft takes only blocks that are free: a shorter one, or none, and never a preemption" {
    // 3 blocks of 4: a prompt of 10 uses all three, and the draft gets the two slots that are left.
    var r = try Rig.initWith(&.{pool(3, 0)}, 2, 32, lookup_cfg);
    defer r.deinit();
    _ = try r.submit(10, 20);
    var entries = try r.sched.schedule();
    try testing.expectEqual(@as(usize, 2), entries[0].draft.len);
    try r.mgr.verify();
    // 2 blocks: a prompt of 8 fills them, so no block is free for the draft.
    var full = try Rig.initWith(&.{pool(2, 0)}, 2, 32, lookup_cfg);
    defer full.deinit();
    _ = try full.submit(8, 20);
    entries = try full.sched.schedule();
    try testing.expectEqual(@as(usize, 0), entries[0].draft.len);
    // Two requests in a pool with one block to spare: nothing is preempted for a draft.
    var two = try Rig.initWith(&.{pool(5, 0)}, 2, 32, lookup_cfg);
    defer two.deinit();
    const a = try two.submit(8, 20);
    const b = try two.submit(8, 20);
    entries = try two.sched.schedule();
    // Both are admitted (two blocks each), and the one free block goes to the first draft: the second request has none.
    try testing.expect(a.status == .running and b.status == .running);
    try testing.expectEqual(@as(usize, 4), entries[0].draft.len); // the whole 8 + 4 positions fit in 3 blocks
    try testing.expectEqual(@as(usize, 0), entries[1].draft.len);
    try testing.expectEqual(@as(u64, 0), two.sched.stats.preemptions);
    try two.mgr.verify();
}

test "a draft that was rejected in full makes the request skip a step, and the next one is one token long" {
    var r = try Rig.initWith(&.{pool(32, 0)}, 2, 32, lookup_cfg);
    defer r.deinit();
    const q = try r.submit(6, 40);
    var entries = try r.sched.schedule();
    try testing.expectEqual(@as(usize, 3), entries[0].draft.len);
    // The fake model "rejects" it: the draft is dropped, one token is sampled, only the real tokens were computed.
    r.sched.advanceBy(q, entries[0].n_new);
    r.sched.settleDraft(q, 3, 0);
    q.tokens.appendAssumeCapacity(0);
    try testing.expectEqual(@as(u64, 1), r.sched.stats.draft_steps);
    try testing.expectEqual(@as(u64, 3), r.sched.stats.draft_tokens);
    try testing.expectEqual(@as(u64, 0), r.sched.stats.draft_accepted);
    // Skipped: one step with no draft.
    entries = try r.sched.schedule();
    try testing.expectEqual(@as(u32, 1), entries[0].n_new);
    try testing.expectEqual(@as(usize, 0), entries[0].draft.len);
    r.sched.advanceBy(q, 1);
    q.tokens.appendAssumeCapacity(0);
    // Then a draft of one token; confirmed in full, the following one is twice as long.
    entries = try r.sched.schedule();
    try testing.expectEqual(@as(usize, 1), entries[0].draft.len);
    r.sched.advanceBy(q, 1 + 1);
    r.sched.settleDraft(q, 1, 1);
    q.tokens.appendSliceAssumeCapacity(&.{ 0, 0 });
    entries = try r.sched.schedule();
    try testing.expectEqual(@as(usize, 2), entries[0].draft.len);
    try r.mgr.verify();
}

test "the blocks of a rejected draft stay with the request and are reused, so the pool never runs short for them" {
    var r = try Rig.initWith(&.{pool(8, 0)}, 1, 32, lookup_cfg);
    defer r.deinit();
    const q = try r.submit(6, 40);
    var entries = try r.sched.schedule();
    try testing.expectEqual(@as(u32, 3), r.mgr.tableLen(q.seq.?, 0)); // 9 positions
    r.sched.advanceBy(q, entries[0].n_new);
    r.sched.settleDraft(q, 3, 0);
    q.tokens.appendAssumeCapacity(0);
    // The next step needs position 6 only: the table already covers it, nothing new is taken.
    const free_before = r.mgr.freeBlocks(0);
    entries = try r.sched.schedule();
    try testing.expectEqual(free_before, r.mgr.freeBlocks(0));
    try r.mgr.verify();
}
