//! A generation request as the engine tracks it, and the events it produces.
//!
//! A request is a list of tokens (the prompt, then everything generated) plus `n_computed`, how many of them have their
//! K and V in the cache. Prefill, decode and recompute after a preemption are all the same thing: the scheduler computes
//! the tokens in `n_computed .. tokens.len`, and a token is sampled when a step reaches the end of the list.
const std = @import("std");
const Allocator = std.mem.Allocator;
const sampler = @import("sampler.zig");
const kv_manager = @import("../kv/manager.zig");
const kv_cache = @import("../kv/cache.zig");
const kv_prefix = @import("../kv/prefix.zig");
const spec = @import("spec.zig");

pub const RequestId = u64;

/// Most alternatives a request can ask logprobs for (OpenAI's limit).
pub const max_top_logprobs = 20;

pub const FinishReason = enum {
    /// A stop token was sampled.
    stop,
    /// `max_tokens` tokens were generated.
    length,
    /// The sequence reached the engine's `max_model_len`.
    context,
};

pub const Params = struct {
    /// Tokens to generate at most (at least 1); a stop token counts.
    max_tokens: u32 = 128,
    sampling: sampler.Params = .{},
    /// Generation ends when one of these tokens is sampled (the model's end-of-generation ids). The stop token is
    /// still reported, with `finish = .stop`; the consumer decides whether to show it.
    stop_ids: []const u32 = &.{},
    /// Report log-probabilities: null for none, 0 for the sampled token's, n for that plus the n likeliest tokens.
    logprobs: ?u8 = null,
    /// Requests with different salts never share cached blocks (only matters when the engine has a prefix cache).
    cache_salt: []const u8 = "",
};

pub const Status = enum { waiting, running };

pub const Request = struct {
    gpa: Allocator,
    id: RequestId,
    /// `stop_ids` is the request's own copy; `cache_salt` is not kept (see `salt_hash`).
    params: Params,
    /// The prompt, then the generated tokens; capacity is reserved for the longest it can become.
    tokens: std.ArrayList(u32),
    n_prompt: u32,
    n_computed: u32 = 0,
    status: Status = .waiting,
    /// The cache sequence while running.
    seq: ?kv_manager.SeqId = null,
    sampler: sampler.Sampler,
    /// How many times the request was preempted and recomputed.
    n_preempted: u32 = 0,
    /// The prefix cache's hash seed of `params.cache_salt`, and how far the hashing of the tokens has got (set when the
    /// request is admitted).
    salt_hash: u64,
    chain: kv_cache.Chain,
    /// How drafting has gone for this request (speculative decoding).
    spec: spec.State = .{},

    pub fn create(gpa: Allocator, id: RequestId, prompt: []const u32, params: Params, max_model_len: u32) Allocator.Error!*Request {
        const r = try gpa.create(Request);
        errdefer gpa.destroy(r);
        const stop_ids = try gpa.dupe(u32, params.stop_ids);
        errdefer gpa.free(stop_ids);
        var tokens: std.ArrayList(u32) = .empty;
        errdefer tokens.deinit(gpa);
        const cap = @min(@as(u64, prompt.len) + params.max_tokens, @max(max_model_len, prompt.len));
        try tokens.ensureTotalCapacityPrecise(gpa, @intCast(cap));
        tokens.appendSliceAssumeCapacity(prompt);
        const salt_hash = kv_prefix.saltHash(params.cache_salt);
        r.* = .{
            .gpa = gpa,
            .id = id,
            .params = params,
            .tokens = tokens,
            .n_prompt = @intCast(prompt.len),
            .sampler = sampler.Sampler.init(params.sampling),
            .salt_hash = salt_hash,
            .chain = .{ .hash = salt_hash },
        };
        r.params.stop_ids = stop_ids;
        r.params.cache_salt = ""; // only its hash is kept: the caller's string need not outlive the call
        return r;
    }

    pub fn destroy(r: *Request) void {
        const gpa = r.gpa;
        gpa.free(r.params.stop_ids);
        r.tokens.deinit(gpa);
        gpa.destroy(r);
    }

    /// Tokens whose K and V are not in the cache yet.
    pub fn pending(r: *const Request) u32 {
        return @as(u32, @intCast(r.tokens.items.len)) - r.n_computed;
    }

    pub fn nOutput(r: *const Request) u32 {
        return @as(u32, @intCast(r.tokens.items.len)) - r.n_prompt;
    }

    pub fn history(r: *const Request) sampler.History {
        return .{ .prompt = r.tokens.items[0..r.n_prompt], .output = r.tokens.items[r.n_prompt..] };
    }

    pub fn isStop(r: *const Request, token: u32) bool {
        return std.mem.indexOfScalar(u32, r.params.stop_ids, token) != null;
    }
};

/// A token the engine sampled for a request.
pub const Event = struct {
    id: RequestId,
    token: u32,
    /// Log-probability of the token, when the request asked for logprobs.
    logprob: ?f32 = null,
    /// The `n_top` likeliest tokens, best first.
    n_top: u8 = 0,
    top: [max_top_logprobs]sampler.TokenLogprob = undefined,
    /// Set on the last event of a request, which the engine has already released.
    finish: ?FinishReason = null,
};

const testing = std.testing;

test "a request keeps its own copy of the prompt and the stop ids" {
    var prompt = [_]u32{ 5, 6, 7 };
    var stops = [_]u32{ 2, 3 };
    const r = try Request.create(testing.allocator, 9, &prompt, .{ .max_tokens = 4, .stop_ids = &stops }, 100);
    defer r.destroy();
    prompt[0] = 99;
    stops[0] = 99;
    try testing.expectEqualSlices(u32, &.{ 5, 6, 7 }, r.tokens.items);
    try testing.expect(r.isStop(2) and r.isStop(3) and !r.isStop(5));
    try testing.expectEqual(@as(u32, 3), r.pending());
    try testing.expectEqual(@as(u32, 0), r.nOutput());
    // Capacity for the prompt plus everything it may generate, so appending never allocates.
    try testing.expect(r.tokens.capacity >= 7);
    r.tokens.appendAssumeCapacity(1);
    r.n_computed = 3;
    try testing.expectEqual(@as(u32, 1), r.pending());
    try testing.expectEqual(@as(u32, 1), r.nOutput());
    try testing.expectEqualSlices(u32, &.{ 5, 6, 7 }, r.history().prompt);
    try testing.expectEqualSlices(u32, &.{1}, r.history().output);
}

test "capacity is capped by the model length" {
    const r = try Request.create(testing.allocator, 1, &.{ 1, 2, 3 }, .{ .max_tokens = 1000 }, 10);
    defer r.destroy();
    try testing.expect(r.tokens.capacity >= 10 and r.tokens.capacity < 1000);
}
