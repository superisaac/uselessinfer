//! The OpenAI-compatible wire format: the requests of `/v1/chat/completions` and `/v1/completions` turned into what the
//! engine needs, and the JSON of the answers (whole, and as the chunks of a stream). Nothing here touches the engine or
//! the network. Fields the engine has no use for are ignored (the clients send plenty), a field it cannot honor is an error.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const lib_chat = @import("../tokenizer/chat.zig");
const sampler = @import("../engine/sampler.zig");
const request = @import("../engine/request.zig");
const utf8 = @import("../tokenizer/utf8.zig");

pub const Endpoint = enum { completions, chat };

/// Why a request was refused, in the terms of OpenAI's error object.
pub const ApiError = struct {
    status: std.http.Status = .bad_request,
    kind: []const u8 = "invalid_request_error",
    message: []const u8 = "",
    param: ?[]const u8 = null,
    code: ?[]const u8 = null,
};

pub const max_stops = 4;

/// A parsed request. Strings and slices live in the arena it was parsed with.
pub const Request = struct {
    endpoint: Endpoint,
    model: ?[]const u8 = null,
    stream: bool = false,
    include_usage: bool = false,
    /// Completions: repeat the prompt in front of the text.
    echo: bool = false,
    /// Completions: a text, or token ids.
    prompt_text: ?[]const u8 = null,
    prompt_ids: ?[]const u32 = null,
    /// Chat.
    messages: []const lib_chat.Message = &.{},
    /// Null: as many as fit.
    max_tokens: ?u32 = null,
    sampling: sampler.Params = .{ .temp = 1 },
    /// Whether the seed was given; a request without one gets a random seed from the server.
    has_seed: bool = false,
    stops: []const []const u8 = &.{},
    /// Null: no logprobs; else the number of alternatives per token.
    logprobs: ?u8 = null,
    cache_salt: []const u8 = "",
};

const Value = std.json.Value;

fn bad(err: *ApiError, param: ?[]const u8, comptime fmt: []const u8, args: anytype, buf: []u8) error{BadRequest} {
    err.* = .{ .message = std.fmt.bufPrint(buf, fmt, args) catch "bad request", .param = param };
    return error.BadRequest;
}

/// A field that is present and not null.
fn get(o: std.json.ObjectMap, name: []const u8) ?Value {
    const v = o.get(name) orelse return null;
    return if (v == .null) null else v;
}

const Parser = struct {
    arena: Allocator,
    err: *ApiError,
    buf: *[256]u8,

    fn fail(p: Parser, param: []const u8, comptime fmt: []const u8, args: anytype) error{BadRequest} {
        return bad(p.err, param, fmt, args, p.buf);
    }

    fn string(p: Parser, v: Value, name: []const u8) error{BadRequest}![]const u8 {
        return switch (v) {
            .string => |s| s,
            else => p.fail(name, "'{s}' must be a string", .{name}),
        };
    }

    fn float(p: Parser, v: Value, name: []const u8) error{BadRequest}!f32 {
        const x: f64 = switch (v) {
            .integer => |i| @floatFromInt(i),
            .float => |f| f,
            .number_string => |s| std.fmt.parseFloat(f64, s) catch return p.fail(name, "'{s}' must be a number", .{name}),
            else => return p.fail(name, "'{s}' must be a number", .{name}),
        };
        if (!std.math.isFinite(x)) return p.fail(name, "'{s}' must be a finite number", .{name});
        return @floatCast(x);
    }

    fn int(p: Parser, v: Value, name: []const u8) error{BadRequest}!i64 {
        switch (v) {
            .integer => |i| return i,
            .float => |f| if (f == @floor(f) and @abs(f) < 1e15) return @intFromFloat(f),
            else => {},
        }
        return p.fail(name, "'{s}' must be an integer", .{name});
    }

    fn boolean(p: Parser, v: Value, name: []const u8) error{BadRequest}!bool {
        return switch (v) {
            .bool => |b| b,
            else => p.fail(name, "'{s}' must be true or false", .{name}),
        };
    }

    /// An integer in `lo ..= hi`.
    fn ranged(p: Parser, v: Value, name: []const u8, lo: i64, hi: i64) error{BadRequest}!u32 {
        const i = try p.int(v, name);
        if (i < lo or i > hi) return p.fail(name, "'{s}' must be between {d} and {d}", .{ name, lo, hi });
        return @intCast(i);
    }

    /// Text content: a string, or an array of `{"type": "text", "text": ...}` parts.
    fn content(p: Parser, v: ?Value, role: []const u8) error{ BadRequest, OutOfMemory }![]const u8 {
        const c = v orelse return if (std.mem.eql(u8, role, "assistant")) "" else p.fail("messages", "a message has no content", .{});
        switch (c) {
            .string => |s| return s,
            .array => |parts| {
                var out: std.ArrayList(u8) = .empty;
                for (parts.items) |part| {
                    if (part != .object) return p.fail("messages", "a content part must be an object", .{});
                    const kind = if (get(part.object, "type")) |t| try p.string(t, "type") else "text";
                    if (!std.mem.eql(u8, kind, "text")) return p.fail("messages", "content parts of type '{s}' are not supported (text only)", .{kind});
                    const text = get(part.object, "text") orelse return p.fail("messages", "a text part has no 'text'", .{});
                    try out.appendSlice(p.arena, try p.string(text, "text"));
                }
                return out.items;
            },
            else => return p.fail("messages", "the content of a message must be a string or an array of text parts", .{}),
        }
    }

    fn messages(p: Parser, v: Value) error{ BadRequest, OutOfMemory }![]const lib_chat.Message {
        if (v != .array or v.array.items.len == 0) return p.fail("messages", "'messages' must be a non-empty array", .{});
        const out = try p.arena.alloc(lib_chat.Message, v.array.items.len);
        for (v.array.items, out) |m, *dst| {
            if (m != .object) return p.fail("messages", "a message must be an object", .{});
            const role_value = get(m.object, "role") orelse return p.fail("messages", "a message has no role", .{});
            const role = try p.string(role_value, "role");
            dst.role = if (std.mem.eql(u8, role, "system") or std.mem.eql(u8, role, "developer"))
                .system
            else if (std.mem.eql(u8, role, "user"))
                .user
            else if (std.mem.eql(u8, role, "assistant"))
                .assistant
            else
                return p.fail("messages", "the role '{s}' is not supported (system, user and assistant)", .{role});
            dst.content = try p.content(get(m.object, "content"), role);
        }
        return out;
    }

    fn stops(p: Parser, v: Value) error{ BadRequest, OutOfMemory }![]const []const u8 {
        switch (v) {
            .string => |s| {
                if (s.len == 0) return p.fail("stop", "a stop string cannot be empty", .{});
                const out = try p.arena.alloc([]const u8, 1);
                out[0] = s;
                return out;
            },
            .array => |a| {
                if (a.items.len > max_stops) return p.fail("stop", "at most {d} stop strings are allowed", .{max_stops});
                const out = try p.arena.alloc([]const u8, a.items.len);
                for (a.items, out) |item, *dst| {
                    dst.* = try p.string(item, "stop");
                    if (dst.len == 0) return p.fail("stop", "a stop string cannot be empty", .{});
                }
                return out;
            },
            else => return p.fail("stop", "'stop' must be a string or an array of strings", .{}),
        }
    }

    fn promptIds(p: Parser, a: []const Value) error{ BadRequest, OutOfMemory }![]const u32 {
        const out = try p.arena.alloc(u32, a.len);
        for (a, out) |item, *dst| dst.* = try p.ranged(item, "prompt", 0, std.math.maxInt(u32));
        return out;
    }
};

/// Parse the body of a request. On `error.BadRequest`, `err` says what is wrong.
pub fn parse(arena: Allocator, endpoint: Endpoint, body: []const u8, err: *ApiError) error{ BadRequest, OutOfMemory }!Request {
    var msg_buf: [256]u8 = undefined;
    const p: Parser = .{ .arena = arena, .err = err, .buf = &msg_buf };
    const root = std.json.parseFromSliceLeaky(Value, arena, body, .{}) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            err.* = .{ .message = "the request body is not valid JSON" };
            return error.BadRequest;
        },
    };
    if (root != .object) {
        err.* = .{ .message = "the request body must be a JSON object" };
        return error.BadRequest;
    }
    const o = root.object;
    var r: Request = .{ .endpoint = endpoint };
    // Everything below may write into `msg_buf`; `err.message` must outlive it, so copy it into the arena on failure.
    errdefer if (err.message.ptr == &msg_buf) {
        err.message = arena.dupe(u8, err.message) catch "bad request";
    };

    if (get(o, "model")) |v| r.model = try p.string(v, "model");
    switch (endpoint) {
        .chat => r.messages = try p.messages(get(o, "messages") orelse return p.fail("messages", "'messages' is required", .{})),
        .completions => {
            const v = get(o, "prompt") orelse return p.fail("prompt", "'prompt' is required", .{});
            switch (v) {
                .string => |s| r.prompt_text = s,
                .array => |a| {
                    if (a.items.len > 0 and a.items[0] == .integer) {
                        r.prompt_ids = try p.promptIds(a.items);
                    } else if (a.items.len == 1 and a.items[0] == .string) {
                        r.prompt_text = a.items[0].string;
                    } else return p.fail("prompt", "'prompt' must be a string or an array of token ids (several prompts at once are not supported)", .{});
                },
                else => return p.fail("prompt", "'prompt' must be a string or an array of token ids", .{}),
            }
            if (get(o, "echo")) |e| r.echo = try p.boolean(e, "echo");
        },
    }
    if (get(o, "stream")) |v| r.stream = try p.boolean(v, "stream");
    if (get(o, "stream_options")) |v| {
        if (v != .object) return p.fail("stream_options", "'stream_options' must be an object", .{});
        if (get(v.object, "include_usage")) |u| r.include_usage = try p.boolean(u, "include_usage");
    }
    if (get(o, "n")) |v| if (try p.int(v, "n") != 1) return p.fail("n", "only n = 1 is supported", .{});
    if (get(o, "best_of")) |v| if (try p.int(v, "best_of") != 1) return p.fail("best_of", "only best_of = 1 is supported", .{});
    for ([_][]const u8{ "tools", "functions", "tool_choice", "function_call" }) |name| {
        if (get(o, name)) |v| if (!(v == .array and v.array.items.len == 0) and !(v == .string and std.mem.eql(u8, v.string, "none")))
            return p.fail(name, "'{s}' is not supported", .{name});
    }
    if (get(o, "response_format")) |v| if (v == .object) {
        if (get(v.object, "type")) |t| if (t == .string and !std.mem.eql(u8, t.string, "text"))
            return p.fail("response_format", "only response_format type 'text' is supported", .{});
    };

    if (get(o, "max_completion_tokens") orelse get(o, "max_tokens")) |v| r.max_tokens = try p.ranged(v, "max_tokens", 1, std.math.maxInt(u32));
    if (get(o, "temperature")) |v| r.sampling.temp = try p.float(v, "temperature");
    if (get(o, "top_p")) |v| r.sampling.top_p = try p.float(v, "top_p");
    if (get(o, "top_k")) |v| r.sampling.top_k = try p.ranged(v, "top_k", 0, std.math.maxInt(u32));
    if (get(o, "min_p")) |v| r.sampling.min_p = try p.float(v, "min_p");
    if (get(o, "presence_penalty")) |v| r.sampling.presence_penalty = try p.float(v, "presence_penalty");
    if (get(o, "frequency_penalty")) |v| r.sampling.frequency_penalty = try p.float(v, "frequency_penalty");
    if (get(o, "repetition_penalty")) |v| r.sampling.repetition_penalty = try p.float(v, "repetition_penalty");
    if (get(o, "seed")) |v| {
        r.sampling.seed = @bitCast(try p.int(v, "seed"));
        r.has_seed = true;
    }
    r.sampling.validate() catch return p.fail("temperature", "a sampling parameter is out of range (temperature >= 0, 0 < top_p <= 1, 0 <= min_p <= 1, repetition_penalty > 0)", .{});
    if (get(o, "stop")) |v| r.stops = try p.stops(v);
    if (get(o, "cache_salt")) |v| r.cache_salt = try p.string(v, "cache_salt");

    switch (endpoint) {
        .chat => if (get(o, "logprobs")) |v| if (try p.boolean(v, "logprobs")) {
            r.logprobs = if (get(o, "top_logprobs")) |t| @intCast(try p.ranged(t, "top_logprobs", 0, request.max_top_logprobs)) else 0;
        },
        .completions => if (get(o, "logprobs")) |v| {
            r.logprobs = @intCast(try p.ranged(v, "logprobs", 0, request.max_top_logprobs));
        },
    }
    return r;
}

// ---- answers ----

pub const Usage = struct { prompt_tokens: u32, completion_tokens: u32 };

/// What was said about one sampled token.
pub const TokenInfo = struct {
    id: u32,
    logprob: f32,
    n_top: u8,
    top: [request.max_top_logprobs]sampler.TokenLogprob,
};

/// Resolves a token id to its bytes (the server's tokenizer).
pub const Detok = struct {
    ctx: *const anyopaque,
    bytes: *const fn (ctx: *const anyopaque, gpa: Allocator, id: u32, out: *std.ArrayList(u8)) void,
};

/// Everything the writers of one answer have in common.
pub const Reply = struct {
    gpa: Allocator,
    endpoint: Endpoint,
    id: []const u8,
    model: []const u8,
    created: i64,
    detok: Detok,

    fn begin(r: *const Reply, jw: *std.json.Stringify, object: []const u8) !void {
        try jw.beginObject();
        try jw.objectField("id");
        try jw.write(r.id);
        try jw.objectField("object");
        try jw.write(object);
        try jw.objectField("created");
        try jw.write(r.created);
        try jw.objectField("model");
        try jw.write(r.model);
    }

    /// A JSON string for text that may not be valid UTF-8.
    fn text(r: *const Reply, jw: *std.json.Stringify, s: []const u8) !void {
        var clean: std.ArrayList(u8) = .empty;
        defer clean.deinit(r.gpa);
        try jw.write(try utf8.sanitize(r.gpa, s, &clean));
    }

    fn tokenFields(r: *const Reply, jw: *std.json.Stringify, id: u32, logprob: f32, bytes_scratch: *std.ArrayList(u8)) !void {
        bytes_scratch.clearRetainingCapacity();
        r.detok.bytes(r.detok.ctx, r.gpa, id, bytes_scratch);
        try jw.objectField("token");
        try r.text(jw, bytes_scratch.items);
        try jw.objectField("logprob");
        try jw.write(@max(logprob, -9999.0));
        try jw.objectField("bytes");
        try jw.beginArray();
        for (bytes_scratch.items) |b| try jw.write(b);
        try jw.endArray();
    }

    /// The `logprobs` member for the tokens in `infos`: chat's `{content: [...]}` or completions' parallel arrays.
    /// `offset` is where the text of the first token starts, in bytes of the completion.
    fn logprobs(r: *const Reply, jw: *std.json.Stringify, infos: []const TokenInfo, offset: usize) !void {
        var scratch: std.ArrayList(u8) = .empty;
        defer scratch.deinit(r.gpa);
        try jw.objectField("logprobs");
        if (infos.len == 0) return jw.write(null);
        try jw.beginObject();
        switch (r.endpoint) {
            .chat => {
                try jw.objectField("content");
                try jw.beginArray();
                for (infos) |t| {
                    try jw.beginObject();
                    try r.tokenFields(jw, t.id, t.logprob, &scratch);
                    try jw.objectField("top_logprobs");
                    try jw.beginArray();
                    for (t.top[0..t.n_top]) |alt| {
                        try jw.beginObject();
                        try r.tokenFields(jw, alt.token, alt.logprob, &scratch);
                        try jw.endObject();
                    }
                    try jw.endArray();
                    try jw.endObject();
                }
                try jw.endArray();
                try jw.objectField("refusal");
                try jw.write(null);
            },
            .completions => {
                try jw.objectField("tokens");
                try jw.beginArray();
                for (infos) |t| {
                    scratch.clearRetainingCapacity();
                    r.detok.bytes(r.detok.ctx, r.gpa, t.id, &scratch);
                    try r.text(jw, scratch.items);
                }
                try jw.endArray();
                try jw.objectField("token_logprobs");
                try jw.beginArray();
                for (infos) |t| try jw.write(@max(t.logprob, -9999.0));
                try jw.endArray();
                try jw.objectField("top_logprobs");
                try jw.beginArray();
                for (infos) |t| {
                    try jw.beginObject();
                    for (t.top[0..t.n_top]) |alt| {
                        scratch.clearRetainingCapacity();
                        r.detok.bytes(r.detok.ctx, r.gpa, alt.token, &scratch);
                        var clean: std.ArrayList(u8) = .empty;
                        defer clean.deinit(r.gpa);
                        try jw.objectField(try utf8.sanitize(r.gpa, scratch.items, &clean));
                        try jw.write(@max(alt.logprob, -9999.0));
                    }
                    try jw.endObject();
                }
                try jw.endArray();
                try jw.objectField("text_offset");
                try jw.beginArray();
                var at = offset;
                for (infos) |t| {
                    try jw.write(at);
                    scratch.clearRetainingCapacity();
                    r.detok.bytes(r.detok.ctx, r.gpa, t.id, &scratch);
                    at += scratch.items.len;
                }
                try jw.endArray();
            },
        }
        try jw.endObject();
    }

    fn usage(jw: *std.json.Stringify, u: Usage) !void {
        try jw.objectField("usage");
        try jw.beginObject();
        try jw.objectField("prompt_tokens");
        try jw.write(u.prompt_tokens);
        try jw.objectField("completion_tokens");
        try jw.write(u.completion_tokens);
        try jw.objectField("total_tokens");
        try jw.write(u.prompt_tokens + u.completion_tokens);
        try jw.endObject();
    }

    /// The whole answer of a request that does not stream.
    pub fn whole(r: *const Reply, w: *Io.Writer, content: []const u8, finish: []const u8, u: Usage, infos: []const TokenInfo) !void {
        var jw: std.json.Stringify = .{ .writer = w, .options = .{} };
        try r.begin(&jw, if (r.endpoint == .chat) "chat.completion" else "text_completion");
        try jw.objectField("choices");
        try jw.beginArray();
        try jw.beginObject();
        try jw.objectField("index");
        try jw.write(0);
        if (r.endpoint == .chat) {
            try jw.objectField("message");
            try jw.beginObject();
            try jw.objectField("role");
            try jw.write("assistant");
            try jw.objectField("content");
            try r.text(&jw, content);
            try jw.endObject();
        } else {
            try jw.objectField("text");
            try r.text(&jw, content);
        }
        try r.logprobs(&jw, infos, 0);
        try jw.objectField("finish_reason");
        try jw.write(finish);
        try jw.endObject();
        try jw.endArray();
        try usage(&jw, u);
        try jw.endObject();
    }

    /// One chunk of a stream: new text, the role on the first chunk of a chat, the finish reason on the last.
    pub fn chunk(r: *const Reply, w: *Io.Writer, delta: []const u8, role: bool, finish: ?[]const u8, infos: []const TokenInfo, offset: usize) !void {
        var jw: std.json.Stringify = .{ .writer = w, .options = .{} };
        try r.begin(&jw, if (r.endpoint == .chat) "chat.completion.chunk" else "text_completion");
        try jw.objectField("choices");
        try jw.beginArray();
        try jw.beginObject();
        try jw.objectField("index");
        try jw.write(0);
        if (r.endpoint == .chat) {
            try jw.objectField("delta");
            try jw.beginObject();
            if (role) {
                try jw.objectField("role");
                try jw.write("assistant");
            }
            if (delta.len > 0 or role) {
                try jw.objectField("content");
                try r.text(&jw, delta);
            }
            try jw.endObject();
        } else {
            try jw.objectField("text");
            try r.text(&jw, delta);
        }
        try r.logprobs(&jw, infos, offset);
        try jw.objectField("finish_reason");
        if (finish) |f| try jw.write(f) else try jw.write(null);
        try jw.endObject();
        try jw.endArray();
        try jw.endObject();
    }

    /// The last chunk of a stream that asked for usage: no choices, the counts.
    pub fn usageChunk(r: *const Reply, w: *Io.Writer, u: Usage) !void {
        var jw: std.json.Stringify = .{ .writer = w, .options = .{} };
        try r.begin(&jw, if (r.endpoint == .chat) "chat.completion.chunk" else "text_completion");
        try jw.objectField("choices");
        try jw.beginArray();
        try jw.endArray();
        try usage(&jw, u);
        try jw.endObject();
    }
};

pub fn writeError(w: *Io.Writer, e: ApiError) !void {
    var jw: std.json.Stringify = .{ .writer = w, .options = .{} };
    try jw.beginObject();
    try jw.objectField("error");
    try jw.beginObject();
    try jw.objectField("message");
    try jw.write(e.message);
    try jw.objectField("type");
    try jw.write(e.kind);
    try jw.objectField("param");
    try jw.write(e.param);
    try jw.objectField("code");
    try jw.write(e.code);
    try jw.endObject();
    try jw.endObject();
}

pub fn writeModels(w: *Io.Writer, id: []const u8, created: i64) !void {
    var jw: std.json.Stringify = .{ .writer = w, .options = .{} };
    try jw.beginObject();
    try jw.objectField("object");
    try jw.write("list");
    try jw.objectField("data");
    try jw.beginArray();
    try jw.beginObject();
    try jw.objectField("id");
    try jw.write(id);
    try jw.objectField("object");
    try jw.write("model");
    try jw.objectField("created");
    try jw.write(created);
    try jw.objectField("owned_by");
    try jw.write("uselessinfer");
    try jw.endObject();
    try jw.endArray();
    try jw.endObject();
}
