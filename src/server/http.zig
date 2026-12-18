//! HTTP: one connection per thread, keep-alive, routing, and the handlers of the endpoints. A completion request is
//! tokenized here, handed to the engine thread as a `Job`, and answered from the batches of tokens that come back,
//! whole or as server-sent events. The text is detokenized here too, with stop strings applied to it: when one
//! completes, the job is cancelled and the engine drops the request.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const http = std.http;
const api = @import("api.zig");
const service = @import("service.zig");
const Tokenizer = @import("../tokenizer/tokenizer.zig").Tokenizer;
const Utf8Stream = @import("../tokenizer/tokenizer.zig").Utf8Stream;
const chat = @import("../tokenizer/chat.zig");
const stop = @import("../tokenizer/stop.zig");

const Event = service.Event;

/// What the connection threads share. Everything but the counters is fixed when the server starts.
pub const Context = struct {
    gpa: Allocator,
    io: Io,
    svc: *service.Service,
    tok: *const Tokenizer,
    template: chat.Template,
    /// The model's name in `/v1/models` and in answers.
    alias: []const u8,
    created: i64,
    max_model_len: u32,
    /// The tokens that end a generation (the model's end-of-generation set).
    stop_ids: []const u32,
    max_body: usize = 4 << 20,
    next_id: std.atomic.Value(u64) = .init(1),

    fn now(c: *const Context) i64 {
        return Io.Timestamp.now(c.io, .real).toSeconds();
    }
};

/// Serve requests from `stream` until the client leaves or something fails.
pub fn serveConnection(ctx: *Context, stream: Io.net.Stream) void {
    defer stream.close(ctx.io);
    // The buffer of the reader must hold the whole head of a request.
    var recv_buf: [16 * 1024]u8 = undefined;
    var send_buf: [16 * 1024]u8 = undefined;
    var reader = stream.reader(ctx.io, &recv_buf);
    var writer = stream.writer(ctx.io, &send_buf);
    var server = http.Server.init(&reader.interface, &writer.interface);
    while (true) {
        var req = server.receiveHead() catch return;
        const keep = handle(ctx, &req) catch return;
        if (!keep) return;
    }
}

const json_type: http.Header = .{ .name = "content-type", .value = "application/json" };

fn respond(req: *http.Server.Request, status: http.Status, body: []const u8, content_type: http.Header, keep: bool) !void {
    try req.respond(body, .{ .status = status, .keep_alive = keep, .extra_headers = &.{content_type} });
}

fn respondError(req: *http.Server.Request, arena: Allocator, e: api.ApiError, keep: bool) !void {
    var out: Io.Writer.Allocating = .init(arena);
    try api.writeError(&out.writer, e);
    try respond(req, e.status, out.written(), json_type, keep);
}

fn simpleError(req: *http.Server.Request, arena: Allocator, status: http.Status, kind: []const u8, message: []const u8, keep: bool) !bool {
    try respondError(req, arena, .{ .status = status, .kind = kind, .message = message }, keep);
    return keep;
}

/// Route one request; true when the connection can take another.
fn handle(ctx: *Context, req: *http.Server.Request) !bool {
    var arena_state = std.heap.ArenaAllocator.init(ctx.gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const keep = req.head.keep_alive;
    const method = req.head.method;
    // The request line stays valid only until the body is read.
    const target = req.head.target;
    const path = arena.dupe(u8, target[0 .. std.mem.findScalar(u8, target, '?') orelse target.len]) catch return false;

    const is = struct {
        fn path_(p: []const u8, want: []const u8) bool {
            return std.mem.eql(u8, p, want);
        }
    }.path_;
    if (is(path, "/health") or is(path, "/v1/health")) {
        if (method != .GET and method != .HEAD) return methodNotAllowed(req, arena, "GET", keep);
        try respond(req, .ok, "{\"status\":\"ok\"}", json_type, keep);
        return keep;
    } else if (is(path, "/v1/models") or is(path, "/models")) {
        if (method != .GET and method != .HEAD) return methodNotAllowed(req, arena, "GET", keep);
        var out: Io.Writer.Allocating = .init(arena);
        try api.writeModels(&out.writer, ctx.alias, ctx.created);
        try respond(req, .ok, out.written(), json_type, keep);
        return keep;
    } else if (is(path, "/metrics")) {
        if (method != .GET and method != .HEAD) return methodNotAllowed(req, arena, "GET", keep);
        var out: Io.Writer.Allocating = .init(arena);
        try metrics(ctx, &out.writer);
        try respond(req, .ok, out.written(), .{ .name = "content-type", .value = "text/plain; version=0.0.4" }, keep);
        return keep;
    } else if (is(path, "/v1/chat/completions") or is(path, "/chat/completions")) {
        if (method != .POST) return methodNotAllowed(req, arena, "POST", keep);
        return completion(ctx, req, arena, .chat, keep);
    } else if (is(path, "/v1/completions") or is(path, "/completions")) {
        if (method != .POST) return methodNotAllowed(req, arena, "POST", keep);
        return completion(ctx, req, arena, .completions, keep);
    }
    return simpleError(req, arena, .not_found, "invalid_request_error", "no such endpoint", keep);
}

fn methodNotAllowed(req: *http.Server.Request, arena: Allocator, allow: []const u8, keep: bool) !bool {
    var out: Io.Writer.Allocating = .init(arena);
    try api.writeError(&out.writer, .{ .status = .method_not_allowed, .message = "method not allowed on this endpoint" });
    try req.respond(out.written(), .{ .status = .method_not_allowed, .keep_alive = keep, .extra_headers = &.{ json_type, .{ .name = "allow", .value = allow } } });
    return keep;
}

// ---- the text of a generation ----

/// Turns the engine's events into text: detokenizes (holding back half characters), applies the stop strings, and notes
/// how the generation ended.
const Gen = struct {
    arena: Allocator,
    tok: *const Tokenizer,
    matcher: ?stop.Matcher,
    utf8: Utf8Stream = .{},
    raw: std.ArrayList(u8) = .empty,
    piece: std.ArrayList(u8) = .empty,
    n_tokens: u32 = 0,
    finish: ?[]const u8 = null,
    /// A stop string completed (the text after it is dropped).
    matched: bool = false,

    fn text(g: *Gen, s: []const u8, delta: *std.ArrayList(u8)) !void {
        if (g.matcher) |*m| {
            if (try m.push(s, delta)) {
                g.matched = true;
                g.finish = "stop";
            }
        } else try delta.appendSlice(g.arena, s);
    }

    /// Take one event: its text goes to `delta`. After the generation has finished, events are ignored.
    fn feed(g: *Gen, ev: Event, delta: *std.ArrayList(u8)) !void {
        if (g.finish != null) return;
        g.n_tokens += 1;
        if (ev.finish != .stop) { // the end-of-generation token has no text
            g.raw.clearRetainingCapacity();
            g.piece.clearRetainingCapacity();
            g.tok.appendTokenBytes(g.arena, ev.token, &g.raw) catch {};
            try g.utf8.push(g.arena, g.raw.items, &g.piece);
            try g.text(g.piece.items, delta);
            if (g.matched) return;
        }
        if (ev.finish) |f| g.finish = switch (f) {
            .stop => "stop",
            .length, .context => "length",
        };
    }

    /// The events are over: show what was held back.
    fn end(g: *Gen, delta: *std.ArrayList(u8)) !void {
        if (g.matched) return;
        g.piece.clearRetainingCapacity();
        try g.utf8.flush(g.arena, &g.piece);
        try g.text(g.piece.items, delta);
        if (g.matcher) |*m| if (!g.matched) try m.flush(delta);
        if (g.finish == null) g.finish = "length";
    }
};

fn detokBytes(ctx: *const anyopaque, gpa: Allocator, id: u32, out: *std.ArrayList(u8)) void {
    const tok: *const Tokenizer = @ptrCast(@alignCast(ctx));
    tok.appendTokenBytes(gpa, id, out) catch {};
}

fn info(ev: Event) api.TokenInfo {
    return .{ .id = ev.token, .logprob = ev.logprob orelse 0, .n_top = ev.n_top, .top = ev.top };
}

/// How an engine error reads to the client.
fn jobError(err: anyerror) api.ApiError {
    return switch (err) {
        error.PromptTooLong => .{ .code = "context_length_exceeded", .message = "the prompt does not leave room for a reply in the context of the model" },
        error.EmptyPrompt => .{ .message = "the prompt is empty" },
        error.TokenOutOfRange => .{ .message = "a token id is outside the vocabulary of the model" },
        error.InvalidArgument => .{ .message = "invalid parameters" },
        error.Stopping, error.Unavailable => .{ .status = .service_unavailable, .kind = "server_error", .message = "the server is shutting down" },
        else => .{ .status = .internal_server_error, .kind = "server_error", .message = "the engine failed" },
    };
}

fn randomSeed(ctx: *Context) u64 {
    var seed: u64 = 0;
    ctx.io.random(std.mem.asBytes(&seed));
    return seed;
}

fn completion(ctx: *Context, req: *http.Server.Request, arena: Allocator, endpoint: api.Endpoint, keep: bool) !bool {
    _ = ctx.svc.counters.requests.fetchAdd(1, .monotonic);
    errdefer _ = ctx.svc.counters.errors.fetchAdd(1, .monotonic);
    const body = readBody(ctx, req, arena) catch |err| {
        _ = ctx.svc.counters.errors.fetchAdd(1, .monotonic);
        const too_large = err == error.TooLarge;
        try respondError(req, arena, .{
            .status = if (too_large) .payload_too_large else .bad_request,
            .message = if (too_large) "the request body is too large" else "cannot read the request body",
        }, false);
        return false;
    };
    var perr: api.ApiError = .{};
    const r = api.parse(arena, endpoint, body, &perr) catch |err| switch (err) {
        error.BadRequest => {
            _ = ctx.svc.counters.errors.fetchAdd(1, .monotonic);
            try respondError(req, arena, perr, keep);
            return keep;
        },
        error.OutOfMemory => return error.OutOfMemory,
    };

    // The prompt, as token ids.
    var ids: std.ArrayList(u32) = .empty;
    var echo_text: []const u8 = "";
    switch (endpoint) {
        .chat => {
            const prefill = r.messages[r.messages.len - 1].role == .assistant;
            var formatted: std.ArrayList(u8) = .empty;
            try chat.format(arena, ctx.template, r.messages, !prefill, &formatted);
            try ctx.tok.encode(arena, formatted.items, .{ .add_special = ctx.template.kind == .none }, &ids);
        },
        .completions => {
            if (r.prompt_ids) |p| {
                try ids.appendSlice(arena, p);
            } else {
                try ctx.tok.encode(arena, r.prompt_text.?, .{}, &ids);
                echo_text = r.prompt_text.?;
            }
        },
    }
    for (ids.items) |id| if (id >= ctx.tok.n_vocab) {
        _ = ctx.svc.counters.errors.fetchAdd(1, .monotonic);
        try respondError(req, arena, .{ .message = "a token id is outside the vocabulary of the model", .param = "prompt" }, keep);
        return keep;
    };
    if (ids.items.len == 0 or ids.items.len >= ctx.max_model_len) {
        _ = ctx.svc.counters.errors.fetchAdd(1, .monotonic);
        try respondError(req, arena, if (ids.items.len == 0)
            .{ .message = "the prompt is empty", .param = "prompt" }
        else
            jobError(error.PromptTooLong), keep);
        return keep;
    }
    const room: u32 = ctx.max_model_len - @as(u32, @intCast(ids.items.len));
    var sampling = r.sampling;
    if (!r.has_seed) sampling.seed = randomSeed(ctx);

    var job: service.Job = .{ .prompt = ids.items, .params = .{
        .max_tokens = @min(r.max_tokens orelse room, room),
        .sampling = sampling,
        .stop_ids = ctx.stop_ids,
        .logprobs = r.logprobs,
        .cache_salt = r.cache_salt,
    } };
    ctx.svc.submit(&job) catch |err| {
        _ = ctx.svc.counters.errors.fetchAdd(1, .monotonic);
        try respondError(req, arena, jobError(err), keep);
        return keep;
    };
    defer ctx.svc.finish(&job);

    var gen: Gen = .{
        .arena = arena,
        .tok = ctx.tok,
        .matcher = if (r.stops.len > 0) try stop.Matcher.init(arena, r.stops) else null,
    };
    var id_buf: [40]u8 = undefined;
    const reply: api.Reply = .{
        .gpa = arena,
        .endpoint = endpoint,
        .id = std.fmt.bufPrint(&id_buf, "{s}-{d}", .{ if (endpoint == .chat) "chatcmpl" else "cmpl", ctx.next_id.fetchAdd(1, .monotonic) }) catch unreachable,
        .model = ctx.alias,
        .created = ctx.now(),
        .detok = .{ .ctx = ctx.tok, .bytes = detokBytes },
    };
    _ = ctx.svc.counters.prompt_tokens.fetchAdd(ids.items.len, .monotonic);
    const keep_after = if (r.stream)
        try streamAnswer(ctx, req, arena, &job, &gen, &reply, &r, if (r.echo) echo_text else "", ids.items.len, keep)
    else
        try wholeAnswer(ctx, req, arena, &job, &gen, &reply, &r, if (r.echo) echo_text else "", ids.items.len, keep);
    _ = ctx.svc.counters.generated_tokens.fetchAdd(gen.n_tokens, .monotonic);
    return keep_after;
}

fn readBody(ctx: *Context, req: *http.Server.Request, arena: Allocator) ![]u8 {
    const len = req.head.content_length;
    if (len) |n| if (n > ctx.max_body) return error.TooLarge;
    var buf: [1024]u8 = undefined;
    const reader = try req.readerExpectContinue(&buf);
    if (len) |n| return reader.readAlloc(arena, @intCast(n));
    return reader.allocRemaining(arena, .limited(ctx.max_body)) catch |err| switch (err) {
        error.StreamTooLong => error.TooLarge,
        else => |e| e,
    };
}

/// Feed a batch to the generation. `delta` gets the new text and `infos` the logprobs of the tokens consumed.
fn consume(job: *service.Job, ctx: *Context, gen: *Gen, r: *const api.Request, batch: []const Event, delta: *std.ArrayList(u8), infos: *std.ArrayList(api.TokenInfo)) !void {
    for (batch) |ev| {
        const before = gen.finish != null;
        try gen.feed(ev, delta);
        if (r.logprobs != null and ev.logprob != null and !before) try infos.append(gen.arena, info(ev));
    }
    // A stop string has ended it: the engine can drop the request.
    if (gen.matched) ctx.svc.cancel(job);
}

fn wholeAnswer(ctx: *Context, req: *http.Server.Request, arena: Allocator, job: *service.Job, gen: *Gen, reply: *const api.Reply, r: *const api.Request, echo: []const u8, n_prompt: usize, keep: bool) !bool {
    var batch: std.ArrayList(Event) = .empty;
    var text: std.ArrayList(u8) = .empty;
    var infos: std.ArrayList(api.TokenInfo) = .empty;
    try text.appendSlice(arena, echo);
    while (true) {
        batch.clearRetainingCapacity();
        const done = try ctx.svc.wait(job, &batch, arena);
        try consume(job, ctx, gen, r, batch.items, &text, &infos);
        if (done) break;
    }
    if (job.err) |err| {
        _ = ctx.svc.counters.errors.fetchAdd(1, .monotonic);
        try respondError(req, arena, jobError(err), keep);
        return keep;
    }
    try gen.end(&text);
    var out: Io.Writer.Allocating = .init(arena);
    try reply.whole(&out.writer, text.items, gen.finish.?, .{ .prompt_tokens = @intCast(n_prompt), .completion_tokens = gen.n_tokens }, infos.items);
    try respond(req, .ok, out.written(), json_type, keep);
    return keep;
}

/// One server-sent event.
fn sendEvent(bw: *http.BodyWriter, data: []const u8) !void {
    try bw.writer.writeAll("data: ");
    try bw.writer.writeAll(data);
    try bw.writer.writeAll("\n\n");
    try bw.writer.flush();
    try bw.flush();
}

fn streamAnswer(ctx: *Context, req: *http.Server.Request, arena: Allocator, job: *service.Job, gen: *Gen, reply: *const api.Reply, r: *const api.Request, echo: []const u8, n_prompt: usize, keep: bool) !bool {
    var batch: std.ArrayList(Event) = .empty;
    var delta: std.ArrayList(u8) = .empty;
    var infos: std.ArrayList(api.TokenInfo) = .empty;
    var json: Io.Writer.Allocating = .init(arena);

    // Until the first batch there is still time to answer with a proper error status.
    var done = try ctx.svc.wait(job, &batch, arena);
    if (job.err != null and batch.items.len == 0) {
        _ = ctx.svc.counters.errors.fetchAdd(1, .monotonic);
        try respondError(req, arena, jobError(job.err.?), keep);
        return keep;
    }
    var body_buf: [4096]u8 = undefined;
    var bw = try req.respondStreaming(&body_buf, .{ .respond_options = .{
        .keep_alive = keep,
        .extra_headers = &.{
            .{ .name = "content-type", .value = "text/event-stream" },
            .{ .name = "cache-control", .value = "no-cache" },
        },
    } });
    errdefer ctx.svc.cancel(job); // the client is gone: stop generating
    var offset: usize = 0;
    var first = true;
    if (echo.len > 0) {
        try delta.appendSlice(arena, echo);
    }
    while (true) {
        try consume(job, ctx, gen, r, batch.items, &delta, &infos);
        // Over: the engine is done, or a stop string ended it (the engine will drop the request, which `finish` waits for).
        const over = done or gen.matched;
        if (over) try gen.end(&delta);
        const failed = done and job.err != null; // `err` is only stable once the job is done
        if (delta.items.len > 0 or infos.items.len > 0 or first or (over and !failed)) {
            json.clearRetainingCapacity();
            try reply.chunk(&json.writer, delta.items, first and reply.endpoint == .chat, if (over and !failed) gen.finish else null, infos.items, offset);
            try sendEvent(&bw, json.written());
            offset += delta.items.len;
            first = false;
            delta.clearRetainingCapacity();
            infos.clearRetainingCapacity();
        }
        if (over) break;
        batch.clearRetainingCapacity();
        done = try ctx.svc.wait(job, &batch, arena);
    }
    if (done and job.err != null) {
        _ = ctx.svc.counters.errors.fetchAdd(1, .monotonic);
        json.clearRetainingCapacity();
        try api.writeError(&json.writer, jobError(job.err.?));
        try sendEvent(&bw, json.written());
    } else if (r.include_usage) {
        json.clearRetainingCapacity();
        try reply.usageChunk(&json.writer, .{ .prompt_tokens = @intCast(n_prompt), .completion_tokens = gen.n_tokens });
        try sendEvent(&bw, json.written());
    }
    try sendEvent(&bw, "[DONE]");
    try bw.end();
    return keep;
}

// ---- /metrics ----

fn metrics(ctx: *Context, w: *Io.Writer) !void {
    const snap = ctx.svc.snap();
    const c = &ctx.svc.counters;
    const m = struct {
        fn counter(out: *Io.Writer, name: []const u8, help: []const u8, v: u64) !void {
            try out.print("# HELP uselessinfer_{s} {s}\n# TYPE uselessinfer_{s} counter\nuselessinfer_{s} {d}\n", .{ name, help, name, name, v });
        }
        fn gauge(out: *Io.Writer, name: []const u8, help: []const u8, v: u64) !void {
            try out.print("# HELP uselessinfer_{s} {s}\n# TYPE uselessinfer_{s} gauge\nuselessinfer_{s} {d}\n", .{ name, help, name, name, v });
        }
    };
    try m.counter(w, "requests_total", "Completion requests received.", c.requests.load(.monotonic));
    try m.counter(w, "request_errors_total", "Completion requests that ended in an error.", c.errors.load(.monotonic));
    try m.counter(w, "prompt_tokens_total", "Prompt tokens of accepted requests.", c.prompt_tokens.load(.monotonic));
    try m.counter(w, "generated_tokens_total", "Tokens generated for clients.", c.generated_tokens.load(.monotonic));
    try m.gauge(w, "requests_running", "Requests the engine is working on.", snap.running);
    try m.gauge(w, "requests_waiting", "Requests waiting for the engine.", snap.waiting);
    try m.counter(w, "engine_steps_total", "Steps the engine ran.", snap.stats.steps);
    try m.counter(w, "engine_computed_tokens_total", "Tokens the engine computed, recomputation included.", snap.stats.tokens);
    try m.counter(w, "engine_preemptions_total", "Requests preempted for lack of cache blocks.", snap.stats.preemptions);
    try w.writeAll("# HELP uselessinfer_kv_blocks Blocks of the KV cache, by group.\n# TYPE uselessinfer_kv_blocks gauge\n");
    for (0..snap.n_groups) |g| {
        try w.print("uselessinfer_kv_blocks{{group=\"{d}\",state=\"free\"}} {d}\n", .{ g, snap.free_blocks[g] });
        try w.print("uselessinfer_kv_blocks{{group=\"{d}\",state=\"total\"}} {d}\n", .{ g, snap.total_blocks[g] });
    }
    try m.counter(w, "spec_steps_total", "Steps of a request that carried a draft (speculative decoding).", snap.stats.draft_steps);
    try m.counter(w, "spec_draft_tokens_total", "Tokens drafted.", snap.stats.draft_tokens);
    try m.counter(w, "spec_accepted_tokens_total", "Drafted tokens that the model confirmed.", snap.stats.draft_accepted);
    try m.counter(w, "prefix_cache_lookups_total", "Admissions that looked for a cached prefix.", snap.stats.prefix_lookups);
    try m.counter(w, "prefix_cache_hits_total", "Admissions that found one.", snap.stats.prefix_hits);
    try m.counter(w, "prefix_cache_tokens_total", "Tokens of the requests that looked.", snap.stats.prefix_tokens);
    try m.counter(w, "prefix_cache_hit_tokens_total", "Tokens found in the cache instead of computed.", snap.stats.prefix_hit_tokens);
    if (snap.tier) |t| {
        try m.counter(w, "tier_ram_hits_total", "Blocks loaded from the RAM tier.", t.ram_hits);
        try m.counter(w, "tier_ssd_hits_total", "Blocks loaded from files.", t.ssd_hits);
        try m.counter(w, "tier_ssd_writes_total", "Block files written.", t.ssd_writes);
        try m.counter(w, "tier_rejected_total", "Block files dropped for failing their checks.", t.rejected);
        try m.counter(w, "tier_io_errors_total", "Errors writing or reading block files.", t.io_errors);
        try m.gauge(w, "tier_ram_blocks", "Blocks in the RAM tier.", t.ram_blocks);
        try m.gauge(w, "tier_ssd_files", "Block files.", t.ssd_files);
        try m.gauge(w, "tier_ssd_bytes", "Bytes of block files.", t.ssd_bytes);
    }
}
