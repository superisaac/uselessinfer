//! The HTTP server end to end: a generated model with a byte-level tokenizer behind the real listener, spoken to over
//! loopback sockets by a small HTTP/1.1 client written here (framing by content length or chunks). What comes back is checked
//! against the engine's own greedy generation: the same text, the same counts, with and without streaming, with stop
//! strings, concurrently, after a client leaves, and with the prefix cache seen through `/metrics`.
const std = @import("std");
const lib = @import("uselessinfer");
const harness = @import("engine_harness.zig");
const client = @import("http_client.zig");

const testing = std.testing;
const gpa = testing.allocator;
const Io = std.Io;
const fixture = lib.model.fixture;
const server = lib.server;
const Tokenizer = lib.tokenizer.Tokenizer;
const Value = std.json.Value;
const Response = client.Response;
const Conn = client.Conn;
const call = client.call;

const chatml_template = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

/// A server over a generated model, on an ephemeral port.
const Rig = struct {
    loaded: *fixture.Loaded,
    tok: Tokenizer,
    stop_ids: []u32,
    eng: *lib.engine.Engine,
    svc: *server.Service,
    srv: *server.Server,
    port: u16,

    fn create(max_seqs: u32, max_len: u32) !*Rig {
        return createWith(max_seqs, max_len, .{});
    }

    /// With speculative decoding configured (the engine drafts for the greedy requests it is given).
    fn createWith(max_seqs: u32, max_len: u32, spec: lib.engine.spec.Config) !*Rig {
        const r = try gpa.create(Rig);
        errdefer gpa.destroy(r);
        r.loaded = try fixture.Loaded.init(gpa, .{ .tokenizer = true, .chat_template = chatml_template, .head_dim = 32, .seed = 3 }, .{});
        errdefer r.loaded.deinit();
        r.tok = try Tokenizer.init(gpa, &r.loaded.file);
        errdefer r.tok.deinit();
        var stops: std.ArrayList(u32) = .empty;
        errdefer stops.deinit(gpa);
        for (0..r.tok.n_vocab) |id| if (r.tok.isEog(@intCast(id))) try stops.append(gpa, @intCast(id));
        r.stop_ids = try stops.toOwnedSlice(gpa);
        errdefer gpa.free(r.stop_ids);
        r.eng = try lib.engine.Engine.create(gpa, r.loaded.be, r.loaded.model.decoder(), .{
            .max_num_seqs = max_seqs,
            .max_num_batched_tokens = 64,
            .max_model_len = max_len,
            .kv = .{ .block_size = 4, .prefix_cache = true, .budget = .{ .n_blocks = 400 } },
            .spec = spec,
        });
        errdefer r.eng.destroy();
        r.svc = try server.Service.create(gpa, testing.io, r.eng);
        errdefer r.svc.destroy();
        const template = lib.tokenizer.chat.detect(r.loaded.file.getString("tokenizer.chat_template"), r.tok.specialText(r.tok.bos), r.tok.specialText(r.tok.eos));
        r.srv = try server.Server.create(gpa, testing.io, r.svc, &r.tok, .{
            .template = template,
            .alias = "tiny",
            .max_model_len = max_len,
            .stop_ids = r.stop_ids,
        }, .{ .port = 0 });
        errdefer r.srv.destroy();
        r.port = r.srv.port();
        try r.srv.start();
        return r;
    }

    fn destroy(r: *Rig) void {
        testing.expect(r.srv.stop(5000)) catch @panic("a connection was left open"); // the tests close what they open
        r.svc.destroy();
        r.srv.destroy();
        r.eng.destroy();
        gpa.free(r.stop_ids);
        r.tok.deinit();
        r.loaded.deinit();
        gpa.destroy(r);
    }

    fn connect(r: *Rig) !Io.net.Stream {
        return client.connect(r.port);
    }
};

fn chatBody(arena: std.mem.Allocator, user: []const u8, extra: []const u8) ![]u8 {
    return std.fmt.allocPrint(arena, "{{\"model\":\"tiny\",\"messages\":[{{\"role\":\"user\",\"content\":\"{s}\"}}],\"temperature\":0{s}{s}}}", .{ user, if (extra.len > 0) "," else "", extra });
}

fn completionBody(arena: std.mem.Allocator, prompt: []const u8, extra: []const u8) ![]u8 {
    return std.fmt.allocPrint(arena, "{{\"model\":\"tiny\",\"prompt\":\"{s}\",\"temperature\":0{s}{s}}}", .{ prompt, if (extra.len > 0) "," else "", extra });
}

// ---- what the engine alone says ----

/// The tokens the model generates greedily for `prompt`, the way the server stops them, and their text.
fn expected(r: *Rig, prompt: []const u32, max_tokens: u32, arena: std.mem.Allocator) !struct { text: []const u8, n: u32, stopped: bool } {
    const jobs = [_]harness.Job{.{ .prompt = prompt, .params = .{ .max_tokens = max_tokens, .stop_ids = r.stop_ids } }};
    const traces = try harness.soloAll(r.loaded.be, r.loaded.model.decoder(), &jobs, 256, .{});
    defer harness.freeTraces(traces);
    var text: std.ArrayList(u8) = .empty;
    const t = traces[0];
    const stopped = t.finish.? == .stop;
    for (t.tokens.items[0 .. t.tokens.items.len - @intFromBool(stopped)]) |id| try r.tok.appendTokenBytes(arena, id, &text);
    return .{ .text = text.items, .n = @intCast(t.tokens.items.len), .stopped = stopped };
}

fn encode(r: *Rig, arena: std.mem.Allocator, text: []const u8) ![]u32 {
    var ids: std.ArrayList(u32) = .empty;
    try r.tok.encode(arena, text, .{}, &ids);
    return ids.items;
}

/// The text of the first choice, or of `delta.content`.
fn choiceText(choice: Value) []const u8 {
    if (choice.object.get("text")) |t| return t.string;
    if (choice.object.get("message")) |m| return m.object.get("content").?.string;
    if (choice.object.get("delta")) |d| return if (d.object.get("content")) |c| c.string else "";
    unreachable;
}

/// What the server makes of the bytes of a generation: every byte that is not part of a valid UTF-8 sequence becomes
/// U+FFFD (the model has random weights, and its tokens are random bytes).
fn shown(arena: std.mem.Allocator, bytes: []const u8) ![]const u8 {
    var scratch: std.ArrayList(u8) = .empty;
    const clean = try lib.tokenizer.utf8.sanitize(arena, bytes, &scratch);
    return arena.dupe(u8, clean);
}

test "health, models and the errors of unknown paths and methods" {
    const r = try Rig.create(2, 256);
    defer r.destroy();
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const health = try call(r.port, "GET", "/health", null);
    defer health.deinit();
    try testing.expectEqual(@as(u16, 200), health.status);
    try testing.expectEqualStrings("{\"status\":\"ok\"}", health.body);

    const models = try call(r.port, "GET", "/v1/models", null);
    defer models.deinit();
    try testing.expectEqual(@as(u16, 200), models.status);
    const m = try models.json(arena);
    try testing.expectEqualStrings("list", m.object.get("object").?.string);
    try testing.expectEqualStrings("tiny", m.object.get("data").?.array.items[0].object.get("id").?.string);

    const missing = try call(r.port, "GET", "/v2/nothing", null);
    defer missing.deinit();
    try testing.expectEqual(@as(u16, 404), missing.status);
    try testing.expect((try missing.json(arena)).object.get("error") != null);

    const wrong = try call(r.port, "GET", "/v1/chat/completions", null);
    defer wrong.deinit();
    try testing.expectEqual(@as(u16, 405), wrong.status);
    try testing.expectEqualStrings("POST", wrong.header("allow").?);
    const post_health = try call(r.port, "POST", "/health", "{}");
    defer post_health.deinit();
    try testing.expectEqual(@as(u16, 405), post_health.status);
}

test "a completion and a chat completion say what the model says, with the counts of tokens" {
    const r = try Rig.create(2, 256);
    defer r.destroy();
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    // /v1/completions: the prompt is encoded as it is.
    const ids = try encode(r, arena, "the cat sat");
    const want = try expected(r, ids, 12, arena);
    const resp = try call(r.port, "POST", "/v1/completions", try completionBody(arena, "the cat sat", "\"max_tokens\":12"));
    defer resp.deinit();
    try testing.expectEqual(@as(u16, 200), resp.status);
    try testing.expectEqualStrings("application/json", resp.header("content-type").?);
    const body = try resp.json(arena);
    try testing.expectEqualStrings("text_completion", body.object.get("object").?.string);
    try testing.expectEqualStrings("tiny", body.object.get("model").?.string);
    const choice = body.object.get("choices").?.array.items[0];
    const text = choiceText(choice);
    try testing.expectEqualStrings(try shown(arena, want.text), text);
    try testing.expectEqualStrings(if (want.stopped) "stop" else "length", choice.object.get("finish_reason").?.string);
    const usage = body.object.get("usage").?.object;
    try testing.expectEqual(@as(i64, @intCast(ids.len)), usage.get("prompt_tokens").?.integer);
    try testing.expectEqual(@as(i64, want.n), usage.get("completion_tokens").?.integer);
    try testing.expectEqual(@as(i64, @intCast(ids.len)) + want.n, usage.get("total_tokens").?.integer);

    // /v1/chat/completions: the template wraps the message, and the BOS is not added twice.
    const prompt = "<|im_start|>user\nhello there<|im_end|>\n<|im_start|>assistant\n";
    const chat_ids = try encode(r, arena, prompt);
    const chat_want = try expected(r, chat_ids, 9, arena);
    const chat = try call(r.port, "POST", "/v1/chat/completions", try chatBody(arena, "hello there", "\"max_tokens\":9"));
    defer chat.deinit();
    try testing.expectEqual(@as(u16, 200), chat.status);
    const cb = try chat.json(arena);
    try testing.expectEqualStrings("chat.completion", cb.object.get("object").?.string);
    const cchoice = cb.object.get("choices").?.array.items[0];
    try testing.expectEqualStrings("assistant", cchoice.object.get("message").?.object.get("role").?.string);
    try testing.expectEqualStrings(try shown(arena, chat_want.text), choiceText(cchoice));
    try testing.expectEqual(@as(i64, @intCast(chat_ids.len)), cb.object.get("usage").?.object.get("prompt_tokens").?.integer);
    try testing.expectEqual(@as(i64, chat_want.n), cb.object.get("usage").?.object.get("completion_tokens").?.integer);
    // The same request again is answered the same, and the second time most of the prompt came from the cache.
    const again = try call(r.port, "POST", "/v1/chat/completions", try chatBody(arena, "hello there", "\"max_tokens\":9"));
    defer again.deinit();
    try testing.expectEqualStrings(choiceText(cchoice), choiceText((try again.json(arena)).object.get("choices").?.array.items[0]));
}

/// The events of a streamed answer: the text of the deltas, the finish reason, whether usage and `[DONE]` came.
const Stream = struct {
    text: std.ArrayList(u8) = .empty,
    finish: ?[]const u8 = null,
    usage_completion: ?i64 = null,
    n_events: usize = 0,
    done: bool = false,
    role_first: bool = false,
};

fn readStream(arena: std.mem.Allocator, resp: Response) !Stream {
    var s: Stream = .{};
    var events = std.mem.splitSequence(u8, resp.body, "\n\n");
    while (events.next()) |ev| {
        if (ev.len == 0) continue;
        try testing.expect(std.mem.startsWith(u8, ev, "data: "));
        const data = ev["data: ".len..];
        if (std.mem.eql(u8, data, "[DONE]")) {
            s.done = true;
            continue;
        }
        try testing.expect(!s.done); // nothing follows [DONE]
        const v = try std.json.parseFromSliceLeaky(Value, arena, data, .{});
        if (v.object.get("usage")) |u| s.usage_completion = u.object.get("completion_tokens").?.integer;
        const choices = v.object.get("choices").?.array.items;
        if (choices.len == 0) continue;
        if (s.n_events == 0) s.role_first = if (choices[0].object.get("delta")) |d| d.object.get("role") != null else true;
        s.n_events += 1;
        try s.text.appendSlice(arena, choiceText(choices[0]));
        if (choices[0].object.get("finish_reason")) |f| if (f == .string) {
            s.finish = f.string;
        };
    }
    return s;
}

test "a streamed answer has the text of the whole one, ends with a finish reason, usage and [DONE]" {
    const r = try Rig.create(2, 256);
    defer r.destroy();
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    for ([_]server.api.Endpoint{ .chat, .completions }) |endpoint| {
        const path = if (endpoint == .chat) "/v1/chat/completions" else "/v1/completions";
        const make = struct {
            fn body(a: std.mem.Allocator, e: server.api.Endpoint, extra: []const u8) ![]u8 {
                return if (e == .chat) chatBody(a, "stream me", extra) else completionBody(a, "stream me", extra);
            }
        }.body;
        const whole = try call(r.port, "POST", path, try make(arena, endpoint, "\"max_tokens\":14"));
        defer whole.deinit();
        const want_text = choiceText((try whole.json(arena)).object.get("choices").?.array.items[0]);
        const resp = try call(r.port, "POST", path, try make(arena, endpoint, "\"max_tokens\":14,\"stream\":true,\"stream_options\":{\"include_usage\":true}"));
        defer resp.deinit();
        try testing.expectEqual(@as(u16, 200), resp.status);
        try testing.expectEqualStrings("text/event-stream", resp.header("content-type").?);
        try testing.expectEqualStrings("chunked", resp.header("transfer-encoding").?);
        const s = try readStream(arena, resp);
        try testing.expect(s.done);
        try testing.expectEqualStrings(want_text, s.text.items);
        try testing.expect(s.finish != null and s.usage_completion != null);
        try testing.expect(s.n_events >= 2); // a stream, not one blob
        if (endpoint == .chat) try testing.expect(s.role_first);
    }
}

fn printable(c: u8) bool {
    return c >= 0x20 and c < 0x7f and c != '"' and c != '\\';
}

/// Where two printable ASCII bytes in a row start in `text` (not at the very start): a stop string that JSON can carry.
fn pickStop(text: []const u8) ?usize {
    var i: usize = 1;
    while (i + 2 < text.len) : (i += 1) if (printable(text[i]) and printable(text[i + 1])) return i;
    return null;
}

test "a stop string ends the answer before it, in whole and streamed answers, and the engine lets go of the request" {
    const r = try Rig.create(2, 256);
    defer r.destroy();
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    // Find a prompt whose greedy continuation has two lowercase letters in a row after something else.
    const prompts = [_][]const u8{ "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta" };
    var found = false;
    for (prompts) |prompt| {
        const ids = try encode(r, arena, prompt);
        const want = try expected(r, ids, 60, arena);
        const at = pickStop(want.text) orelse continue;
        const stop_str = want.text[at..][0..2];
        // The first occurrence of the stop string decides where the text ends.
        const cut = std.mem.find(u8, want.text, stop_str).?;
        const body = try completionBody(arena, prompt, try std.fmt.allocPrint(arena, "\"max_tokens\":60,\"stop\":[\"{s}\"]", .{stop_str}));
        const resp = try call(r.port, "POST", "/v1/completions", body);
        defer resp.deinit();
        try testing.expectEqual(@as(u16, 200), resp.status);
        const choice = (try resp.json(arena)).object.get("choices").?.array.items[0];
        const want_text = try shown(arena, want.text[0..cut]);
        try testing.expectEqualStrings(want_text, choiceText(choice));
        try testing.expectEqualStrings("stop", choice.object.get("finish_reason").?.string);
        // Streamed: nothing of the stop string is ever shown, even though it spans two tokens (one byte each).
        const sresp = try call(r.port, "POST", "/v1/completions", try std.fmt.allocPrint(arena, "{s},\"stream\":true}}", .{body[0 .. body.len - 1]}));
        defer sresp.deinit();
        const s = try readStream(arena, sresp);
        try testing.expect(s.done);
        try testing.expectEqualStrings(want_text, s.text.items);
        try testing.expectEqualStrings("stop", s.finish.?);
        found = true;
        break;
    }
    try testing.expect(found);
    // The engine dropped the requests that the stop strings cut short.
    try waitIdle(r);
}

/// Wait until the engine has no request in flight (it lets go of cancelled ones a moment after the client).
fn waitIdle(r: *Rig) !void {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    for (0..400) |_| {
        const m = try call(r.port, "GET", "/metrics", null);
        defer m.deinit();
        if (metric(m.body, "uselessinfer_requests_running") == 0 and metric(m.body, "uselessinfer_requests_waiting") == 0) return;
        try testing.io.sleep(.fromMilliseconds(10), .awake);
    }
    return error.EngineNeverIdle;
}

/// The value of a metric line `name value` (the first sample of that name).
fn metric(text: []const u8, name: []const u8) u64 {
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |l| {
        if (l.len > name.len and std.mem.startsWith(u8, l, name) and l[name.len] == ' ') return std.fmt.parseInt(u64, l[name.len + 1 ..], 10) catch 0;
    }
    return std.math.maxInt(u64);
}

test "bad requests get OpenAI-style errors, and the server goes on" {
    const r = try Rig.create(2, 64);
    defer r.destroy();
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const cases = [_]struct { path: []const u8, body: []const u8, status: u16, param: ?[]const u8 = null, code: ?[]const u8 = null }{
        .{ .path = "/v1/chat/completions", .body = "{not json", .status = 400 },
        .{ .path = "/v1/chat/completions", .body = "{\"messages\":[]}", .status = 400, .param = "messages" },
        .{ .path = "/v1/chat/completions", .body = "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"n\":2}", .status = 400, .param = "n" },
        .{ .path = "/v1/completions", .body = "{\"prompt\":\"x\",\"temperature\":-1}", .status = 400 },
        .{ .path = "/v1/completions", .body = "{\"prompt\":\"\"}", .status = 400, .param = "prompt" },
        .{ .path = "/v1/completions", .body = "{\"prompt\":[99999]}", .status = 400, .param = "prompt" },
        // 70 bytes of prompt do not fit a context of 64.
        .{ .path = "/v1/completions", .body = "{\"prompt\":\"0123456789012345678901234567890123456789012345678901234567890123456789\"}", .status = 400, .code = "context_length_exceeded" },
    };
    for (cases, 0..) |c, i| {
        errdefer std.debug.print("case {d}\n", .{i});
        const resp = try call(r.port, "POST", c.path, c.body);
        defer resp.deinit();
        try testing.expectEqual(c.status, resp.status);
        const e = (try resp.json(arena)).object.get("error").?.object;
        try testing.expectEqualStrings("invalid_request_error", e.get("type").?.string);
        try testing.expect(e.get("message").?.string.len > 0);
        if (c.param) |p| try testing.expectEqualStrings(p, e.get("param").?.string);
        if (c.code) |code| try testing.expectEqualStrings(code, e.get("code").?.string);
    }
    // A body that is too large is refused from its announced length alone, and the next request works.
    var c: Conn = undefined;
    c.init(try r.connect());
    try c.send("POST /v1/completions HTTP/1.1\r\nhost: x\r\nconnection: close\r\ncontent-length: 5242880\r\n\r\n");
    const too_large = try c.readResponse();
    c.close();
    defer too_large.deinit();
    try testing.expectEqual(@as(u16, 413), too_large.status);
    const ok = try call(r.port, "POST", "/v1/completions", "{\"prompt\":\"fine\",\"max_tokens\":2}");
    defer ok.deinit();
    try testing.expectEqual(@as(u16, 200), ok.status);
}

test "a connection can carry several requests" {
    const r = try Rig.create(2, 256);
    defer r.destroy();
    var c: Conn = undefined;
    c.init(try r.connect());
    defer c.close();
    for (0..3) |_| {
        try c.sendRequest("GET", "/health", null, false);
        const h = try c.readResponse();
        defer h.deinit();
        try testing.expectEqual(@as(u16, 200), h.status);
        try c.sendRequest("POST", "/v1/completions", "{\"prompt\":\"keep\",\"max_tokens\":3,\"temperature\":0}", false);
        const a = try c.readResponse();
        defer a.deinit();
        try testing.expectEqual(@as(u16, 200), a.status);
    }
    // A streamed answer in the middle does not break the framing either.
    try c.sendRequest("POST", "/v1/completions", "{\"prompt\":\"keep\",\"max_tokens\":3,\"stream\":true}", false);
    const s = try c.readResponse();
    defer s.deinit();
    try testing.expect(std.mem.endsWith(u8, s.body, "data: [DONE]\n\n"));
    try c.sendRequest("GET", "/health", null, true);
    const last = try c.readResponse();
    defer last.deinit();
    try testing.expectEqual(@as(u16, 200), last.status);
}

const Concurrent = struct {
    rig: *Rig,
    body: []const u8,
    path: []const u8,
    text: []u8 = &.{},
    ok: bool = false,

    fn run(c: *Concurrent) void {
        const resp = call(c.rig.port, "POST", c.path, c.body) catch return;
        defer resp.deinit();
        if (resp.status != 200) return;
        var arena_state = std.heap.ArenaAllocator.init(gpa);
        defer arena_state.deinit();
        const v = resp.json(arena_state.allocator()) catch return;
        const choice = v.object.get("choices").?.array.items[0];
        c.text = gpa.dupe(u8, choiceText(choice)) catch return;
        c.ok = true;
    }
};

test "requests at the same time are all answered, each as it would be alone, among more than the engine takes at once" {
    const r = try Rig.create(2, 256); // two at a time: the others wait their turn
    defer r.destroy();
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const prompts = [_][]const u8{ "one", "two", "three", "four", "five", "six", "seven" };
    var jobs: [prompts.len]Concurrent = undefined;
    var threads: [prompts.len]std.Thread = undefined;
    for (&jobs, prompts) |*j, p| j.* = .{ .rig = r, .path = "/v1/completions", .body = try completionBody(arena, p, "\"max_tokens\":20") };
    for (&threads, &jobs) |*t, *j| t.* = try std.Thread.spawn(.{}, Concurrent.run, .{j});
    for (threads) |t| t.join();
    for (jobs, prompts) |j, p| {
        defer gpa.free(j.text);
        try testing.expect(j.ok);
        const want = try expected(r, try encode(r, arena, p), 20, arena);
        try testing.expectEqualStrings(try shown(arena, want.text), j.text);
    }
    try waitIdle(r);
}

test "a client that leaves in the middle of a stream does not keep the engine busy" {
    const r = try Rig.create(2, 256);
    defer r.destroy();
    {
        var c: Conn = undefined;
        c.init(try r.connect());
        try c.sendRequest("POST", "/v1/completions", "{\"prompt\":\"leave\",\"max_tokens\":200,\"stream\":true,\"temperature\":0}", true);
        const head = try c.readHead();
        defer gpa.free(head.head);
        try testing.expectEqual(@as(u16, 200), head.status);
        _ = try c.line(); // a chunk size: the first events are on their way
        c.close();
    }
    // The request is cancelled, and a new one is served.
    try waitIdle(r);
    const ok = try call(r.port, "POST", "/v1/completions", "{\"prompt\":\"after\",\"max_tokens\":3}");
    defer ok.deinit();
    try testing.expectEqual(@as(u16, 200), ok.status);
}

test "metrics show the requests, the tokens and the prefix cache at work" {
    const r = try Rig.create(1, 256);
    defer r.destroy();
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    // A long shared start: the second request finds most of it in the cache. A salt keeps a third apart.
    const system = "You are a tiny model that answers with nothing in particular, whatever the question may be.";
    const first = try call(r.port, "POST", "/v1/chat/completions", try std.fmt.allocPrint(arena, "{{\"messages\":[{{\"role\":\"system\",\"content\":\"{s}\"}},{{\"role\":\"user\",\"content\":\"one\"}}],\"max_tokens\":3,\"temperature\":0}}", .{system}));
    defer first.deinit();
    try waitIdle(r);
    const second = try call(r.port, "POST", "/v1/chat/completions", try std.fmt.allocPrint(arena, "{{\"messages\":[{{\"role\":\"system\",\"content\":\"{s}\"}},{{\"role\":\"user\",\"content\":\"two\"}}],\"max_tokens\":3,\"temperature\":0}}", .{system}));
    defer second.deinit();
    const salted = try call(r.port, "POST", "/v1/chat/completions", try std.fmt.allocPrint(arena, "{{\"messages\":[{{\"role\":\"system\",\"content\":\"{s}\"}},{{\"role\":\"user\",\"content\":\"two\"}}],\"max_tokens\":3,\"temperature\":0,\"cache_salt\":\"other\"}}", .{system}));
    defer salted.deinit();
    try waitIdle(r);
    const m = try call(r.port, "GET", "/metrics", null);
    defer m.deinit();
    try testing.expectEqual(@as(u16, 200), m.status);
    try testing.expect(std.mem.startsWith(u8, m.header("content-type").?, "text/plain"));
    try testing.expectEqual(@as(u64, 3), metric(m.body, "uselessinfer_requests_total"));
    try testing.expectEqual(@as(u64, 0), metric(m.body, "uselessinfer_request_errors_total"));
    try testing.expect(metric(m.body, "uselessinfer_prompt_tokens_total") > 3 * 64);
    try testing.expect(metric(m.body, "uselessinfer_generated_tokens_total") > 0);
    try testing.expectEqual(@as(u64, 3), metric(m.body, "uselessinfer_prefix_cache_lookups_total"));
    // Only the second request found anything: all but the last partial block of the shared start.
    try testing.expectEqual(@as(u64, 1), metric(m.body, "uselessinfer_prefix_cache_hits_total"));
    const hit = metric(m.body, "uselessinfer_prefix_cache_hit_tokens_total");
    try testing.expect(hit >= 64 and hit % 4 == 0);
    try testing.expect(std.mem.find(u8, m.body, "uselessinfer_kv_blocks{group=\"0\",state=\"free\"}") != null);
}

test "a server that drafts answers requests as one that does not, and counts the drafts" {
    const plain = try Rig.create(2, 256);
    defer plain.destroy();
    const drafting = try Rig.createWith(2, 256, .{ .max_draft = 6, .ngram_min = 1 });
    defer drafting.destroy();
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const prompt = "the cat sat on the mat and the cat sat on the mat and the cat sat on the";
    // Completions and chat completions, whole and streamed, greedy and sampled (the seed fixes the text): the same texts and
    // counts, drafts or not.
    const bodies = [_]struct { path: []const u8, body: []const u8 }{
        .{ .path = "/v1/completions", .body = try completionBody(arena, prompt, "\"max_tokens\":40") },
        .{ .path = "/v1/chat/completions", .body = try chatBody(arena, prompt, "\"max_tokens\":30") },
        .{ .path = "/v1/completions", .body = try completionBody(arena, prompt, "\"max_tokens\":30,\"stream\":true") },
        .{ .path = "/v1/completions", .body = try std.fmt.allocPrint(arena, "{{\"prompt\":\"{s}\",\"max_tokens\":30,\"temperature\":0.9,\"seed\":5}}", .{prompt}) },
    };
    for (bodies) |b| {
        const want = try call(plain.port, "POST", b.path, b.body);
        defer want.deinit();
        const got = try call(drafting.port, "POST", b.path, b.body);
        defer got.deinit();
        try testing.expectEqual(@as(u16, 200), got.status);
        if (std.mem.find(u8, b.body, "\"stream\":true") != null) {
            const ws = try readStream(arena, want);
            const gs = try readStream(arena, got);
            try testing.expectEqualStrings(ws.text.items, gs.text.items);
            try testing.expectEqualStrings(ws.finish.?, gs.finish.?);
        } else {
            const wv = (try want.json(arena)).object;
            const gv = (try got.json(arena)).object;
            const wc = wv.get("choices").?.array.items[0];
            const gc = gv.get("choices").?.array.items[0];
            try testing.expectEqualStrings(choiceText(wc), choiceText(gc));
            try testing.expectEqualStrings(wc.object.get("finish_reason").?.string, gc.object.get("finish_reason").?.string);
            try testing.expectEqual(wv.get("usage").?.object.get("completion_tokens").?.integer, gv.get("usage").?.object.get("completion_tokens").?.integer);
        }
    }
    try waitIdle(drafting);
    const m = try call(drafting.port, "GET", "/metrics", null);
    defer m.deinit();
    // The repeated prompt gave the lookup something to guess; each drafted token is counted once, confirmed or not.
    try testing.expect(metric(m.body, "uselessinfer_spec_draft_tokens_total") > 0);
    try testing.expect(metric(m.body, "uselessinfer_spec_steps_total") > 0);
    try testing.expect(metric(m.body, "uselessinfer_spec_accepted_tokens_total") <= metric(m.body, "uselessinfer_spec_draft_tokens_total"));
    const m0 = try call(plain.port, "GET", "/metrics", null);
    defer m0.deinit();
    try testing.expectEqual(@as(u64, 0), metric(m0.body, "uselessinfer_spec_draft_tokens_total")); // off: always zero
}
