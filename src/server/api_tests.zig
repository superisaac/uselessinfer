//! Tests of the wire format: what requests are accepted and refused, and the JSON of answers, errors and streamed chunks.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const api = @import("api.zig");
const lib_chat = @import("../tokenizer/chat.zig");

const Value = std.json.Value;
const ApiError = api.ApiError;
const Endpoint = api.Endpoint;
const Request = api.Request;
const Reply = api.Reply;
const TokenInfo = api.TokenInfo;
const parse = api.parse;
const writeError = api.writeError;
const writeModels = api.writeModels;

const testing = std.testing;

fn parseOk(endpoint: Endpoint, body: []const u8, arena: *std.heap.ArenaAllocator) !Request {
    var err: ApiError = .{};
    return parse(arena.allocator(), endpoint, body, &err) catch |e| {
        std.debug.print("unexpected error: {s} ({?s})\n", .{ err.message, err.param });
        return e;
    };
}

fn parseFails(endpoint: Endpoint, body: []const u8, param: ?[]const u8) !void {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var err: ApiError = .{};
    try testing.expectError(error.BadRequest, parse(arena.allocator(), endpoint, body, &err));
    try testing.expect(err.message.len > 0);
    if (param) |want| try testing.expectEqualStrings(want, err.param.?);
}

test "a chat request: messages, sampling, stops, streaming and logprobs" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const r = try parseOk(.chat,
        \\{"model":"m","messages":[{"role":"system","content":"Be brief."},{"role":"user","content":[{"type":"text","text":"Hi "},{"type":"text","text":"there"}]},
        \\{"role":"assistant","content":null}],"max_tokens":50,"temperature":0.5,"top_p":0.9,"top_k":40,"seed":7,"stop":["END","\n\n"],
        \\"stream":true,"stream_options":{"include_usage":true},"logprobs":true,"top_logprobs":3,"cache_salt":"t1","presence_penalty":0.5,"user":"x","logit_bias":{}}
    , &arena);
    try testing.expectEqualStrings("m", r.model.?);
    try testing.expectEqual(@as(usize, 3), r.messages.len);
    try testing.expectEqual(lib_chat.Role.system, r.messages[0].role);
    try testing.expectEqualStrings("Hi there", r.messages[1].content);
    try testing.expectEqualStrings("", r.messages[2].content);
    try testing.expectEqual(@as(?u32, 50), r.max_tokens);
    try testing.expectEqual(@as(f32, 0.5), r.sampling.temp);
    try testing.expectEqual(@as(f32, 0.9), r.sampling.top_p);
    try testing.expectEqual(@as(u32, 40), r.sampling.top_k);
    try testing.expect(r.has_seed and r.sampling.seed == 7);
    try testing.expectEqual(@as(usize, 2), r.stops.len);
    try testing.expectEqualStrings("\n\n", r.stops[1]);
    try testing.expect(r.stream and r.include_usage);
    try testing.expectEqual(@as(?u8, 3), r.logprobs);
    try testing.expectEqualStrings("t1", r.cache_salt);
    try testing.expectEqual(@as(f32, 0.5), r.sampling.presence_penalty);
}

test "a completions request: a text or token ids, echo and logprobs as a count" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const text = try parseOk(.completions, "{\"prompt\":\"Once upon\",\"max_tokens\":5,\"echo\":true,\"logprobs\":2,\"stop\":\".\"}", &arena);
    try testing.expectEqualStrings("Once upon", text.prompt_text.?);
    try testing.expect(text.echo and text.logprobs == 2 and text.stops.len == 1);
    try testing.expectEqual(@as(f32, 1), text.sampling.temp); // OpenAI's default
    const ids = try parseOk(.completions, "{\"prompt\":[1,2,3]}", &arena);
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3 }, ids.prompt_ids.?);
    try testing.expect(ids.max_tokens == null and !ids.has_seed);
    const one = try parseOk(.completions, "{\"prompt\":[\"only\"]}", &arena);
    try testing.expectEqualStrings("only", one.prompt_text.?);
}

test "requests that cannot be honored are refused, naming the parameter" {
    try parseFails(.chat, "not json", null);
    try parseFails(.chat, "[1]", null);
    try parseFails(.chat, "{}", "messages");
    try parseFails(.chat, "{\"messages\":[]}", "messages");
    try parseFails(.chat, "{\"messages\":[{\"role\":\"tool\",\"content\":\"x\"}]}", "messages");
    try parseFails(.chat, "{\"messages\":[{\"role\":\"user\"}]}", "messages");
    try parseFails(.chat, "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\"}]}]}", "messages");
    const ok = "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]";
    try parseFails(.chat, "{" ++ ok ++ ",\"n\":2}", "n");
    try parseFails(.chat, "{" ++ ok ++ ",\"max_tokens\":0}", "max_tokens");
    try parseFails(.chat, "{" ++ ok ++ ",\"max_tokens\":1.5}", "max_tokens");
    try parseFails(.chat, "{" ++ ok ++ ",\"temperature\":\"hot\"}", "temperature");
    try parseFails(.chat, "{" ++ ok ++ ",\"temperature\":-1}", "temperature");
    try parseFails(.chat, "{" ++ ok ++ ",\"top_p\":0}", "temperature");
    try parseFails(.chat, "{" ++ ok ++ ",\"stop\":[\"a\",\"b\",\"c\",\"d\",\"e\"]}", "stop");
    try parseFails(.chat, "{" ++ ok ++ ",\"stop\":\"\"}", "stop");
    try parseFails(.chat, "{" ++ ok ++ ",\"stream\":\"yes\"}", "stream");
    try parseFails(.chat, "{" ++ ok ++ ",\"logprobs\":true,\"top_logprobs\":21}", "top_logprobs");
    try parseFails(.chat, "{" ++ ok ++ ",\"tools\":[{\"type\":\"function\"}]}", "tools");
    try parseFails(.chat, "{" ++ ok ++ ",\"response_format\":{\"type\":\"json_object\"}}", "response_format");
    try parseFails(.completions, "{}", "prompt");
    try parseFails(.completions, "{\"prompt\":[\"a\",\"b\"]}", "prompt");
    try parseFails(.completions, "{\"prompt\":5}", "prompt");
    // Harmless extras and explicit nulls are fine.
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    _ = try parseOk(.chat, "{" ++ ok ++ ",\"tools\":[],\"tool_choice\":\"none\",\"max_tokens\":null,\"stop\":null,\"response_format\":{\"type\":\"text\"},\"n\":1}", &arena);
}

const FakeDetok = struct {
    fn bytes(_: *const anyopaque, gpa: Allocator, id: u32, out: *std.ArrayList(u8)) void {
        out.appendSlice(gpa, switch (id) {
            1 => "Hel",
            2 => "lo",
            3 => "\xE4\xBD", // half of a character: invalid on its own
            else => "?",
        }) catch unreachable;
    }
};

fn reply(endpoint: Endpoint) Reply {
    return .{ .gpa = testing.allocator, .endpoint = endpoint, .id = "chatcmpl-1", .model = "m", .created = 1700000000, .detok = .{ .ctx = undefined, .bytes = FakeDetok.bytes } };
}

fn expectJson(want: []const u8, got: []const u8) !void {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = try std.json.parseFromSliceLeaky(Value, arena.allocator(), want, .{});
    const b = std.json.parseFromSliceLeaky(Value, arena.allocator(), got, .{}) catch |e| {
        std.debug.print("not JSON: {s}\n", .{got});
        return e;
    };
    var wa: Io.Writer.Allocating = .init(testing.allocator);
    defer wa.deinit();
    var wb: Io.Writer.Allocating = .init(testing.allocator);
    defer wb.deinit();
    try std.json.Stringify.value(a, .{}, &wa.writer);
    try std.json.Stringify.value(b, .{}, &wb.writer);
    try testing.expectEqualStrings(wa.written(), wb.written());
}

test "answers have the shape of OpenAI's" {
    var out: Io.Writer.Allocating = .init(testing.allocator);
    defer out.deinit();
    const chat = reply(.chat);
    try chat.whole(&out.writer, "Hello \"you\"", "stop", .{ .prompt_tokens = 4, .completion_tokens = 3 }, &.{});
    try expectJson(
        \\{"id":"chatcmpl-1","object":"chat.completion","created":1700000000,"model":"m","choices":[{"index":0,
        \\"message":{"role":"assistant","content":"Hello \"you\""},"logprobs":null,"finish_reason":"stop"}],
        \\"usage":{"prompt_tokens":4,"completion_tokens":3,"total_tokens":7}}
    , out.written());

    out.clearRetainingCapacity();
    try chat.chunk(&out.writer, "", true, null, &.{}, 0);
    try expectJson(
        \\{"id":"chatcmpl-1","object":"chat.completion.chunk","created":1700000000,"model":"m","choices":[{"index":0,
        \\"delta":{"role":"assistant","content":""},"logprobs":null,"finish_reason":null}]}
    , out.written());
    out.clearRetainingCapacity();
    try chat.chunk(&out.writer, "Hel", false, null, &.{}, 0);
    try expectJson(
        \\{"id":"chatcmpl-1","object":"chat.completion.chunk","created":1700000000,"model":"m","choices":[{"index":0,
        \\"delta":{"content":"Hel"},"logprobs":null,"finish_reason":null}]}
    , out.written());
    out.clearRetainingCapacity();
    try chat.chunk(&out.writer, "", false, "length", &.{}, 0);
    try expectJson(
        \\{"id":"chatcmpl-1","object":"chat.completion.chunk","created":1700000000,"model":"m","choices":[{"index":0,
        \\"delta":{},"logprobs":null,"finish_reason":"length"}]}
    , out.written());
    out.clearRetainingCapacity();
    try chat.usageChunk(&out.writer, .{ .prompt_tokens = 1, .completion_tokens = 2 });
    try expectJson(
        \\{"id":"chatcmpl-1","object":"chat.completion.chunk","created":1700000000,"model":"m","choices":[],
        \\"usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3}}
    , out.written());

    out.clearRetainingCapacity();
    const comp = reply(.completions);
    try comp.whole(&out.writer, "Hello", "length", .{ .prompt_tokens = 2, .completion_tokens = 5 }, &.{});
    try expectJson(
        \\{"id":"chatcmpl-1","object":"text_completion","created":1700000000,"model":"m","choices":[{"index":0,"text":"Hello",
        \\"logprobs":null,"finish_reason":"length"}],"usage":{"prompt_tokens":2,"completion_tokens":5,"total_tokens":7}}
    , out.written());
}

test "text that is not valid UTF-8 is cleaned, and logprobs come out in both layouts" {
    var info: TokenInfo = .{ .id = 3, .logprob = -0.5, .n_top = 2, .top = undefined };
    info.top[0] = .{ .token = 3, .logprob = -0.5 };
    info.top[1] = .{ .token = 1, .logprob = -std.math.inf(f32) };
    var out: Io.Writer.Allocating = .init(testing.allocator);
    defer out.deinit();
    const chat = reply(.chat);
    try chat.whole(&out.writer, "a\xE4\xBDb", "stop", .{ .prompt_tokens = 1, .completion_tokens = 1 }, &.{info});
    try expectJson(
        \\{"id":"chatcmpl-1","object":"chat.completion","created":1700000000,"model":"m","choices":[{"index":0,
        \\"message":{"role":"assistant","content":"a\ufffd\ufffdb"},"logprobs":{"content":[{"token":"\ufffd\ufffd","logprob":-0.5,"bytes":[228,189],
        \\"top_logprobs":[{"token":"\ufffd\ufffd","logprob":-0.5,"bytes":[228,189]},{"token":"Hel","logprob":-9999,"bytes":[72,101,108]}]}],"refusal":null},
        \\"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}
    , out.written());
    out.clearRetainingCapacity();
    const comp = reply(.completions);
    var second = info;
    second.id = 2;
    try comp.chunk(&out.writer, "lo", false, null, &.{second}, 3);
    try expectJson(
        \\{"id":"chatcmpl-1","object":"text_completion","created":1700000000,"model":"m","choices":[{"index":0,"text":"lo",
        \\"logprobs":{"tokens":["lo"],"token_logprobs":[-0.5],"top_logprobs":[{"\ufffd\ufffd":-0.5,"Hel":-9999}],"text_offset":[3]},"finish_reason":null}]}
    , out.written());
}

test "errors and the model list" {
    var out: Io.Writer.Allocating = .init(testing.allocator);
    defer out.deinit();
    try writeError(&out.writer, .{ .message = "nope \"x\"", .param = "stop" });
    try expectJson("{\"error\":{\"message\":\"nope \\\"x\\\"\",\"type\":\"invalid_request_error\",\"param\":\"stop\",\"code\":null}}", out.written());
    out.clearRetainingCapacity();
    try writeModels(&out.writer, "smol", 5);
    try expectJson("{\"object\":\"list\",\"data\":[{\"id\":\"smol\",\"object\":\"model\",\"created\":5,\"owned_by\":\"uselessinfer\"}]}", out.written());
}
