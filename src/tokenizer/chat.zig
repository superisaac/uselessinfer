//! Chat prompt formatting. Only ChatML is built in; a template is recognised from the text of the model's
//! `tokenizer.chat_template` instead of by running its Jinja program.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Role = enum { system, user, assistant };

pub const Message = struct { role: Role, content: []const u8 };

pub const Template = enum {
    /// `<|im_start|>{role}\n{content}<|im_end|>\n` per message (Qwen, SmolLM2, OLMoE-instruct, ...).
    chatml,
    /// The contents back to back, for base models.
    none,
};

/// Pick the template for a GGUF `tokenizer.chat_template` value (null when the key is missing).
pub fn detect(chat_template: ?[]const u8) Template {
    const t = chat_template orelse return .none;
    return if (std.mem.find(u8, t, "<|im_start|>") != null) .chatml else .none;
}

/// Append the prompt for `messages` to `out`; with `add_generation_prompt` it ends where the assistant
/// is expected to start writing.
pub fn format(gpa: Allocator, t: Template, messages: []const Message, add_generation_prompt: bool, out: *std.ArrayList(u8)) Allocator.Error!void {
    switch (t) {
        .none => for (messages) |m| try out.appendSlice(gpa, m.content),
        .chatml => {
            for (messages) |m| {
                try out.appendSlice(gpa, "<|im_start|>");
                try out.appendSlice(gpa, @tagName(m.role));
                try out.append(gpa, '\n');
                try out.appendSlice(gpa, m.content);
                try out.appendSlice(gpa, "<|im_end|>\n");
            }
            if (add_generation_prompt) try out.appendSlice(gpa, "<|im_start|>assistant\n");
        },
    }
}

const testing = std.testing;

fn expectFormat(t: Template, messages: []const Message, generation: bool, want: []const u8) !void {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(testing.allocator);
    try format(testing.allocator, t, messages, generation, &out);
    try testing.expectEqualStrings(want, out.items);
}

test "detect looks for the ChatML markers" {
    try testing.expectEqual(Template.chatml, detect("{% for m in messages %}<|im_start|>{{ m.role }}"));
    try testing.expectEqual(Template.none, detect("[INST] {{ prompt }} [/INST]"));
    try testing.expectEqual(Template.none, detect(null));
    try testing.expectEqual(Template.none, detect(""));
}

test "chatml formatting" {
    const msgs = [_]Message{
        .{ .role = .system, .content = "Be brief." },
        .{ .role = .user, .content = "Hi" },
        .{ .role = .assistant, .content = "Hello!" },
        .{ .role = .user, .content = "Bye\nnow" },
    };
    const history = "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n" ++
        "<|im_start|>assistant\nHello!<|im_end|>\n<|im_start|>user\nBye\nnow<|im_end|>\n";
    try expectFormat(.chatml, &msgs, false, history);
    try expectFormat(.chatml, &msgs, true, history ++ "<|im_start|>assistant\n");
    try expectFormat(.chatml, &.{}, true, "<|im_start|>assistant\n");
    try expectFormat(.chatml, &.{}, false, "");
}

test "the none template concatenates contents" {
    const msgs = [_]Message{ .{ .role = .user, .content = "Once upon" }, .{ .role = .user, .content = " a time" } };
    try expectFormat(.none, &msgs, true, "Once upon a time");
    try expectFormat(.none, &.{}, true, "");
}
