//! Chat prompt formatting. A template is recognised from the text of the model's `tokenizer.chat_template` instead of by
//! running its Jinja program, as llama.cpp does for the formats it knows: ChatML (Qwen, SmolLM2), the OLMo format (OLMoE
//! instruct) and Llama 3's. The output matches what llama.cpp renders from the same template (`llama-server
//! /apply-template`), which the tests record. Mistral's `[INST]` formats are not here: they come with SentencePiece
//! vocabularies, which the tokenizer does not support yet.
//!
//! A prompt formatted here already holds the BOS text where the template puts it, so it is to be tokenized without the
//! tokenizer's own BOS (`EncodeOptions.add_special = false`) and with special tokens parsed.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Role = enum { system, user, assistant };

pub const Message = struct { role: Role, content: []const u8 };

pub const Kind = enum {
    /// `<|im_start|>{role}\n{content}<|im_end|>\n` per message (Qwen, SmolLM2, ...).
    chatml,
    /// `<|system|>\n{content}\n`, `<|user|>\n{content}\n`, `<|assistant|>\n{content}{eos}\n`, after the BOS (OLMoE instruct).
    olmo,
    /// `<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>` per message, after the BOS (Llama 3).
    llama3,
    /// The contents back to back, for base models.
    none,
};

pub const Template = struct {
    kind: Kind,
    /// The system message the template puts first when the conversation has none (SmolLM2 does); a slice of the template.
    default_system: ?[]const u8 = null,
    /// The texts of the BOS and EOS tokens that a template writes out (empty when the model has none).
    bos: []const u8 = "",
    eos: []const u8 = "",
};

/// Pick the template for a GGUF `tokenizer.chat_template` value (null when the key is missing); `bos` and `eos` are the
/// texts of the model's BOS and EOS tokens.
pub fn detect(chat_template: ?[]const u8, bos: []const u8, eos: []const u8) Template {
    const t = chat_template orelse return .{ .kind = .none };
    const has = struct {
        fn in(text: []const u8, needle: []const u8) bool {
            return std.mem.find(u8, text, needle) != null;
        }
    }.in;
    if (has(t, "<|im_start|>")) return .{ .kind = .chatml, .default_system = defaultSystem(t) };
    if (has(t, "<|start_header_id|>")) return .{ .kind = .llama3, .bos = bos };
    if (has(t, "<|system|>") and has(t, "<|user|>") and has(t, "<|assistant|>")) return .{ .kind = .olmo, .bos = bos, .eos = eos };
    return .{ .kind = .none };
}

/// The text of a system message written out in a ChatML template, which it adds when the conversation has none.
fn defaultSystem(t: []const u8) ?[]const u8 {
    const marker = "<|im_start|>system";
    var from: usize = 0;
    while (std.mem.findPos(u8, t, from, marker)) |at| {
        var i = at + marker.len;
        // The newline after the role: a real one, or the two characters of an escape.
        if (i < t.len and t[i] == '\n') {
            i += 1;
        } else if (i + 1 < t.len and t[i] == '\\' and t[i + 1] == 'n') {
            i += 2;
        } else {
            from = i;
            continue;
        }
        const end = std.mem.findPos(u8, t, i, "<|im_end|>") orelse return null;
        const text = t[i..end];
        // Text with template syntax or escapes in it is not a plain message.
        if (text.len > 0 and std.mem.findAny(u8, text, "{}\\") == null) return text;
        from = end;
    }
    return null;
}

/// Append the prompt for `messages` to `out`. With `add_generation_prompt` it ends where the assistant starts writing.
/// Without it, a conversation that ends with an assistant message leaves that message open, so that the model continues it.
pub fn format(gpa: Allocator, t: Template, messages: []const Message, add_generation_prompt: bool, out: *std.ArrayList(u8)) Allocator.Error!void {
    const open_last = !add_generation_prompt and messages.len > 0 and messages[messages.len - 1].role == .assistant;
    switch (t.kind) {
        .none => for (messages) |m| try out.appendSlice(gpa, m.content),
        .chatml => {
            if (t.default_system) |system| if (messages.len > 0 and messages[0].role != .system) {
                try out.appendSlice(gpa, "<|im_start|>system\n");
                try out.appendSlice(gpa, system);
                try out.appendSlice(gpa, "<|im_end|>\n");
            };
            for (messages, 0..) |m, i| {
                try out.appendSlice(gpa, "<|im_start|>");
                try out.appendSlice(gpa, @tagName(m.role));
                try out.append(gpa, '\n');
                try out.appendSlice(gpa, m.content);
                if (!(open_last and i == messages.len - 1)) try out.appendSlice(gpa, "<|im_end|>\n");
            }
            if (add_generation_prompt) try out.appendSlice(gpa, "<|im_start|>assistant\n");
        },
        .olmo => {
            try out.appendSlice(gpa, t.bos);
            for (messages, 0..) |m, i| {
                try out.appendSlice(gpa, "<|");
                try out.appendSlice(gpa, @tagName(m.role));
                try out.appendSlice(gpa, "|>\n");
                try out.appendSlice(gpa, m.content);
                if (m.role != .assistant) {
                    try out.append(gpa, '\n');
                } else if (!(open_last and i == messages.len - 1)) {
                    try out.appendSlice(gpa, t.eos);
                    try out.append(gpa, '\n');
                }
            }
            if (add_generation_prompt and messages.len > 0) try out.appendSlice(gpa, "<|assistant|>\n");
        },
        .llama3 => {
            try out.appendSlice(gpa, t.bos);
            for (messages, 0..) |m, i| {
                try out.appendSlice(gpa, "<|start_header_id|>");
                try out.appendSlice(gpa, @tagName(m.role));
                try out.appendSlice(gpa, "<|end_header_id|>\n\n");
                try out.appendSlice(gpa, std.mem.trim(u8, m.content, " \t\r\n\x0b\x0c"));
                if (!(open_last and i == messages.len - 1)) try out.appendSlice(gpa, "<|eot_id|>");
            }
            if (add_generation_prompt) try out.appendSlice(gpa, "<|start_header_id|>assistant<|end_header_id|>\n\n");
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

/// The templates of the models used for the tests, as stored in their GGUF files.
const smollm2 = "{% for message in messages %}{% if loop.first and messages[0]['role'] != 'system' %}{{ '<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n' }}{% endif %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}";
const olmoe = "{{ bos_token }}{% for message in messages %}\n{% if message['role'] == 'system' %}\n{{ '<|system|>\n' + message['content'] }}\n{% elif message['role'] == 'user' %}\n{{ '<|user|>\n' + message['content'] }}\n{% elif message['role'] == 'assistant' %}\n{{ '<|assistant|>\n'  + message['content'] + eos_token }}\n{% endif %}\n{% if loop.last and add_generation_prompt %}\n{{ '<|assistant|>' }}\n{% endif %}\n{% endfor %}";
const qwen_plain = "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}";
const llama3_template = "{% set loop_messages = messages %}{% for message in loop_messages %}{% set content = '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n'+ message['content'] | trim + '<|eot_id|>' %}{% if loop.index0 == 0 %}{% set content = bos_token + content %}{% endif %}{{ content }}{% endfor %}{% if add_generation_prompt %}{{ '<|start_header_id|>assistant<|end_header_id|>\n\n' }}{% endif %}";

test "detect recognises the formats by their markers" {
    try testing.expectEqual(Kind.chatml, detect(smollm2, "", "").kind);
    try testing.expectEqual(Kind.chatml, detect(qwen_plain, "", "").kind);
    try testing.expectEqual(Kind.olmo, detect(olmoe, "<|endoftext|>", "<|endoftext|>").kind);
    try testing.expectEqual(Kind.llama3, detect(llama3_template, "<|begin_of_text|>", "").kind);
    try testing.expectEqual(Kind.none, detect("[INST] {{ prompt }} [/INST]", "", "").kind);
    try testing.expectEqual(Kind.none, detect(null, "", "").kind);
    try testing.expectEqual(Kind.none, detect("", "", "").kind);
    // SmolLM2 writes a default system message in its template; plain ChatML does not.
    try testing.expectEqualStrings("You are a helpful AI assistant named SmolLM, trained by Hugging Face", detect(smollm2, "", "").default_system.?);
    try testing.expect(detect(qwen_plain, "", "").default_system == null);
    // The escaped form of the newline works too, and so does a template with a system message that has syntax in it.
    try testing.expectEqualStrings("Be nice.", detect("{{ '<|im_start|>system\\nBe nice.<|im_end|>' }}<|im_start|>", "", "").default_system.?);
    try testing.expect(detect("<|im_start|>system\n{{ x }}<|im_end|>", "", "").default_system == null);
    try testing.expect(detect("<|im_start|>system<|im_end|>", "", "").default_system == null);
}

test "chatml formatting, with and without a default system message" {
    const msgs = [_]Message{
        .{ .role = .system, .content = "Be brief." },
        .{ .role = .user, .content = "Hi" },
        .{ .role = .assistant, .content = "Hello!" },
        .{ .role = .user, .content = "Bye\nnow" },
    };
    const plain = detect(qwen_plain, "", "");
    const history = "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n" ++
        "<|im_start|>assistant\nHello!<|im_end|>\n<|im_start|>user\nBye\nnow<|im_end|>\n";
    try expectFormat(plain, &msgs, false, history);
    try expectFormat(plain, &msgs, true, history ++ "<|im_start|>assistant\n");
    try expectFormat(plain, &.{}, true, "<|im_start|>assistant\n");
    try expectFormat(plain, &.{}, false, "");
    // SmolLM2: llama.cpp renders these strings from its template. The default system message goes in front of a
    // conversation that does not start with one, and only then.
    const smol = detect(smollm2, "", "");
    const default = "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n";
    try expectFormat(smol, &.{.{ .role = .user, .content = "Hi" }}, true, default ++ "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n");
    try expectFormat(smol, &msgs, true, history ++ "<|im_start|>assistant\n");
    try expectFormat(smol, &.{.{ .role = .user, .content = "Hi" }}, false, default ++ "<|im_start|>user\nHi<|im_end|>\n");
    try expectFormat(smol, &.{}, true, "<|im_start|>assistant\n");
    // A last assistant message with no generation prompt stays open.
    try expectFormat(plain, msgs[0..3], false, "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello!");
}

test "the OLMo format matches llama.cpp's rendering of the OLMoE template" {
    const t = detect(olmoe, "<|endoftext|>", "<|endoftext|>");
    try expectFormat(t, &.{ .{ .role = .system, .content = "Be brief." }, .{ .role = .user, .content = "Hi" } }, true, "<|endoftext|><|system|>\nBe brief.\n<|user|>\nHi\n<|assistant|>\n");
    try expectFormat(t, &.{
        .{ .role = .user, .content = "Hi" },
        .{ .role = .assistant, .content = "Hello!" },
        .{ .role = .user, .content = "Bye" },
    }, true, "<|endoftext|><|user|>\nHi\n<|assistant|>\nHello!<|endoftext|>\n<|user|>\nBye\n<|assistant|>\n");
    try expectFormat(t, &.{ .{ .role = .user, .content = "Hi" }, .{ .role = .assistant, .content = "Hello!" } }, false, "<|endoftext|><|user|>\nHi\n<|assistant|>\nHello!");
    try expectFormat(t, &.{.{ .role = .user, .content = "Hi" }}, false, "<|endoftext|><|user|>\nHi\n");
    try expectFormat(t, &.{ .{ .role = .user, .content = "Hi" }, .{ .role = .assistant, .content = "Hello!" }, .{ .role = .user, .content = "Bye" } }, false, "<|endoftext|><|user|>\nHi\n<|assistant|>\nHello!<|endoftext|>\n<|user|>\nBye\n");
}

test "the Llama 3 format matches llama.cpp's rendering of its template" {
    const t = detect(llama3_template, "<|begin_of_text|>", "<|eot_id|>");
    try expectFormat(t, &.{
        .{ .role = .system, .content = "Be brief." },
        .{ .role = .user, .content = "  Hi  " }, // the template trims the content
        .{ .role = .assistant, .content = "Hello!" },
        .{ .role = .user, .content = "Bye" },
    }, true, "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nBe brief.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>" ++
        "<|start_header_id|>assistant<|end_header_id|>\n\nHello!<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nBye<|eot_id|>" ++
        "<|start_header_id|>assistant<|end_header_id|>\n\n");
    try expectFormat(t, &.{ .{ .role = .user, .content = "Hi" }, .{ .role = .assistant, .content = "Hel" } }, false, "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\nHel");
}

test "the none template concatenates contents" {
    const msgs = [_]Message{ .{ .role = .user, .content = "Once upon" }, .{ .role = .user, .content = " a time" } };
    try expectFormat(.{ .kind = .none }, &msgs, true, "Once upon a time");
    try expectFormat(.{ .kind = .none }, &.{}, true, "");
}
