//! Chat prompts and the prefix cache on real models (skipped without `USELESSINFER_MODELS`). The token ids of a formatted
//! chat were recorded from `llama-tokenize` on the text that `llama-server /apply-template` renders from the model's own
//! template, so a match is the same prompt as llama.cpp's server would feed the model.
const std = @import("std");
const builtin = @import("builtin");
const lib = @import("uselessinfer");
const harness = @import("engine_harness.zig");
const golden = @import("model_e2e.zig").smollm2;
const Target = @import("target.zig").Target;

const testing = std.testing;
const gpa = testing.allocator;
const chat = lib.tokenizer.chat;
const Tokenizer = lib.tokenizer.Tokenizer;

fn openFile(name: []const u8) !lib.gguf.File {
    const dir = testing.environ.getAlloc(gpa, "USELESSINFER_MODELS") catch return error.SkipZigTest;
    defer gpa.free(dir);
    const path = try std.fs.path.join(gpa, &.{ dir, name });
    defer gpa.free(path);
    return lib.gguf.File.open(gpa, testing.io, path) catch return error.SkipZigTest;
}

/// The ids of `messages` as the server tokenizes them.
fn chatIds(tok: *const Tokenizer, file: *const lib.gguf.File, messages: []const chat.Message, out: *std.ArrayList(u32)) !void {
    const template = chat.detect(file.getString("tokenizer.chat_template"), tok.specialText(tok.bos), tok.specialText(tok.eos));
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(gpa);
    try chat.format(gpa, template, messages, true, &text);
    try tok.encode(gpa, text.items, .{ .add_special = template.kind == .none }, out);
}

test "SmolLM2: a chat is tokenized as llama.cpp's server tokenizes it, default system message included" {
    var file = try openFile(golden.file);
    defer file.close(testing.io);
    var tok = try Tokenizer.init(gpa, &file);
    defer tok.deinit();
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    try chatIds(&tok, &file, &.{.{ .role = .user, .content = "Hi" }}, &ids);
    try testing.expectEqualSlices(u32, &.{
        1, 9690, 198, 2683,  359, 253, 5356, 5646, 11173, 3365, 3511, 308, 34519, 28, 7018, 411, 407, 19712, 8182, 2, 198,
        1, 4093, 198, 26843, 2,   198, 1,    520,  9531,  198,
    }, ids.items);
}

test "OLMoE: a chat is tokenized as llama.cpp's server tokenizes it, BOS from the template" {
    var file = try openFile("olmoe-1b-7b-0924-instruct-q4_0.gguf");
    defer file.close(testing.io);
    var tok = try Tokenizer.init(gpa, &file);
    defer tok.deinit();
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    try chatIds(&tok, &file, &.{ .{ .role = .system, .content = "Be brief." }, .{ .role = .user, .content = "Hi" } }, &ids);
    try testing.expectEqualSlices(u32, &.{
        50279, 29, 93, 10394, 49651, 187, 4678, 4864, 15, 187, 29, 93, 4537, 49651, 187, 12764, 187, 29, 93, 515, 5567, 49651, 187,
    }, ids.items);
}

/// Two requests that continue one long text, then the same after a restart through the files of the SSD tier: with the
/// cache they compute less and say the same.
fn smollm2Shared(t: Target) !void {
    var file = try openFile(golden.file);
    defer file.close(testing.io);
    var tok = try Tokenizer.init(gpa, &file);
    defer tok.deinit();
    const be = try t.open(gpa, 4);
    defer be.deinit();
    var diag: lib.diag.Diag = .{};
    var model = try lib.model.Model.load(gpa, be, &file, &diag);
    defer model.deinit();
    const dec = model.decoder();

    // A document of real text, and three questions after it (the scalar kernels are slow in Debug builds: less of it there).
    const doc_words: usize = if (builtin.mode == .Debug) 40 else 400;
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(gpa);
    const subjects = [_][]const u8{ "the river", "a mountain", "some clouds", "an old road" };
    for (0..doc_words) |i| try text.print(gpa, "{s} {d}, ", .{ subjects[i % subjects.len], i * 7 % 13 });
    var doc: std.ArrayList(u32) = .empty;
    defer doc.deinit(gpa);
    try tok.encode(gpa, text.items, .{}, &doc);
    var prompts: [3][]u32 = undefined;
    for (&prompts, [_][]const u8{ " Question one: where does it flow?", " Question two: what is high?", " Question one: where does it flow?" }) |*p, q| {
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(gpa);
        try ids.appendSlice(gpa, doc.items);
        try tok.encode(gpa, q, .{ .add_special = false }, &ids);
        p.* = try gpa.dupe(u32, ids.items);
    }
    defer for (prompts) |p| gpa.free(p);
    const n_new: u32 = if (builtin.mode == .Debug) 2 else 6;
    var jobs: [3]harness.Job = undefined;
    for (&jobs, prompts) |*j, p| j.* = .{ .prompt = p, .params = .{ .max_tokens = n_new } };
    const max_len: u32 = @intCast(doc.items.len + 64);
    // The GPU sums in an order that depends on how many tokens share a step (the single-stream runner and the engine chunk a
    // prompt of this length differently), and over a thousand tokens that moves the logits by about 1e-3 of the largest
    // (the fixtures' tolerance is for prompts of a dozen tokens). The CPU is bit for bit.
    const tol: f32 = if (t == .cpu) 0 else 5e-3;
    const want = try harness.soloAll(be, dec, &jobs, max_len, .{});
    defer harness.freeTraces(want);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const ssd = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/ssd", .{tmp.sub_path});
    defer gpa.free(ssd);
    const opts: lib.engine.Options = .{
        .max_num_seqs = 1,
        .max_num_batched_tokens = 128,
        .max_model_len = max_len,
        .io = testing.io,
        .kv = .{ .block_size = 16, .prefix_cache = true, .tier = .{ .ssd_dir = ssd }, .budget = .{ .n_blocks = (max_len + 15) / 16 * 4 } },
    };
    // First process: the three requests one after the other; the second and the third find the document.
    {
        const run = try harness.runEngine(be, dec, &jobs, opts, &.{});
        defer run.deinit();
        try harness.expectTraces(want, run.traces, dec.w.n_vocab, tol);
        const doc_tokens = doc.items.len / 16 * 16;
        try testing.expect(run.stats.prefix_hit_tokens >= 2 * doc_tokens);
        try testing.expectEqual(@as(u64, 2), run.stats.prefix_hits); // the first request found nothing
    }
    // Second process: nothing in the pool, everything of the document in the files.
    {
        const run = try harness.runEngine(be, dec, jobs[0..1], opts, &.{});
        defer run.deinit();
        try harness.expectTraces(want[0..1], run.traces, dec.w.n_vocab, tol);
        try testing.expect(run.stats.prefix_hit_tokens >= doc.items.len / 16 * 16);
        try testing.expect(run.tier.?.ssd_hits >= doc.items.len / 16);
        try testing.expectEqual(@as(u64, 0), run.tier.?.rejected);
    }
}

test "SmolLM2: requests sharing a long text compute it once, and again after a restart, saying what they say alone" {
    try smollm2Shared(.cpu);
}

test "SmolLM2: requests sharing a long text compute it once, and again after a restart, saying what they say alone (GPU)" {
    try smollm2Shared(.metal);
}

/// Speculative decoding on the real model (the lookup alone, nothing scripted): prompts that repeat themselves, greedy and
/// sampled, against the single-stream runner: the same tokens and, on the CPU, the same logits bit for bit.
fn smollm2Speculation(t: Target) !void {
    var file = try openFile(golden.file);
    defer file.close(testing.io);
    const be = try t.open(gpa, 4);
    defer be.deinit();
    var diag: lib.diag.Diag = .{};
    var model = try lib.model.Model.load(gpa, be, &file, &diag);
    defer model.deinit();
    const dec = model.decoder();
    const n_new: u32 = if (t == .cpu and builtin.mode == .Debug) 6 else 24;
    const repeated = golden.prompt ++ golden.prompt ++ golden.prompt;
    const jobs = [_]harness.Job{
        .{ .prompt = &repeated, .params = .{ .max_tokens = n_new } },
        .{ .prompt = &golden.prompt, .params = .{ .max_tokens = n_new, .sampling = harness.everyStage(3) } },
        .{ .prompt = &.{ 4649, 314, 504, 3575, 282, 4649, 314, 504, 3575 }, .params = .{ .max_tokens = n_new } },
    };
    const max_len = 96;
    const tol: f32 = if (t == .cpu) 0 else 5e-3;
    const want = try harness.soloAll(be, dec, &jobs, max_len, .{});
    defer harness.freeTraces(want);
    const run = try harness.runEngine(be, dec, &jobs, .{
        .max_num_seqs = 3,
        .max_num_batched_tokens = 32,
        .max_model_len = max_len,
        .kv = .{ .block_size = 8, .budget = .{ .bytes = 1 << 30 } },
        .spec = .{ .max_draft = 6 },
    }, &.{});
    defer run.deinit();
    try harness.expectTraces(want, run.traces, dec.w.n_vocab, tol);
    try testing.expect(run.stats.draft_tokens > 0); // the repetitions gave the lookup something to guess
}

test "SmolLM2: speculative decoding by prompt lookup gives what each request gives alone" {
    try smollm2Speculation(.cpu);
}

test "SmolLM2: speculative decoding by prompt lookup gives what each request gives alone (GPU)" {
    try smollm2Speculation(.metal);
}
