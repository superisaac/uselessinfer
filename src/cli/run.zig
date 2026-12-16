//! The `run` command: load a model and generate text from a prompt.
const std = @import("std");
const lib = @import("uselessinfer");
const args_util = @import("args.zig");

const Args = args_util.Args;
const fail = args_util.fail;
const Tokenizer = lib.tokenizer.Tokenizer;

pub const usage =
    \\Usage: uselessinfer run -m <model.gguf> [options]
    \\
    \\  -m, --model <path>       GGUF model (required)
    \\  -p, --prompt <text>      prompt text
    \\  -n, --n-predict <n>      tokens to generate (default 128)
    \\  -c, --ctx-size <n>       context size (default: the model's, at most 4096)
    \\  -b, --batch-size <n>     prompt tokens evaluated per step (default 512)
    \\  -t, --threads <n>        threads (default: the performance cores of this machine)
    \\      --simd <on|off>      vector kernels (default on)
    \\      --temp <t>           sampling temperature; 0 is greedy (default 0.8)
    \\      --top-k <k>          keep the k likeliest tokens; 0 disables (default 40)
    \\      --top-p <p>          nucleus sampling threshold; 1 disables (default 0.95)
    \\      --seed <n>           random seed (default: random)
    \\      --chat               wrap the prompt as a user message in ChatML (the only chat format built in)
    \\      --system <text>      system message for --chat
    \\      --no-echo            do not print the prompt before the generated text
    \\      --prompt-ids <a,b,c> debug: use these token ids as the prompt and print token ids
    \\      --logits-stats       debug: print the first, last and summed logits of the prompt
    \\      --logits-at <ids>    debug: print the logits of these token ids (comma separated)
    \\  -h, --help               show this help
    \\
;

const Options = struct {
    model: ?[]const u8 = null,
    prompt: ?[]const u8 = null,
    prompt_ids: ?[]const u8 = null,
    n_predict: u32 = 128,
    n_ctx: u32 = 0,
    batch: u32 = 512,
    threads: u32 = 0,
    simd: bool = true,
    temp: f32 = 0.8,
    top_k: u32 = 40,
    top_p: f32 = 0.95,
    seed: ?u64 = null,
    chat: bool = false,
    system: ?[]const u8 = null,
    echo: bool = true,
    logits_stats: bool = false,
    logits_at: ?[]const u8 = null,
};

fn parse(argv: []const [:0]const u8, out: *std.Io.Writer) !Options {
    var o: Options = .{};
    var a: Args = .{ .items = argv };
    while (a.next()) |arg| {
        if (args_util.is(arg, "-h", "--help")) {
            try out.writeAll(usage);
            return error.HelpShown;
        } else if (args_util.is(arg, "-m", "--model")) {
            o.model = a.value(arg);
        } else if (args_util.is(arg, "-p", "--prompt")) {
            o.prompt = a.value(arg);
        } else if (args_util.is(arg, "", "--prompt-ids")) {
            o.prompt_ids = a.value(arg);
        } else if (args_util.is(arg, "-n", "--n-predict")) {
            o.n_predict = a.int(u32, arg);
        } else if (args_util.is(arg, "-c", "--ctx-size")) {
            o.n_ctx = a.int(u32, arg);
        } else if (args_util.is(arg, "-b", "--batch-size")) {
            o.batch = a.int(u32, arg);
        } else if (args_util.is(arg, "-t", "--threads")) {
            o.threads = a.int(u32, arg);
        } else if (args_util.is(arg, "", "--simd")) {
            o.simd = a.onOff(arg);
        } else if (args_util.is(arg, "", "--temp")) {
            o.temp = a.float(arg);
        } else if (args_util.is(arg, "", "--top-k")) {
            o.top_k = a.int(u32, arg);
        } else if (args_util.is(arg, "", "--top-p")) {
            o.top_p = a.float(arg);
        } else if (args_util.is(arg, "", "--seed")) {
            o.seed = a.int(u64, arg);
        } else if (args_util.is(arg, "", "--chat")) {
            o.chat = true;
        } else if (args_util.is(arg, "", "--system")) {
            o.system = a.value(arg);
        } else if (args_util.is(arg, "", "--no-echo")) {
            o.echo = false;
        } else if (args_util.is(arg, "", "--logits-stats")) {
            o.logits_stats = true;
        } else if (args_util.is(arg, "", "--logits-at")) {
            o.logits_at = a.value(arg);
        } else {
            fail("run: unknown option '{s}' (try run --help)", .{arg});
        }
    }
    if (o.model == null) fail("run: -m <model.gguf> is required", .{});
    if (o.prompt == null and o.prompt_ids == null) fail("run: give a prompt with -p or --prompt-ids", .{});
    if (o.prompt != null and o.prompt_ids != null) fail("run: use either -p or --prompt-ids, not both", .{});
    if ((o.chat or o.system != null) and o.prompt == null) fail("run: --chat and --system need a text prompt (-p)", .{});
    if (o.system != null and !o.chat) fail("run: --system only applies with --chat", .{});
    return o;
}

pub fn main(init: std.process.Init, out: *std.Io.Writer, argv: []const [:0]const u8) !void {
    const o = parse(argv, out) catch |err| switch (err) {
        error.HelpShown => return,
        else => return err,
    };
    const gpa = init.gpa;
    const io = init.io;
    const path = o.model.?;

    var file = lib.gguf.File.open(gpa, io, path) catch |err| fail("cannot read '{s}': {t}", .{ path, err });
    defer file.close(io);
    const be = try lib.cpu.createWith(gpa, io, .{ .threads = o.threads, .simd = o.simd });
    defer be.deinit();
    var diag: lib.diag.Diag = .{};
    var model = lib.model.Model.load(gpa, be, &file, &diag) catch |err|
        fail("cannot load '{s}': {t}: {s}", .{ path, err, diag.text() });
    defer model.deinit();
    const hp = model.hp;
    std.debug.print("model: {s}, {d} layers, n_embd {d}, {d} heads ({d} kv), vocab {d}, weights {d:.1} MiB\n", .{
        model.arch.name,                                             hp.n_layer, hp.n_embd, hp.n_head, hp.n_head_kv, model.nVocab(),
        @as(f64, @floatFromInt(model.weights.nbytes())) / (1 << 20),
    });

    // The tokenizer is only needed for text; `--prompt-ids` works on any model the engine can run.
    var tok: ?Tokenizer = null;
    defer if (tok) |*t| t.deinit();
    var prompt: std.ArrayList(u32) = .empty;
    defer prompt.deinit(gpa);
    if (o.prompt_ids) |ids| {
        parseIds(gpa, ids, &prompt) catch |err| fail("--prompt-ids: {t}", .{err});
    } else {
        tok = Tokenizer.init(gpa, &file) catch |err| fail("cannot load the tokenizer of '{s}': {t}", .{ path, err });
        encodePrompt(gpa, &tok.?, &file, o, &prompt) catch |err| fail("cannot tokenize the prompt: {t}", .{err});
    }
    if (prompt.items.len == 0) fail("the prompt is empty", .{});
    for (prompt.items) |id| if (id >= model.nVocab()) fail("prompt token {d} is outside the vocabulary ({d})", .{ id, model.nVocab() });

    const n_ctx = if (o.n_ctx != 0) o.n_ctx else if (model.hp.n_ctx_train != 0) @min(model.hp.n_ctx_train, 4096) else 4096;
    if (prompt.items.len >= n_ctx) fail("the prompt has {d} tokens but the context holds {d}", .{ prompt.items.len, n_ctx });
    var runner = lib.engine.Runner.init(gpa, be, model.decoder(), .{ .n_ctx = n_ctx, .max_batch = o.batch }) catch |err|
        fail("cannot set up the runner: {t}", .{err});
    defer runner.deinit();
    std.debug.print("context: {d} tokens, kv cache {d:.1} MiB\n", .{ n_ctx, @as(f64, @floatFromInt(runner.store.nbytes())) / (1 << 20) });

    var seed = o.seed orelse 0;
    if (o.seed == null) io.random(std.mem.asBytes(&seed));
    var sampler = try lib.engine.Sampler.init(gpa, model.nVocab(), .{ .temp = o.temp, .top_k = o.top_k, .top_p = o.top_p, .seed = seed });
    defer sampler.deinit();

    var printer: Printer = .{ .gpa = gpa, .out = out, .tok = if (tok) |*t| t else null };
    defer printer.deinit();
    if (o.echo and !o.chat and o.prompt != null) try out.writeAll(o.prompt.?);

    const t_start = std.Io.Timestamp.now(io, .awake);
    var logits = runner.eval(prompt.items) catch |err| fail("evaluation failed: {t}", .{err});
    const t_prompt = std.Io.Timestamp.now(io, .awake);
    if (o.logits_stats) printLogitsStats(logits);
    if (o.logits_at) |list| try printLogitsAt(gpa, list, logits);

    var n_gen: u32 = 0;
    while (n_gen < o.n_predict) {
        const next = sampler.sample(logits);
        if (tok) |*t| if (t.isEog(next)) break;
        try printer.token(next);
        n_gen += 1;
        if (n_gen == o.n_predict) break;
        logits = runner.eval(&.{next}) catch |err| switch (err) {
            error.ContextFull => break,
            else => fail("evaluation failed: {t}", .{err}),
        };
    }
    try printer.finish();
    const t_end = std.Io.Timestamp.now(io, .awake);

    printStats("prompt", prompt.items.len, t_start.durationTo(t_prompt));
    printStats("generation", n_gen, t_prompt.durationTo(t_end));
}

/// Turn the text prompt into ids; with `--chat` it is wrapped in the model's chat format first.
fn encodePrompt(gpa: std.mem.Allocator, tok: *const Tokenizer, file: *const lib.gguf.File, o: Options, out: *std.ArrayList(u32)) !void {
    const text = o.prompt.?;
    if (!o.chat) return tok.encode(gpa, text, .{}, out);
    const chat = lib.tokenizer.chat;
    const template = chat.detect(file.getString("tokenizer.chat_template"));
    if (template == .none) std.debug.print("note: the model's chat template is not ChatML, so --chat does not wrap the prompt\n", .{});
    var messages: [2]chat.Message = undefined;
    var n: usize = 0;
    if (o.system) |s| {
        messages[n] = .{ .role = .system, .content = s };
        n += 1;
    }
    messages[n] = .{ .role = .user, .content = text };
    n += 1;
    var formatted: std.ArrayList(u8) = .empty;
    defer formatted.deinit(gpa);
    try chat.format(gpa, template, messages[0..n], true, &formatted);
    try tok.encode(gpa, formatted.items, .{}, out);
}

/// Writes generated tokens as ids (no tokenizer) or as text, holding back incomplete UTF-8 sequences
/// until the character is whole.
const Printer = struct {
    gpa: std.mem.Allocator,
    out: *std.Io.Writer,
    tok: ?*const Tokenizer,
    stream: lib.tokenizer.Utf8Stream = .{},
    raw: std.ArrayList(u8) = .empty,
    text: std.ArrayList(u8) = .empty,

    fn deinit(p: *Printer) void {
        p.raw.deinit(p.gpa);
        p.text.deinit(p.gpa);
    }

    fn token(p: *Printer, id: u32) !void {
        if (p.tok) |t| try p.write(t, id) else try p.out.print("{d} ", .{id});
        try p.out.flush();
    }

    fn write(p: *Printer, t: *const Tokenizer, id: u32) !void {
        p.raw.clearRetainingCapacity();
        p.text.clearRetainingCapacity();
        t.appendTokenBytes(p.gpa, id, &p.raw) catch return; // an id outside the tokenizer's vocabulary prints nothing
        try p.stream.push(p.gpa, p.raw.items, &p.text);
        try p.out.writeAll(p.text.items);
    }

    fn finish(p: *Printer) !void {
        p.text.clearRetainingCapacity();
        try p.stream.flush(p.gpa, &p.text);
        try p.out.writeAll(p.text.items);
        try p.out.writeAll("\n");
        try p.out.flush();
    }
};

/// The same summary llama-eval-callback prints for `result_output`, to compare numerics.
fn printLogitsStats(logits: []const f32) void {
    var sum: f64 = 0;
    for (logits) |x| sum += x;
    const n = logits.len;
    std.debug.print("logits[{d}]: {d:.4} {d:.4} {d:.4} ... {d:.4} {d:.4} {d:.4} sum = {d:.6}\n", .{
        n, logits[0], logits[1], logits[2], logits[n - 3], logits[n - 2], logits[n - 1], sum,
    });
}

fn printLogitsAt(gpa: std.mem.Allocator, list: []const u8, logits: []const f32) !void {
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    try parseIds(gpa, list, &ids);
    for (ids.items) |id| {
        if (id >= logits.len) fail("--logits-at: token {d} is outside the vocabulary ({d})", .{ id, logits.len });
        std.debug.print("logits_at[{d}] = {d:.6}\n", .{ id, logits[id] });
    }
}

fn printStats(what: []const u8, n: usize, d: std.Io.Duration) void {
    const secs = @as(f64, @floatFromInt(d.toNanoseconds())) / 1e9;
    std.debug.print("{s}: {d} tokens in {d:.1} ms ({d:.1} t/s)\n", .{ what, n, secs * 1e3, if (secs > 0) @as(f64, @floatFromInt(n)) / secs else 0 });
}

fn parseIds(gpa: std.mem.Allocator, text: []const u8, out: *std.ArrayList(u32)) !void {
    var it = std.mem.splitScalar(u8, text, ',');
    while (it.next()) |part| {
        const s = std.mem.trim(u8, part, " ");
        if (s.len == 0) continue;
        try out.append(gpa, try std.fmt.parseInt(u32, s, 10));
    }
}

test "prompt ids parse" {
    var list: std.ArrayList(u32) = .empty;
    defer list.deinit(std.testing.allocator);
    try parseIds(std.testing.allocator, "504, 3575,282,", &list);
    try std.testing.expectEqualSlices(u32, &.{ 504, 3575, 282 }, list.items);
    try std.testing.expectError(error.InvalidCharacter, parseIds(std.testing.allocator, "1,x", &list));
}
