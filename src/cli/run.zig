//! The `run` command: load a model and generate text from a prompt, as one request or several at once (`--parallel`)
//! through the engine.
const std = @import("std");
const lib = @import("uselessinfer");
const args_util = @import("args.zig");

const Args = args_util.Args;
const fail = args_util.fail;
const Tokenizer = lib.tokenizer.Tokenizer;
const engine = lib.engine;

pub const usage =
    \\Usage: uselessinfer run -m <model.gguf> [options]
    \\
    \\  -m, --model <path>       GGUF model (required)
    \\  -p, --prompt <text>      prompt text
    \\  -n, --n-predict <n>      tokens to generate (default 128)
    \\  -c, --ctx-size <n>       longest sequence (default: prompt plus -n, within the model's context and at most 4096)
    \\  -b, --batch-size <n>     tokens computed per step, over all requests (default 512)
    \\      --backend <b>        cpu (default), metal (the GPU, with the CPU behind it) or auto (Metal when there is a GPU)
    \\  -t, --threads <n>        threads of the CPU backend (default: the performance cores of this machine)
    \\      --simd <on|off>      vector kernels of the CPU backend (default on)
    \\      --parallel <n>       run n requests with this prompt at once, with seeds seed, seed+1, ... (default 1)
    \\      --temp <t>           sampling temperature; 0 is greedy (default 0.8)
    \\      --top-k <k>          keep the k likeliest tokens; 0 disables (default 40)
    \\      --top-p <p>          nucleus sampling threshold; 1 disables (default 0.95)
    \\      --min-p <p>          drop tokens less likely than p times the likeliest; 0 disables (default 0)
    \\      --repeat-penalty <r>    penalize the tokens of the prompt and the output; 1 disables (default 1)
    \\      --presence-penalty <p>  subtract p from the logit of every token of the output (default 0)
    \\      --frequency-penalty <p> subtract p per occurrence in the output (default 0)
    \\      --seed <n>           random seed (default: random)
    \\      --chat               wrap the prompt as a user message in ChatML (the only chat format built in)
    \\      --system <text>      system message for --chat
    \\      --no-echo            do not print the prompt before the generated text
    \\      --prompt-ids <a,b,c> debug: use these token ids as the prompt and print token ids
    \\      --logits-stats       debug: print the first, last and summed logits of the prompt
    \\      --logits-at <ids>    debug: print the logits of these token ids (comma separated)
++ args_util.KvOptions.usage ++ args_util.SpecOptions.usage ++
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
    backend: lib.choose.Choice = .cpu,
    threads: u32 = 0,
    simd: bool = true,
    parallel: u32 = 1,
    temp: f32 = 0.8,
    top_k: u32 = 40,
    top_p: f32 = 0.95,
    min_p: f32 = 0,
    repeat_penalty: f32 = 1,
    presence_penalty: f32 = 0,
    frequency_penalty: f32 = 0,
    seed: ?u64 = null,
    chat: bool = false,
    system: ?[]const u8 = null,
    echo: bool = true,
    logits_stats: bool = false,
    logits_at: ?[]const u8 = null,
    kv: args_util.KvOptions = .{},
    spec: args_util.SpecOptions = .{},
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
        } else if (args_util.is(arg, "", "--backend")) {
            o.backend = a.backendChoice(arg);
        } else if (args_util.is(arg, "-t", "--threads")) {
            o.threads = a.int(u32, arg);
        } else if (args_util.is(arg, "", "--simd")) {
            o.simd = a.onOff(arg);
        } else if (args_util.is(arg, "", "--parallel")) {
            o.parallel = a.int(u32, arg);
        } else if (args_util.is(arg, "", "--temp")) {
            o.temp = a.float(arg);
        } else if (args_util.is(arg, "", "--top-k")) {
            o.top_k = a.int(u32, arg);
        } else if (args_util.is(arg, "", "--top-p")) {
            o.top_p = a.float(arg);
        } else if (args_util.is(arg, "", "--min-p")) {
            o.min_p = a.float(arg);
        } else if (args_util.is(arg, "", "--repeat-penalty")) {
            o.repeat_penalty = a.float(arg);
        } else if (args_util.is(arg, "", "--presence-penalty")) {
            o.presence_penalty = a.float(arg);
        } else if (args_util.is(arg, "", "--frequency-penalty")) {
            o.frequency_penalty = a.float(arg);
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
        } else if (!o.kv.parse(&a, arg) and !o.spec.parse(&a, arg)) {
            fail("run: unknown option '{s}' (try run --help)", .{arg});
        }
    }
    if (o.model == null) fail("run: -m <model.gguf> is required", .{});
    if (o.prompt == null and o.prompt_ids == null) fail("run: give a prompt with -p or --prompt-ids", .{});
    if (o.prompt != null and o.prompt_ids != null) fail("run: use either -p or --prompt-ids, not both", .{});
    if ((o.chat or o.system != null) and o.prompt == null) fail("run: --chat and --system need a text prompt (-p)", .{});
    if (o.system != null and !o.chat) fail("run: --system only applies with --chat", .{});
    if (o.parallel == 0) fail("run: --parallel must be at least 1", .{});
    if (o.batch == 0) fail("run: --batch-size must be at least 1", .{});
    o.kv.check("run");
    o.spec.check("run");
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
    const chosen = args_util.openBackend(gpa, io, o.backend, .{ .threads = o.threads, .simd = o.simd });
    const be = chosen.be;
    defer be.deinit();
    if (chosen.kind == .metal) std.debug.print("backend: metal ({s}), the CPU runs what the GPU has no kernel for\n", .{chosen.device()});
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

    // A sequence is never longer than the prompt and what is asked of it, so the cache need not hold more.
    const model_ctx: u64 = if (hp.n_ctx_train != 0) @min(hp.n_ctx_train, 4096) else 4096;
    const n_ctx: u32 = if (o.n_ctx != 0) o.n_ctx else @intCast(@min(prompt.items.len + @max(o.n_predict, 1), model_ctx));
    if (prompt.items.len >= n_ctx) fail("the prompt has {d} tokens but the context holds {d}", .{ prompt.items.len, n_ctx });

    var debug: Debug = .{ .stats = o.logits_stats };
    defer debug.at.deinit(gpa);
    if (o.logits_at) |list| {
        parseIds(gpa, list, &debug.at) catch |err| fail("--logits-at: {t}", .{err});
        for (debug.at.items) |id| if (id >= model.nVocab()) fail("--logits-at: token {d} is outside the vocabulary ({d})", .{ id, model.nVocab() });
    }
    const e = engine.Engine.create(gpa, be, model.decoder(), .{
        .max_num_seqs = o.parallel,
        .max_num_batched_tokens = @max(o.batch, o.parallel),
        .max_model_len = n_ctx,
        .kv = o.kv.config(.paged),
        .io = io,
        .spec = o.spec.config(),
        .observer = if (debug.wanted()) .{ .ctx = &debug, .onLogits = Debug.onLogits } else null,
    }) catch |err| failEngine(err, n_ctx);
    defer e.destroy();
    printKvInfo(e, n_ctx, o.kv);

    // The model's end-of-generation tokens end a request.
    var stops: std.ArrayList(u32) = .empty;
    defer stops.deinit(gpa);
    if (tok) |*t| for (0..t.n_vocab) |id| if (t.isEog(@intCast(id))) try stops.append(gpa, @intCast(id));

    var seed = o.seed orelse 0;
    if (o.seed == null) io.random(std.mem.asBytes(&seed));
    const n = o.parallel;
    const ids = try gpa.alloc(engine.RequestId, n);
    defer gpa.free(ids);
    // What each request generated, without the token that stopped it, and why it ended.
    const outputs = try gpa.alloc(std.ArrayList(u32), n);
    defer gpa.free(outputs);
    @memset(outputs, .empty);
    defer for (outputs) |*l| l.deinit(gpa);
    const finish = try gpa.alloc(?engine.FinishReason, n);
    defer gpa.free(finish);
    @memset(finish, null);
    for (ids, 0..) |*id, i| {
        id.* = e.add(prompt.items, .{
            .max_tokens = @max(o.n_predict, 1), // -n 0 still evaluates the prompt (for the debug options); nothing is shown
            .stop_ids = stops.items,
            .sampling = .{
                .temp = o.temp,
                .top_k = o.top_k,
                .top_p = o.top_p,
                .min_p = o.min_p,
                .seed = seed +% i,
                .repetition_penalty = o.repeat_penalty,
                .presence_penalty = o.presence_penalty,
                .frequency_penalty = o.frequency_penalty,
            },
        }) catch |err| switch (err) {
            error.InvalidArgument => fail("invalid sampling options: check --temp, --top-p, --min-p and the penalties", .{}),
            else => fail("cannot queue request {d}: {t}", .{ i + 1, err }),
        };
    }

    // One request streams as it goes; several print when they are all done.
    var printer: Printer = .{ .gpa = gpa, .out = out, .tok = if (tok) |*t| t else null };
    defer printer.deinit();
    if (n == 1 and o.echo and !o.chat and o.prompt != null) try out.writeAll(o.prompt.?);

    const t_start = std.Io.Timestamp.now(io, .awake);
    var t_first = t_start;
    var n_events: u32 = 0; // tokens of the first request, the one that stopped it included
    var n_generated: u64 = 0;
    while (e.hasWork()) {
        e.step() catch |err| fail("generation failed: {t}", .{err});
        for (e.events()) |ev| {
            const i: usize = @intCast(ev.id - ids[0]);
            if (i == 0) {
                n_events += 1;
                if (n_events == 1) t_first = std.Io.Timestamp.now(io, .awake);
            }
            if (ev.finish) |f| finish[i] = f;
            if (ev.finish == .stop or o.n_predict == 0) continue;
            try outputs[i].append(gpa, ev.token);
            n_generated += 1;
            if (n == 1) try printer.token(ev.token);
        }
    }
    const t_end = std.Io.Timestamp.now(io, .awake);

    if (n == 1) {
        try printer.finish();
        printStats("prompt", prompt.items.len, t_start.durationTo(t_first));
        printStats("generation", n_events -| 1, t_first.durationTo(t_end));
    } else {
        for (outputs, finish, 0..) |l, f, i| {
            try out.print("--- request {d}: {d} tokens, {t} ---\n", .{ i + 1, l.items.len, f.? });
            if (o.echo and !o.chat and o.prompt != null) try out.writeAll(o.prompt.?);
            var p: Printer = .{ .gpa = gpa, .out = out, .tok = if (tok) |*t| t else null };
            defer p.deinit();
            for (l.items) |id| try p.token(id);
            try p.finish();
        }
        printStats("requests", n_generated, t_start.durationTo(t_end));
        if (o.temp <= 0) for (outputs[1..]) |l| if (!std.mem.eql(u32, outputs[0].items, l.items)) {
            std.debug.print("WARNING: greedy requests with the same prompt gave different outputs\n", .{});
            break;
        };
    }
    const st = e.stats();
    if (n > 1 or st.preemptions > 0) {
        std.debug.print("engine: {d} steps, {d} tokens computed, at most {d} requests at once, {d} preemptions\n", .{ st.steps, st.tokens, st.peak_running, st.preemptions });
    }
    _ = e.flushCache(std.math.maxInt(usize)); // so that the stats show what reached the tiers
    printCacheStats(e);
    printSpecStats(e);
}

/// What speculative decoding did, to stderr (nothing when it is off or never drafted).
pub fn printSpecStats(e: *const engine.Engine) void {
    const st = e.stats();
    if (e.opts.spec.max_draft == 0 or st.draft_steps == 0) return;
    const steps: f64 = @floatFromInt(st.draft_steps);
    std.debug.print("speculation: {d} tokens drafted in {d} steps, {d} confirmed ({d:.0}%), {d:.2} tokens per drafted step\n", .{
        st.draft_tokens,
        st.draft_steps,
        st.draft_accepted,
        100 * @as(f64, @floatFromInt(st.draft_accepted)) / @as(f64, @floatFromInt(@max(st.draft_tokens, 1))),
        (steps + @as(f64, @floatFromInt(st.draft_accepted))) / steps,
    });
}

/// What the prefix cache saved, and what its tiers did, to stderr (nothing without a cache).
pub fn printCacheStats(e: *const engine.Engine) void {
    if (e.cache == null) return;
    const st = e.stats();
    std.debug.print("prefix cache: {d} of {d} prompt tokens found in the cache ({d} of {d} requests)\n", .{
        st.prefix_hit_tokens, st.prefix_tokens, st.prefix_hits, st.prefix_lookups,
    });
    if (e.tierStats()) |t| {
        std.debug.print("tiers: {d} blocks in RAM ({d} hits), {d} files ({d:.1} MiB; {d} hits, {d} written, {d} dropped, {d} errors)\n", .{
            t.ram_blocks, t.ram_hits,   t.ssd_files, @as(f64, @floatFromInt(t.ssd_bytes)) / (1 << 20),
            t.ssd_hits,   t.ssd_writes, t.rejected,  t.io_errors,
        });
    }
}

/// The cache the engine planned, to stderr.
fn printKvInfo(e: *const engine.Engine, n_ctx: u32, kv: args_util.KvOptions) void {
    const g = e.plan.groups[0];
    const layout = kv.layout orelse .paged;
    std.debug.print("context: {d} tokens, kv cache {d:.1} MiB ({s}, {d} blocks of {d} tokens, {s}/{s}", .{
        n_ctx,                @as(f64, @floatFromInt(e.store.nbytes())) / (1 << 20),
        @tagName(layout),     g.n_blocks,
        g.block_size,         @tagName(kv.dtype_k),
        @tagName(kv.dtype_v),
    });
    if (e.plan.groups.len > 1) std.debug.print(", {d} groups", .{e.plan.groups.len});
    std.debug.print(")\n", .{});
}

fn failEngine(err: anyerror, n_ctx: u32) noreturn {
    switch (err) {
        error.BudgetTooSmall => fail("the KV cache cannot hold one sequence of {d} tokens: raise --kv-blocks or lower -c", .{n_ctx}),
        error.BadHeadSize => fail("a q8_0 or q4_0 KV cache needs a head size that is a multiple of 32, and this model's is not", .{}),
        else => fail("cannot set up the engine: {t}", .{err}),
    }
}

/// The debug options, as an observer of the engine: they show the logits the first token is sampled from.
const Debug = struct {
    stats: bool,
    at: std.ArrayList(u32) = .empty,
    done: bool = false,

    fn wanted(d: *const Debug) bool {
        return d.stats or d.at.items.len > 0;
    }

    fn onLogits(ctx: ?*anyopaque, id: engine.RequestId, logits: []const f32) void {
        _ = id;
        const d: *Debug = @ptrCast(@alignCast(ctx.?));
        if (d.done) return;
        d.done = true;
        if (d.stats) printLogitsStats(logits);
        for (d.at.items) |tok| std.debug.print("logits_at[{d}] = {d:.6}\n", .{ tok, logits[tok] });
    }
};

/// Turn the text prompt into ids; with `--chat` it is wrapped in the model's chat format first.
fn encodePrompt(gpa: std.mem.Allocator, tok: *const Tokenizer, file: *const lib.gguf.File, o: Options, out: *std.ArrayList(u32)) !void {
    const text = o.prompt.?;
    if (!o.chat) return tok.encode(gpa, text, .{}, out);
    const chat = lib.tokenizer.chat;
    const template = chat.detect(file.getString("tokenizer.chat_template"), tok.specialText(tok.bos), tok.specialText(tok.eos));
    if (template.kind == .none) std.debug.print("note: the model's chat template is not one that is built in, so --chat does not wrap the prompt\n", .{});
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
    // The formatted prompt has the BOS where the template wants it: the tokenizer must not add another.
    try tok.encode(gpa, formatted.items, .{ .add_special = template.kind == .none }, out);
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
