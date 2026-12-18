//! The `serve` command: load a model and answer OpenAI-style HTTP requests until interrupted (Ctrl-C or SIGTERM), then
//! stop cleanly: the requests in flight end, and the prefix cache hands what it holds to the persistent tier.
const std = @import("std");
const builtin = @import("builtin");
const lib = @import("uselessinfer");
const args_util = @import("args.zig");

const Args = args_util.Args;
const fail = args_util.fail;
const Tokenizer = lib.tokenizer.Tokenizer;

pub const usage =
    \\Usage: uselessinfer serve -m <model.gguf> [options]
    \\
    \\Serves /v1/chat/completions, /v1/completions (both with "stream": true), /v1/models, /health and /metrics.
    \\
    \\  -m, --model <path>       GGUF model (required)
    \\      --host <addr>        address to listen on (default 127.0.0.1; 0.0.0.0 for every interface)
    \\      --port <n>           port (default 8000; 0 picks a free one and prints it)
    \\      --alias <name>       the model's name in answers and /v1/models (default: the file name without .gguf)
    \\  -c, --ctx-size <n>       longest sequence, prompt and reply (default: the model's context, at most 4096)
    \\  -b, --batch-size <n>     tokens computed per step, over all requests (default 512)
    \\      --parallel <n>       requests worked on at once (default 8); the others wait
    \\      --max-connections <n>  connections open at once (default 256)
    \\      --backend <b>        cpu (default), metal (the GPU, with the CPU behind it) or auto (Metal when there is a GPU)
    \\  -t, --threads <n>        threads of the CPU backend (default: the performance cores of this machine)
    \\      --simd <on|off>      vector kernels of the CPU backend (default on)
    \\      --chat-template <t>  auto (default: from the model), chatml, olmo, llama3 or none
    \\      --no-prefix-cache    do not share cache blocks between requests that start the same (on by default here)
    \\
++ args_util.KvOptions.usage ++ args_util.SpecOptions.usage ++
    \\  -h, --help               show this help
    \\
;

const Options = struct {
    model: ?[]const u8 = null,
    host: []const u8 = "127.0.0.1",
    port: u16 = 8000,
    alias: ?[]const u8 = null,
    n_ctx: u32 = 0,
    batch: u32 = 512,
    parallel: u32 = 8,
    max_connections: u32 = 256,
    backend: lib.choose.Choice = .cpu,
    threads: u32 = 0,
    simd: bool = true,
    chat_template: []const u8 = "auto",
    prefix_cache: bool = true,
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
        } else if (args_util.is(arg, "", "--host")) {
            o.host = a.value(arg);
        } else if (args_util.is(arg, "", "--port")) {
            o.port = a.int(u16, arg);
        } else if (args_util.is(arg, "", "--alias")) {
            o.alias = a.value(arg);
        } else if (args_util.is(arg, "-c", "--ctx-size")) {
            o.n_ctx = a.int(u32, arg);
        } else if (args_util.is(arg, "-b", "--batch-size")) {
            o.batch = a.int(u32, arg);
        } else if (args_util.is(arg, "", "--parallel")) {
            o.parallel = a.int(u32, arg);
        } else if (args_util.is(arg, "", "--max-connections")) {
            o.max_connections = a.int(u32, arg);
        } else if (args_util.is(arg, "", "--backend")) {
            o.backend = a.backendChoice(arg);
        } else if (args_util.is(arg, "-t", "--threads")) {
            o.threads = a.int(u32, arg);
        } else if (args_util.is(arg, "", "--simd")) {
            o.simd = a.onOff(arg);
        } else if (args_util.is(arg, "", "--chat-template")) {
            o.chat_template = a.value(arg);
        } else if (args_util.is(arg, "", "--no-prefix-cache")) {
            o.prefix_cache = false;
        } else if (!o.kv.parse(&a, arg) and !o.spec.parse(&a, arg)) {
            fail("serve: unknown option '{s}' (try serve --help)", .{arg});
        }
    }
    if (o.model == null) fail("serve: -m <model.gguf> is required", .{});
    if (o.parallel == 0) fail("serve: --parallel must be at least 1", .{});
    if (o.batch == 0) fail("serve: --batch-size must be at least 1", .{});
    if (o.max_connections == 0) fail("serve: --max-connections must be at least 1", .{});
    if (o.kv.layout) |l| if (l != .paged) fail("serve: the server needs the paged cache layout", .{});
    if (!o.prefix_cache and (o.kv.prefix_cache or o.kv.ram_tier > 0 or o.kv.ssd_dir != null))
        fail("serve: --no-prefix-cache cannot go with the options of the prefix cache and its tiers", .{});
    o.kv.check("serve");
    o.spec.check("serve");
    return o;
}

/// The template the user asked for, or what the model's own says.
fn pickTemplate(choice: []const u8, text: ?[]const u8, tok: *const Tokenizer) lib.tokenizer.chat.Template {
    const chat = lib.tokenizer.chat;
    const auto = chat.detect(text, tok.specialText(tok.bos), tok.specialText(tok.eos));
    if (std.mem.eql(u8, choice, "auto")) return auto;
    const kind = std.meta.stringToEnum(chat.Kind, choice) orelse
        fail("serve: --chat-template '{s}' must be auto, chatml, olmo, llama3 or none", .{choice});
    if (kind == auto.kind) return auto;
    return .{ .kind = kind, .bos = tok.specialText(tok.bos), .eos = tok.specialText(tok.eos) };
}

/// Set by the handler of SIGINT and SIGTERM.
var stop_requested: std.atomic.Value(bool) = .init(false);

fn onSignal(_: std.posix.SIG) callconv(.c) void {
    stop_requested.store(true, .release);
}

fn handleSignals() void {
    if (builtin.os.tag == .windows) return;
    const act: std.posix.Sigaction = .{
        .handler = .{ .handler = onSignal },
        .mask = std.posix.sigemptyset(),
        .flags = 0,
    };
    std.posix.sigaction(.INT, &act, null);
    std.posix.sigaction(.TERM, &act, null);
}

fn waitForSignal(io: std.Io) void {
    while (!stop_requested.load(.acquire)) io.sleep(.fromMilliseconds(100), .awake) catch {};
}

pub fn main(init: std.process.Init, out: *std.Io.Writer, argv: []const [:0]const u8) !void {
    const o = parse(argv, out) catch |err| switch (err) {
        error.HelpShown => return,
        else => return err,
    };
    const gpa = init.gpa;
    const io = init.io;
    const path = o.model.?;

    handleSignals();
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
    var tok = Tokenizer.init(gpa, &file) catch |err| fail("cannot load the tokenizer of '{s}': {t}", .{ path, err });
    defer tok.deinit();

    const hp = model.hp;
    const model_ctx: u64 = if (hp.n_ctx_train != 0) @min(hp.n_ctx_train, 4096) else 4096;
    const n_ctx: u32 = if (o.n_ctx != 0) o.n_ctx else @intCast(model_ctx);
    var kv = o.kv.config(.paged);
    kv.prefix_cache = o.prefix_cache;
    const eng = lib.engine.Engine.create(gpa, be, model.decoder(), .{
        .max_num_seqs = o.parallel,
        .max_num_batched_tokens = @max(o.batch, o.parallel),
        .max_model_len = n_ctx,
        .kv = kv,
        .io = io,
        .spec = o.spec.config(),
    }) catch |err| switch (err) {
        error.BudgetTooSmall => fail("the KV cache cannot hold one sequence of {d} tokens: raise --kv-blocks or lower -c", .{n_ctx}),
        else => fail("cannot set up the engine: {t}", .{err}),
    };

    var stops: std.ArrayList(u32) = .empty;
    defer stops.deinit(gpa);
    for (0..tok.n_vocab) |id| if (tok.isEog(@intCast(id))) try stops.append(gpa, @intCast(id));

    const template = pickTemplate(o.chat_template, file.getString("tokenizer.chat_template"), &tok);
    const alias = o.alias orelse stem(path);
    const svc = try lib.server.Service.create(gpa, io, eng);
    const srv = lib.server.Server.create(gpa, io, svc, &tok, .{
        .template = template,
        .alias = alias,
        .max_model_len = n_ctx,
        .stop_ids = stops.items,
    }, .{ .host = o.host, .port = o.port, .max_connections = o.max_connections }) catch |err|
        fail("cannot listen on {s}:{d}: {t}", .{ o.host, o.port, err });
    try srv.start();

    std.debug.print("model: {s}, {d} layers, vocab {d}, weights {d:.1} MiB; chat template: {t}\n", .{
        model.arch.name, hp.n_layer, model.nVocab(), @as(f64, @floatFromInt(model.weights.nbytes())) / (1 << 20), template.kind,
    });
    std.debug.print("context {d} tokens, {d} requests at once, kv cache {d:.1} MiB{s}\n", .{
        n_ctx, o.parallel, @as(f64, @floatFromInt(eng.store.nbytes())) / (1 << 20), if (kv.prefix_cache) ", prefix cache on" else "",
    });
    if (o.spec.draft > 0) std.debug.print("speculative decoding: up to {d} tokens drafted per step (prompt lookup)\n", .{o.spec.draft});
    std.debug.print("listening on http://{s}:{d} as '{s}' (Ctrl-C to stop)\n", .{ o.host, srv.port(), alias });
    try out.flush();

    waitForSignal(io);
    std.debug.print("stopping\n", .{});
    // No new connections and no engine: requests in flight end with an error. Clients may keep idle connections open
    // (HTTP libraries do), so nothing waits for them; the engine is destroyed, which saves the cache to its tiers, and the
    // process ends without freeing what those connection threads could still be looking at.
    srv.stopAccepting();
    svc.shutdown();
    eng.destroy();
    std.process.exit(0);
}

/// The file name without directories and `.gguf`.
fn stem(path: []const u8) []const u8 {
    const name = std.fs.path.basename(path);
    return if (std.mem.endsWith(u8, name, ".gguf")) name[0 .. name.len - 5] else name;
}

test "the model name is the file name" {
    try std.testing.expectEqualStrings("SmolLM2-135M-Instruct-Q8_0", stem("/models/SmolLM2-135M-Instruct-Q8_0.gguf"));
    try std.testing.expectEqualStrings("m", stem("m"));
}
