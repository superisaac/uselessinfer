//! The `bench` command: prompt-processing and generation throughput, measured the way llama-bench does it
//! (one batch of random tokens for pp, single-token steps from an empty cache for tg), so that the numbers can
//! be compared with `llama-bench -p 512 -n 128`. The `--min-*` options turn it into a regression check.
//!
//! `--parallel n` measures the engine instead of the single-stream runner: n requests at once (prompt tests of n prompts of
//! `-p` tokens, generation tests of n requests that each generate `-n` tokens), reported as aggregate tokens per second.
const std = @import("std");
const lib = @import("uselessinfer");
const args_util = @import("args.zig");
const run_cmd = @import("run.zig");

const Args = args_util.Args;
const fail = args_util.fail;

pub const usage =
    \\Usage: uselessinfer bench -m <model.gguf> [options]
    \\
    \\  -m, --model <path>        GGUF model (required)
    \\  -p, --n-prompt <n>        tokens in the prompt-processing test (default 512; 0 skips it)
    \\  -n, --n-gen <n>           tokens in the generation test (default 128; 0 skips it)
    \\  -r, --repetitions <n>     repetitions of each test (default 3), after one that is not timed
    \\  -b, --batch-size <n>      prompt tokens evaluated per step (default 512)
    \\      --backend <b>         cpu (default), metal (the GPU, with the CPU behind it) or auto (Metal when there is a GPU)
    \\  -t, --threads <n>         threads of the CPU backend (default: the performance cores of this machine)
    \\      --simd <on|off>       vector kernels of the CPU backend (default on)
    \\      --parallel <n>        measure the engine with n requests at once (default: the single-stream runner)
    \\      --profile             print the time spent in each kind of op (of the last repetition)
    \\      --min-pp <t/s>        exit with status 1 when the prompt-processing mean is lower
    \\      --min-tg <t/s>        the same for generation
++ args_util.KvOptions.usage ++
    \\  -h, --help                show this help
    \\
;

const Options = struct {
    model: ?[]const u8 = null,
    n_prompt: u32 = 512,
    n_gen: u32 = 128,
    reps: u32 = 3,
    batch: u32 = 512,
    backend: lib.choose.Choice = .cpu,
    threads: u32 = 0,
    simd: bool = true,
    /// 0: the single-stream runner; otherwise the engine with this many requests at once.
    parallel: u32 = 0,
    profile: bool = false,
    min_pp: ?f32 = null,
    min_tg: ?f32 = null,
    kv: args_util.KvOptions = .{},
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
        } else if (args_util.is(arg, "-p", "--n-prompt")) {
            o.n_prompt = a.int(u32, arg);
        } else if (args_util.is(arg, "-n", "--n-gen")) {
            o.n_gen = a.int(u32, arg);
        } else if (args_util.is(arg, "-r", "--repetitions")) {
            o.reps = a.int(u32, arg);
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
            if (o.parallel == 0) fail("bench: --parallel must be at least 1 (leave it out for the single-stream runner)", .{});
        } else if (args_util.is(arg, "", "--profile")) {
            o.profile = true;
        } else if (args_util.is(arg, "", "--min-pp")) {
            o.min_pp = a.float(arg);
        } else if (args_util.is(arg, "", "--min-tg")) {
            o.min_tg = a.float(arg);
        } else if (!o.kv.parse(&a, arg)) {
            fail("bench: unknown option '{s}' (try bench --help)", .{arg});
        }
    }
    if (o.parallel == 0 and (o.kv.layout != null or o.kv.blocks != null or o.kv.block_size != 16))
        fail("bench: --kv-layout, --kv-blocks and --kv-block-size need --parallel (the runner has one contiguous cache)", .{});
    if (o.parallel == 0 and (o.kv.prefix_cache or o.kv.ram_tier > 0 or o.kv.ssd_dir != null))
        fail("bench: the prefix cache and its tiers need --parallel (they belong to the engine)", .{});
    o.kv.check("bench");
    if (o.model == null) fail("bench: -m <model.gguf> is required", .{});
    if (o.n_prompt == 0 and o.n_gen == 0) fail("bench: nothing to measure (-p and -n are both 0)", .{});
    if (o.reps == 0) fail("bench: --repetitions must be at least 1", .{});
    if (o.batch == 0) fail("bench: --batch-size must be at least 1", .{});
    if (o.min_pp != null and o.n_prompt == 0) fail("bench: --min-pp needs a prompt test (-p > 0)", .{});
    if (o.min_tg != null and o.n_gen == 0) fail("bench: --min-tg needs a generation test (-n > 0)", .{});
    return o;
}

/// Mean and sample standard deviation of tokens per second.
const Stat = struct {
    mean: f64,
    sd: f64,

    fn of(rates: []const f64) Stat {
        var sum: f64 = 0;
        for (rates) |r| sum += r;
        const mean = sum / @as(f64, @floatFromInt(rates.len));
        var sq: f64 = 0;
        for (rates) |r| sq += (r - mean) * (r - mean);
        const sd = if (rates.len > 1) @sqrt(sq / @as(f64, @floatFromInt(rates.len - 1))) else 0;
        return .{ .mean = mean, .sd = sd };
    }
};

fn seconds(d: std.Io.Duration) f64 {
    return @as(f64, @floatFromInt(d.toNanoseconds())) / 1e9;
}

/// The time of a test by kind of op, to stderr; `total` is the wall time of the test in seconds.
fn printProfile(be: lib.backend.Backend, gpu: ?lib.backend.Backend, test_name: []const u8, total: f64) void {
    if (gpu) |g| if (lib.metal.stats(g)) |st| printGpuStats(st.*, test_name, total);
    const prof = lib.cpu.profile(be) orelse return;
    var in_ops: f64 = 0;
    for (prof.ns) |ns| in_ops += @as(f64, @floatFromInt(ns)) / 1e9;
    std.debug.print("profile of {s} (ms, % of wall time {d:.0} ms):\n", .{ test_name, total * 1e3 });
    for (0..lib.cpu.Profile.kinds) |k| {
        if (prof.calls[k] == 0) continue;
        const sec = @as(f64, @floatFromInt(prof.ns[k])) / 1e9;
        std.debug.print("  {s:<10} {d:>8.1} ms {d:>5.1}%  {d:>7} calls {d:>9.1} us/call\n", .{
            lib.cpu.Profile.name(k), sec * 1e3, sec / total * 100, prof.calls[k], sec * 1e6 / @as(f64, @floatFromInt(prof.calls[k])),
        });
    }
    std.debug.print("  {s:<10} {d:>8.1} ms {d:>5.1}%\n", .{ "(outside)", (total - in_ops) * 1e3, (total - in_ops) / total * 100 });
}

/// What the GPU backend spent on a test, per step (a step is a command buffer): the CPU encodes, the GPU runs, and the CPU
/// waits for it, one after the other.
fn printGpuStats(st: lib.metal.Stats, test_name: []const u8, total: f64) void {
    if (st.submits == 0) return;
    const steps: f64 = @floatFromInt(st.submits);
    const ms = struct {
        fn of(ns: u64, per: f64) f64 {
            return @as(f64, @floatFromInt(ns)) / 1e6 / per;
        }
    }.of;
    std.debug.print("gpu profile of {s}: {d} steps, {d:.0} dispatches and {d:.0} barriers per step, wall {d:.3} ms per step\n", .{
        test_name, st.submits, @as(f64, @floatFromInt(st.dispatches)) / steps, @as(f64, @floatFromInt(st.barriers)) / steps, total * 1e3 / steps,
    });
    std.debug.print("  cpu encode {d:.3} ms, gpu run {d:.3} ms, cpu waiting {d:.3} ms (all per step); gpu run per dispatch {d:.2} us\n", .{
        ms(st.encode_ns, steps),                                                                    ms(st.gpu_ns, steps), ms(st.wait_ns, steps),
        @as(f64, @floatFromInt(st.gpu_ns)) / 1e3 / @as(f64, @floatFromInt(@max(st.dispatches, 1))),
    });
}

const Test = enum { pp, tg };

/// What runs the tests: the single-stream runner, or the engine with `parallel` requests.
const Bench = struct {
    io: std.Io,
    be: lib.backend.Backend,
    /// The GPU backend inside `be`, if any, whose own accounting `--profile` prints.
    gpu: ?lib.backend.Backend = null,
    o: Options,
    /// Random token ids, as llama-bench uses; the cost of a step does not depend on which ones.
    ids: []const u32,
    runner: ?lib.engine.Runner = null,
    eng: ?*lib.engine.Engine = null,
    /// Runs so far: with a prefix cache, every run has a cache salt of its own, so that no run finds the prompt of an earlier
    /// one in the cache (this measures computing, which is what pp and tg mean; use `tools/bench_server.py` for hits).
    runs: u32 = 0,

    /// Requests that run at once.
    fn streams(b: Bench) u32 {
        return @max(b.o.parallel, 1);
    }

    /// One run of a test from an empty cache; the seconds it took.
    fn once(b: *Bench, which: Test) !f64 {
        const o = b.o;
        if (b.eng) |e| {
            // pp: prompts of n_prompt tokens that ask for one token. tg: a one-token prompt that asks for n_gen tokens.
            const prompt = if (which == .pp) b.ids[0..o.n_prompt] else b.ids[0..1];
            const max_tokens: u32 = if (which == .pp) 1 else o.n_gen;
            b.runs += 1;
            var salt: [16]u8 = undefined;
            const cache_salt = std.fmt.bufPrint(&salt, "{d}", .{b.runs}) catch unreachable;
            for (0..o.parallel) |i| {
                // The requests of one run share nothing either: each has its own salt too.
                var each: [24]u8 = undefined;
                const s = std.fmt.bufPrint(&each, "{s}.{d}", .{ cache_salt, i }) catch unreachable;
                _ = try e.add(prompt, .{ .max_tokens = max_tokens, .cache_salt = s });
            }
            const t0 = std.Io.Timestamp.now(b.io, .awake);
            while (e.hasWork()) try e.step();
            return seconds(t0.durationTo(std.Io.Timestamp.now(b.io, .awake)));
        }
        const r = &b.runner.?;
        r.reset();
        const t0 = std.Io.Timestamp.now(b.io, .awake);
        if (which == .pp) {
            _ = try r.eval(b.ids[0..o.n_prompt]);
        } else {
            for (0..o.n_gen) |i| _ = try r.eval(b.ids[i..][0..1]);
        }
        return seconds(t0.durationTo(std.Io.Timestamp.now(b.io, .awake)));
    }

    /// Repeat a test and give the throughput over the requests together.
    fn measure(b: *Bench, which: Test, rates: []f64) Stat {
        const n = if (which == .pp) b.o.n_prompt else b.o.n_gen;
        // A run that is not timed: the first one pays for what happens once (compiling the GPU pipelines, faulting in the
        // weights, starting the threads).
        _ = b.once(which) catch |err| fail("evaluation failed: {t}", .{err});
        for (rates, 1..) |*rate, rep| {
            if (lib.cpu.profile(b.be)) |prof| prof.reset();
            if (b.gpu) |g| if (lib.metal.stats(g)) |st| {
                st.* = .{};
            };
            const elapsed = b.once(which) catch |err| fail("evaluation failed: {t}", .{err});
            rate.* = @as(f64, @floatFromInt(n)) * @as(f64, @floatFromInt(b.streams())) / elapsed;
            std.debug.print("{t}{d} run {d}/{d}: {d:.2} t/s\n", .{ which, n, rep, b.o.reps, rate.* });
            if (rep == b.o.reps and b.o.profile) printProfile(b.be, b.gpu, @tagName(which), elapsed);
        }
        return Stat.of(rates);
    }
};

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
    const chosen = args_util.openBackend(gpa, io, o.backend, .{ .threads = o.threads, .simd = o.simd, .profile = o.profile });
    const be = chosen.be;
    defer be.deinit();
    const threads = lib.cpu.resolveThreads(o.threads);
    var diag: lib.diag.Diag = .{};
    var model = lib.model.Model.load(gpa, be, &file, &diag) catch |err|
        fail("cannot load '{s}': {t}: {s}", .{ path, err, diag.text() });
    defer model.deinit();

    var n_params: u64 = 0;
    for (file.tensors) |t| n_params += t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3];

    const ids = try gpa.alloc(u32, @max(o.n_prompt, o.n_gen));
    defer gpa.free(ids);
    var prng = std.Random.DefaultPrng.init(0x5eed);
    for (ids) |*id| id.* = prng.random().uintLessThan(u32, model.nVocab());

    var bench: Bench = .{ .io = io, .be = be, .gpu = chosen.gpu, .o = o, .ids = ids };
    defer if (bench.runner) |*r| r.deinit();
    defer if (bench.eng) |e| e.destroy();
    // The tests run from an empty cache, one after the other, so one context serves both.
    if (o.parallel == 0) {
        bench.runner = lib.engine.Runner.init(gpa, be, model.decoder(), .{
            .n_ctx = @max(o.n_prompt, o.n_gen + 1),
            .max_batch = o.batch,
            .dtype_k = o.kv.dtype_k,
            .dtype_v = o.kv.dtype_v,
            .window = o.kv.window,
        }) catch |err| fail("cannot set up the runner: {t}", .{err});
    } else {
        bench.eng = lib.engine.Engine.create(gpa, be, model.decoder(), .{
            .max_num_seqs = o.parallel,
            .max_num_batched_tokens = @max(o.batch, o.parallel),
            .max_model_len = @max(o.n_prompt + 1, o.n_gen + 2),
            .kv = o.kv.config(.paged),
            .io = io,
        }) catch |err| fail("cannot set up the engine: {t}", .{err});
        const e = bench.eng.?;
        std.debug.print("engine: {d} requests at once, kv cache {d:.1} MiB ({s}, {d} blocks of {d} tokens, {s}/{s})\n", .{
            o.parallel,                          @as(f64, @floatFromInt(e.store.nbytes())) / (1 << 20),
            @tagName(o.kv.layout orelse .paged), e.plan.groups[0].n_blocks,
            e.plan.groups[0].block_size,         @tagName(o.kv.dtype_k),
            @tagName(o.kv.dtype_v),
        });
    }

    // Warm-up: the first step faults in the mapped weights and sizes the backend's scratch memory.
    if (bench.eng) |e| {
        _ = e.add(ids[0..@min(ids.len, 8)], .{ .max_tokens = 1 }) catch |err| fail("evaluation failed: {t}", .{err});
        while (e.hasWork()) e.step() catch |err| fail("evaluation failed: {t}", .{err});
    } else {
        _ = bench.runner.?.eval(ids[0..@min(ids.len, 8)]) catch |err| fail("evaluation failed: {t}", .{err});
    }

    const rates = try gpa.alloc(f64, o.reps);
    defer gpa.free(rates);
    const pp: ?Stat = if (o.n_prompt > 0) bench.measure(.pp, rates) else null;
    const tg: ?Stat = if (o.n_gen > 0) bench.measure(.tg, rates) else null;

    const mib = @as(f64, @floatFromInt(model.weights.nbytes())) / (1 << 20);
    const name = std.fs.path.basename(path);
    const simd_name = if (o.simd and lib.build_options.simd) "on" else "off";
    var label: [32]u8 = undefined;
    var backend_name_buf: [160]u8 = undefined;
    const backend_name = if (chosen.kind == .metal)
        std.fmt.bufPrint(&backend_name_buf, "metal ({s})", .{chosen.device()}) catch "metal"
    else
        "cpu";
    try out.writeAll("| model | size | params | backend | threads | simd | test | t/s |\n|---|---:|---:|---|---:|---|---|---:|\n");
    for ([_]struct { s: ?Stat, which: Test }{ .{ .s = pp, .which = .pp }, .{ .s = tg, .which = .tg } }) |row| {
        const s = row.s orelse continue;
        const n = if (row.which == .pp) o.n_prompt else o.n_gen;
        const text = if (o.parallel > 0)
            std.fmt.bufPrint(&label, "{t}{d} x{d}", .{ row.which, n, o.parallel }) catch unreachable
        else
            std.fmt.bufPrint(&label, "{t}{d}", .{ row.which, n }) catch unreachable;
        try out.print("| {s} | {d:.1} MiB | {d:.1} M | {s} | {d} | {s} | {s} | {d:.2} ± {d:.2} |\n", .{
            name, mib, @as(f64, @floatFromInt(n_params)) / 1e6, backend_name, threads, simd_name, text, s.mean, s.sd,
        });
    }
    try out.flush();
    if (bench.eng) |e| run_cmd.printCacheStats(e);

    var failed = false;
    if (o.min_pp) |min| if (pp.?.mean < min) {
        std.debug.print("FAIL: pp{d} {d:.2} t/s is below the minimum {d:.2}\n", .{ o.n_prompt, pp.?.mean, min });
        failed = true;
    };
    if (o.min_tg) |min| if (tg.?.mean < min) {
        std.debug.print("FAIL: tg{d} {d:.2} t/s is below the minimum {d:.2}\n", .{ o.n_gen, tg.?.mean, min });
        failed = true;
    };
    if (failed) std.process.exit(1);
}

test "statistics use the sample standard deviation" {
    const s = Stat.of(&.{ 2, 4, 4, 4, 5, 5, 7, 9 });
    try std.testing.expectApproxEqAbs(@as(f64, 5), s.mean, 1e-12);
    try std.testing.expectApproxEqAbs(@sqrt(@as(f64, 32.0 / 7.0)), s.sd, 1e-12);
    try std.testing.expectEqual(@as(f64, 0), Stat.of(&.{3}).sd);
}
