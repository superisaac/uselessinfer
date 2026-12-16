//! The `bench` command: prompt-processing and generation throughput, measured the way llama-bench does it
//! (one batch of random tokens for pp, single-token steps from an empty cache for tg), so that the numbers can
//! be compared with `llama-bench -p 512 -n 128`. The `--min-*` options turn it into a regression check.
const std = @import("std");
const lib = @import("uselessinfer");
const args_util = @import("args.zig");

const Args = args_util.Args;
const fail = args_util.fail;

pub const usage =
    \\Usage: uselessinfer bench -m <model.gguf> [options]
    \\
    \\  -m, --model <path>        GGUF model (required)
    \\  -p, --n-prompt <n>        tokens in the prompt-processing test (default 512; 0 skips it)
    \\  -n, --n-gen <n>           tokens in the generation test (default 128; 0 skips it)
    \\  -r, --repetitions <n>     repetitions of each test (default 3)
    \\  -b, --batch-size <n>      prompt tokens evaluated per step (default 512)
    \\  -t, --threads <n>         threads (default: the performance cores of this machine)
    \\      --simd <on|off>       vector kernels (default on)
    \\      --profile             print the time spent in each kind of op (of the last repetition)
    \\      --min-pp <t/s>        exit with status 1 when the prompt-processing mean is lower
    \\      --min-tg <t/s>        the same for generation
    \\  -h, --help                show this help
    \\
;

const Options = struct {
    model: ?[]const u8 = null,
    n_prompt: u32 = 512,
    n_gen: u32 = 128,
    reps: u32 = 3,
    batch: u32 = 512,
    threads: u32 = 0,
    simd: bool = true,
    profile: bool = false,
    min_pp: ?f32 = null,
    min_tg: ?f32 = null,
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
        } else if (args_util.is(arg, "-t", "--threads")) {
            o.threads = a.int(u32, arg);
        } else if (args_util.is(arg, "", "--simd")) {
            o.simd = a.onOff(arg);
        } else if (args_util.is(arg, "", "--profile")) {
            o.profile = true;
        } else if (args_util.is(arg, "", "--min-pp")) {
            o.min_pp = a.float(arg);
        } else if (args_util.is(arg, "", "--min-tg")) {
            o.min_tg = a.float(arg);
        } else {
            fail("bench: unknown option '{s}' (try bench --help)", .{arg});
        }
    }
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
fn printProfile(be: lib.backend.Backend, test_name: []const u8, total: f64) void {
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
    const be = try lib.cpu.createWith(gpa, io, .{ .threads = o.threads, .simd = o.simd, .profile = o.profile });
    defer be.deinit();
    const threads = lib.cpu.resolveThreads(o.threads);
    var diag: lib.diag.Diag = .{};
    var model = lib.model.Model.load(gpa, be, &file, &diag) catch |err|
        fail("cannot load '{s}': {t}: {s}", .{ path, err, diag.text() });
    defer model.deinit();

    var n_params: u64 = 0;
    for (file.tensors) |t| n_params += t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3];

    // The tests run from an empty cache, one after the other, so one context serves both.
    const n_ctx = @max(o.n_prompt, o.n_gen + 1);
    var runner = lib.engine.Runner.init(gpa, be, model.decoder(), .{ .n_ctx = n_ctx, .max_batch = o.batch }) catch |err|
        fail("cannot set up the runner: {t}", .{err});
    defer runner.deinit();

    // Random token ids, as llama-bench uses; the cost of a step does not depend on which ones.
    const ids = try gpa.alloc(u32, @max(o.n_prompt, o.n_gen));
    defer gpa.free(ids);
    var prng = std.Random.DefaultPrng.init(0x5eed);
    for (ids) |*id| id.* = prng.random().uintLessThan(u32, model.nVocab());

    // Warm-up: the first step faults in the mapped weights and sizes the backend's scratch memory.
    _ = runner.eval(ids[0..@min(ids.len, 8)]) catch |err| fail("evaluation failed: {t}", .{err});

    const rates = try gpa.alloc(f64, o.reps);
    defer gpa.free(rates);

    var pp: ?Stat = null;
    if (o.n_prompt > 0) {
        for (rates, 1..) |*rate, rep| {
            runner.reset();
            if (lib.cpu.profile(be)) |prof| prof.reset();
            const t0 = std.Io.Timestamp.now(io, .awake);
            _ = runner.eval(ids[0..o.n_prompt]) catch |err| fail("evaluation failed: {t}", .{err});
            const elapsed = seconds(t0.durationTo(std.Io.Timestamp.now(io, .awake)));
            rate.* = @as(f64, @floatFromInt(o.n_prompt)) / elapsed;
            std.debug.print("pp{d} run {d}/{d}: {d:.2} t/s\n", .{ o.n_prompt, rep, o.reps, rate.* });
            if (rep == o.reps) printProfile(be, "pp", elapsed);
        }
        pp = Stat.of(rates);
    }
    var tg: ?Stat = null;
    if (o.n_gen > 0) {
        for (rates, 1..) |*rate, rep| {
            runner.reset();
            if (lib.cpu.profile(be)) |prof| prof.reset();
            const t0 = std.Io.Timestamp.now(io, .awake);
            for (0..o.n_gen) |i| _ = runner.eval(ids[i..][0..1]) catch |err| fail("evaluation failed: {t}", .{err});
            const elapsed = seconds(t0.durationTo(std.Io.Timestamp.now(io, .awake)));
            rate.* = @as(f64, @floatFromInt(o.n_gen)) / elapsed;
            std.debug.print("tg{d} run {d}/{d}: {d:.2} t/s\n", .{ o.n_gen, rep, o.reps, rate.* });
            if (rep == o.reps) printProfile(be, "tg", elapsed);
        }
        tg = Stat.of(rates);
    }

    const mib = @as(f64, @floatFromInt(model.weights.nbytes())) / (1 << 20);
    const name = std.fs.path.basename(path);
    const simd_name = if (o.simd and lib.build_options.simd) "on" else "off";
    try out.writeAll("| model | size | params | threads | simd | test | t/s |\n|---|---:|---:|---:|---|---|---:|\n");
    if (pp) |s| try out.print("| {s} | {d:.1} MiB | {d:.1} M | {d} | {s} | pp{d} | {d:.2} ± {d:.2} |\n", .{ name, mib, @as(f64, @floatFromInt(n_params)) / 1e6, threads, simd_name, o.n_prompt, s.mean, s.sd });
    if (tg) |s| try out.print("| {s} | {d:.1} MiB | {d:.1} M | {d} | {s} | tg{d} | {d:.2} ± {d:.2} |\n", .{ name, mib, @as(f64, @floatFromInt(n_params)) / 1e6, threads, simd_name, o.n_gen, s.mean, s.sd });
    try out.flush();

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
