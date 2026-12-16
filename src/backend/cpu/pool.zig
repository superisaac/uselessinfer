//! A fork-join thread pool with one primitive, `parallelFor`. The calling thread takes part in the work, chunks
//! are claimed dynamically (so a worker that is slow, for example on an efficiency core, only costs the chunks it
//! did not get to), idle workers poll for a short while and then park on a futex, and the dispatcher only enters
//! the kernel to wake workers when some are actually parked. While the pool is held (`hold`, around a whole step
//! of the model) the workers poll without parking: waking a parked thread costs tens of microseconds on macOS,
//! about as much as a small matmul, and a step has hundreds of parallel regions.
const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const Atomic = std.atomic.Value;

/// Apple silicon has 128-byte cache lines; the hot atomics are padded so that they do not share one.
const line = 128;

/// An idle worker polls for new work this many times before it parks. Inside a step the next job follows within
/// microseconds, so this only has to bridge the serial parts between two parallel regions.
const spin_iterations = 4096;

pub const max_threads = 64;

pub const Pool = struct {
    gpa: Allocator,
    io: std.Io,
    workers: []std.Thread,

    /// The unclaimed work of the current job as one word: the chunk count in the high half and the next chunk
    /// in the low half. A claim is one `fetchAdd` on the whole word: the chunk it got is valid for the job that the
    /// word described at that moment, even for a worker that slept through earlier jobs, and a claim past the end
    /// only advances the low half, which a new job overwrites. Workers fetch this line to claim, so the job
    /// itself sits in the same line.
    cursor: Atomic(u64) align(line) = .init(0),
    /// The current job. Written by the dispatcher while no job is running, read by whoever claimed a chunk.
    call: *const fn (*const anyopaque, usize) void = undefined,
    ctx: *const anyopaque = undefined,
    /// Chunks of the current job that have finished; threads add the chunks they ran once, when they run out.
    done: Atomic(u32) align(line) = .init(0),
    /// Bumped on every publication; the word that parked workers wait on.
    signal: Atomic(u32) align(line) = .init(0),
    /// Workers that are parked or about to park.
    parked: Atomic(u32) = .init(0),
    /// Number of `hold`s that have not been released: workers poll instead of parking while it is not zero.
    held: Atomic(u32) = .init(0),
    quit: Atomic(bool) = .init(false),

    /// Create a pool of `n_threads` threads in total, the calling one included; 1 runs everything inline.
    pub fn init(gpa: Allocator, io: std.Io, n_threads: u32) !*Pool {
        const total_threads = std.math.clamp(n_threads, 1, max_threads);
        const p = try gpa.create(Pool);
        errdefer gpa.destroy(p);
        const workers = try gpa.alloc(std.Thread, total_threads - 1);
        errdefer gpa.free(workers);
        p.* = .{ .gpa = gpa, .io = io, .workers = workers };
        var started: usize = 0;
        errdefer p.stop(started);
        while (started < workers.len) : (started += 1) {
            workers[started] = try std.Thread.spawn(.{ .stack_size = 1 << 20 }, workerMain, .{p});
        }
        return p;
    }

    pub fn deinit(p: *Pool) void {
        p.stop(p.workers.len);
        const gpa = p.gpa;
        gpa.free(p.workers);
        gpa.destroy(p);
    }

    /// Tell the first `started` workers to quit and wait for them.
    fn stop(p: *Pool, started: usize) void {
        p.quit.store(true, .seq_cst);
        _ = p.signal.fetchAdd(1, .seq_cst);
        p.io.futexWake(u32, &p.signal.raw, std.math.maxInt(u32));
        for (p.workers[0..started]) |t| t.join();
    }

    /// Keep the workers awake until the matching `release`: they poll for work instead of parking, and the ones
    /// that are parked now are woken. Use it around a run of `parallelFor`s that follow each other closely.
    pub fn hold(p: *Pool) void {
        _ = p.held.fetchAdd(1, .seq_cst);
        _ = p.signal.fetchAdd(1, .seq_cst);
        if (p.parked.load(.seq_cst) != 0) p.io.futexWake(u32, &p.signal.raw, std.math.maxInt(u32));
    }

    pub fn release(p: *Pool) void {
        const before = p.held.fetchSub(1, .seq_cst);
        std.debug.assert(before != 0);
    }

    /// Threads taking part in a job, the caller included.
    pub fn nThreads(p: *const Pool) u32 {
        return @intCast(p.workers.len + 1);
    }

    /// Call `body(ctx, chunk)` once for every `chunk` in `0..n_chunks`, spread over the threads of the pool, and
    /// return when all calls have returned. `ctx` is passed by value, so it is normally a small struct of
    /// pointers. Must not be called from inside `body` or from two threads at once.
    pub fn parallelFor(p: *Pool, n_chunks: usize, ctx: anytype, comptime body: fn (@TypeOf(ctx), usize) void) void {
        if (p.workers.len == 0 or n_chunks <= 1) {
            for (0..n_chunks) |chunk| body(ctx, chunk);
            return;
        }
        std.debug.assert(n_chunks <= std.math.maxInt(u32));
        const Ctx = @TypeOf(ctx);
        const Thunk = struct {
            fn call(erased: *const anyopaque, chunk: usize) void {
                const c: *const Ctx = @ptrCast(@alignCast(erased));
                body(c.*, chunk);
            }
        };
        const local = ctx;
        const n: u32 = @intCast(n_chunks);
        p.call = Thunk.call;
        p.ctx = &local;
        p.done.store(0, .monotonic);
        p.cursor.store(pack(n, 0), .seq_cst);
        _ = p.signal.fetchAdd(1, .seq_cst);
        if (p.parked.load(.seq_cst) != 0) p.io.futexWake(u32, &p.signal.raw, std.math.maxInt(u32));
        p.work();
        // Every chunk is claimed by now; wait for the ones that other threads are still running.
        while (p.done.load(.acquire) != n) std.atomic.spinLoopHint();
    }

    fn work(p: *Pool) void {
        var ran: u32 = 0;
        while (p.claim()) |chunk| {
            p.call(p.ctx, chunk);
            ran += 1;
        }
        if (ran != 0) _ = p.done.fetchAdd(ran, .release);
    }

    /// The next chunk of the current job, or null when all are claimed.
    fn claim(p: *Pool) ?u32 {
        const cur = p.cursor.fetchAdd(1, .acq_rel);
        return if (next(cur) < count(cur)) next(cur) else null;
    }

    fn hasWork(p: *Pool) bool {
        const cur = p.cursor.load(.seq_cst);
        return next(cur) < count(cur);
    }

    fn park(p: *Pool) void {
        // parked++ before the last look at the cursor pairs with the dispatcher's publish-then-look-at-parked:
        // one of the two sides sees the other, so the wake-up cannot be lost. A signal bumped in between makes
        // the wait return at once.
        _ = p.parked.fetchAdd(1, .seq_cst);
        const seen = p.signal.load(.seq_cst);
        if (!p.hasWork() and !p.quit.load(.seq_cst) and p.held.load(.seq_cst) == 0) {
            p.io.futexWaitUncancelable(u32, &p.signal.raw, seen);
        }
        _ = p.parked.fetchSub(1, .seq_cst);
    }
};

fn pack(n: u32, next_chunk: u32) u64 {
    return (@as(u64, n) << 32) | next_chunk;
}

fn count(cursor: u64) u32 {
    return @intCast(cursor >> 32);
}

fn next(cursor: u64) u32 {
    return @truncate(cursor);
}

fn workerMain(p: *Pool) void {
    while (true) {
        p.work();
        var spins: u32 = 0;
        while (!p.hasWork()) {
            if (p.quit.load(.acquire)) return;
            if (spins < spin_iterations or p.held.load(.monotonic) != 0) {
                spins +|= 1;
                std.atomic.spinLoopHint();
            } else {
                p.park();
                spins = 0;
            }
        }
    }
}

/// Threads worth using on this machine: the performance cores where the OS tells them apart from the
/// efficiency cores (Apple silicon), else every logical CPU.
pub fn defaultThreads() u32 {
    if (builtin.os.tag == .macos) {
        var n: c_int = 0;
        var len: usize = @sizeOf(c_int);
        if (std.c.sysctlbyname("hw.perflevel0.physicalcpu", &n, &len, null, 0) == 0 and n > 0) return @min(@as(u32, @intCast(n)), max_threads);
    }
    const n = std.Thread.getCpuCount() catch 1;
    return @intCast(@min(n, max_threads));
}

const testing = std.testing;

/// Busy-wait, so that parked workers have time to park.
fn pause(io: std.Io, ns: i64) void {
    const start = std.Io.Timestamp.now(io, .awake);
    while (start.durationTo(std.Io.Timestamp.now(io, .awake)).toNanoseconds() < ns) std.atomic.spinLoopHint();
}

const Counts = struct {
    hits: []Atomic(u32),

    fn hit(c: Counts, chunk: usize) void {
        _ = c.hits[chunk].fetchAdd(1, .monotonic);
    }
};

test "every chunk runs exactly once" {
    for ([_]u32{ 1, 2, 4 }) |threads| {
        const pool = try Pool.init(testing.allocator, testing.io, threads);
        defer pool.deinit();
        try testing.expectEqual(threads, pool.nThreads());
        for ([_]usize{ 0, 1, 2, 3, 7, 64, 1000 }) |n| {
            const hits = try testing.allocator.alloc(Atomic(u32), n);
            defer testing.allocator.free(hits);
            for (hits) |*h| h.* = .init(0);
            pool.parallelFor(n, Counts{ .hits = hits }, Counts.hit);
            for (hits) |*h| try testing.expectEqual(@as(u32, 1), h.load(.monotonic));
        }
    }
}

const Sum = struct {
    total: *Atomic(u64),
    data: []const u32,

    fn add(s: Sum, chunk: usize) void {
        _ = s.total.fetchAdd(s.data[chunk], .monotonic);
    }
};

test "many back-to-back jobs, results visible to the caller" {
    const pool = try Pool.init(testing.allocator, testing.io, 4);
    defer pool.deinit();
    var data: [37]u32 = undefined;
    for (&data, 0..) |*d, i| d.* = @intCast(i * i + 1);
    var want: u64 = 0;
    for (data) |d| want += d;
    for (0..5000) |_| {
        var total: Atomic(u64) = .init(0);
        pool.parallelFor(data.len, Sum{ .total = &total, .data = &data }, Sum.add);
        try testing.expectEqual(want, total.load(.monotonic));
    }
}

const Square = struct {
    out: []u32,

    fn run(s: Square, chunk: usize) void {
        s.out[chunk] = @intCast(chunk * chunk);
    }
};

test "workers that parked between jobs still get woken" {
    const pool = try Pool.init(testing.allocator, testing.io, 4);
    defer pool.deinit();
    var out: [200]u32 = undefined;
    for (0..20) |round| {
        @memset(&out, 0);
        pool.parallelFor(out.len, Square{ .out = &out }, Square.run);
        for (out, 0..) |v, i| try testing.expectEqual(@as(u32, @intCast(i * i)), v);
        // Long enough that the workers give up polling and park, then the next job must wake them.
        if (round % 4 == 0) pause(testing.io, 3_000_000);
    }
}

test "a held pool keeps its workers polling, and releasing lets them park again" {
    const pool = try Pool.init(testing.allocator, testing.io, 4);
    defer pool.deinit();
    var out: [64]u32 = undefined;
    // Workers that are parked when the hold starts must be woken by it.
    pause(testing.io, 3_000_000);
    pool.hold();
    for (0..50) |round| {
        @memset(&out, 0);
        pool.parallelFor(out.len, Square{ .out = &out }, Square.run);
        for (out, 0..) |v, i| try testing.expectEqual(@as(u32, @intCast(i * i)), v);
        if (round % 10 == 0) pause(testing.io, 3_000_000); // a long serial gap inside the hold
    }
    pool.hold(); // holds nest
    pool.release();
    pool.release();
    pause(testing.io, 3_000_000);
    for (0..5) |_| {
        @memset(&out, 0);
        pool.parallelFor(out.len, Square{ .out = &out }, Square.run);
        for (out, 0..) |v, i| try testing.expectEqual(@as(u32, @intCast(i * i)), v);
    }
}

test "a pool of one runs inline and a pool can be created and dropped repeatedly" {
    const one = try Pool.init(testing.allocator, testing.io, 1);
    defer one.deinit();
    var out: [5]u32 = undefined;
    one.parallelFor(out.len, Square{ .out = &out }, Square.run);
    try testing.expectEqualSlices(u32, &.{ 0, 1, 4, 9, 16 }, &out);
    for (0..20) |_| {
        const p = try Pool.init(testing.allocator, testing.io, 3);
        p.parallelFor(out.len, Square{ .out = &out }, Square.run);
        p.deinit();
    }
}

test "the default thread count is sane" {
    const n = defaultThreads();
    try testing.expect(n >= 1 and n <= max_threads);
}
