//! The engine on a thread of its own, and the queue between it and the threads that talk to clients. The engine is not
//! thread-safe: only this thread touches it. A connection thread hands over a `Job`, then waits for batches of events
//! (the tokens the engine sampled for it); one mutex guards the queue, the jobs' event lists and states, and the
//! snapshot of the engine's counters that `/metrics` reads. The engine's `step` runs with the mutex released.
//!
//! A job belongs to the thread that created it, but the engine thread keeps a pointer to it from `submit` until the job
//! is `done`: `finish` waits for that before the job's memory can go.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const engine = @import("../engine/engine.zig");
const kv_tier = @import("../kv/tier.zig");

pub const Event = engine.Event;

pub const State = enum { queued, running, done };

pub const Job = struct {
    prompt: []const u32,
    params: engine.RequestParams,
    // Below: guarded by the service's mutex.
    state: State = .queued,
    id: engine.RequestId = 0,
    /// Events the engine thread has appended and the connection thread has not taken yet.
    events: std.ArrayList(Event) = .empty,
    /// Set by the connection thread: the client has gone, or has what it wanted.
    cancel: bool = false,
    /// The engine refused the request or failed.
    err: ?anyerror = null,
};

/// What the engine looked like after its last step.
pub const Snapshot = struct {
    stats: engine.Stats = .{},
    tier: ?kv_tier.Stats = null,
    n_groups: u32 = 0,
    free_blocks: [4]u32 = @splat(0),
    total_blocks: [4]u32 = @splat(0),
    running: u32 = 0,
    waiting: u32 = 0,
};

/// Counters of the connection threads.
pub const Counters = struct {
    requests: std.atomic.Value(u64) = .init(0),
    errors: std.atomic.Value(u64) = .init(0),
    prompt_tokens: std.atomic.Value(u64) = .init(0),
    generated_tokens: std.atomic.Value(u64) = .init(0),
};

pub const Service = struct {
    gpa: Allocator,
    io: Io,
    eng: *engine.Engine,
    mutex: Io.Mutex = .init,
    /// The engine thread waits here for work.
    wake_engine: Io.Condition = .init,
    /// Connection threads wait here for events.
    wake_clients: Io.Condition = .init,
    pending: std.ArrayList(*Job) = .empty,
    /// Scratch of `admit`.
    dropped: std.ArrayList(*Job) = .empty,
    active: std.AutoHashMapUnmanaged(engine.RequestId, *Job) = .empty,
    quit: bool = false,
    /// The engine failed for good: every request is refused with this.
    broken: ?anyerror = null,
    snapshot: Snapshot = .{},
    counters: Counters = .{},
    thread: ?std.Thread = null,

    /// Start the engine thread. `eng` stays owned by the caller, who must not touch it before `destroy`.
    pub fn create(gpa: Allocator, io: Io, eng: *engine.Engine) !*Service {
        const s = try gpa.create(Service);
        errdefer gpa.destroy(s);
        s.* = .{ .gpa = gpa, .io = io, .eng = eng };
        s.thread = try std.Thread.spawn(.{ .stack_size = 4 << 20 }, loop, .{s});
        return s;
    }

    /// Stop the engine thread; requests still in flight end with `error.Stopping`, and new ones are refused. The service
    /// stays valid (connection threads that are still around can ask it things and get an answer of "no").
    pub fn shutdown(s: *Service) void {
        s.mutex.lockUncancelable(s.io);
        s.quit = true;
        s.wake_engine.broadcast(s.io);
        s.mutex.unlock(s.io);
        if (s.thread) |t| t.join();
        s.thread = null;
    }

    /// `shutdown`, then free everything: no connection thread may be using the service any more.
    pub fn destroy(s: *Service) void {
        s.shutdown();
        s.pending.deinit(s.gpa);
        s.dropped.deinit(s.gpa);
        s.active.deinit(s.gpa);
        s.gpa.destroy(s);
    }

    // ---- the connection threads' side ----

    /// Queue `job`; from now on the engine thread may refer to it, until `finish`.
    pub fn submit(s: *Service, job: *Job) error{ Unavailable, OutOfMemory }!void {
        s.mutex.lockUncancelable(s.io);
        defer s.mutex.unlock(s.io);
        if (s.broken != null or s.quit) return error.Unavailable;
        try s.pending.append(s.gpa, job);
        s.wake_engine.signal(s.io);
    }

    /// Wait until the job has new events or is done; move the events to the end of `batch` (grown with `gpa`). True when
    /// the job is done (everything it produced is in `batch` by now).
    pub fn wait(s: *Service, job: *Job, batch: *std.ArrayList(Event), gpa: Allocator) Allocator.Error!bool {
        s.mutex.lockUncancelable(s.io);
        defer s.mutex.unlock(s.io);
        while (job.events.items.len == 0 and job.state != .done) s.wake_clients.waitUncancelable(s.io, &s.mutex);
        try batch.appendSlice(gpa, job.events.items);
        job.events.clearRetainingCapacity();
        return job.state == .done;
    }

    /// The client does not want more: the engine drops the request.
    pub fn cancel(s: *Service, job: *Job) void {
        s.mutex.lockUncancelable(s.io);
        defer s.mutex.unlock(s.io);
        if (job.state == .done or job.cancel) return;
        job.cancel = true;
        s.wake_engine.signal(s.io);
    }

    /// Cancel the job if it is still running, wait until the engine thread has let go of it, and free what it holds.
    pub fn finish(s: *Service, job: *Job) void {
        s.mutex.lockUncancelable(s.io);
        defer s.mutex.unlock(s.io);
        if (job.state == .queued and !job.cancel and !s.isPending(job)) {
            // Never submitted.
        } else {
            if (job.state != .done and !job.cancel) {
                job.cancel = true;
                s.wake_engine.signal(s.io);
            }
            while (job.state != .done) s.wake_clients.waitUncancelable(s.io, &s.mutex);
        }
        job.events.deinit(s.gpa);
    }

    fn isPending(s: *const Service, job: *const Job) bool {
        return std.mem.indexOfScalar(*Job, s.pending.items, @constCast(job)) != null;
    }

    pub fn snap(s: *Service) Snapshot {
        s.mutex.lockUncancelable(s.io);
        defer s.mutex.unlock(s.io);
        return s.snapshot;
    }

    // ---- the engine thread ----

    fn complete(s: *Service, job: *Job, err: ?anyerror) void {
        job.err = err;
        job.state = .done;
        _ = s.active.remove(job.id);
    }

    /// With the mutex held: queued jobs go to the engine; cancelled ones leave it.
    fn admit(s: *Service) void {
        for (s.pending.items) |job| {
            if (job.cancel) {
                job.state = .done;
                continue;
            }
            if (s.eng.add(job.prompt, job.params)) |id| {
                job.id = id;
                job.state = .running;
                s.active.put(s.gpa, id, job) catch {
                    _ = s.eng.abort(id) catch {};
                    job.err = error.OutOfMemory;
                    job.state = .done;
                };
            } else |err| {
                job.err = err;
                job.state = .done;
            }
        }
        s.pending.clearRetainingCapacity();
        // Jobs whose client has gone (or has stopped listening): the engine drops them.
        s.dropped.clearRetainingCapacity();
        var it = s.active.valueIterator();
        while (it.next()) |job| {
            if (job.*.cancel) s.dropped.append(s.gpa, job.*) catch {};
        }
        for (s.dropped.items) |job| {
            _ = s.eng.abort(job.id) catch {};
            s.complete(job, null);
        }
        s.wake_clients.broadcast(s.io);
    }

    /// With the mutex held: hand the tokens of the step that just ran to their jobs.
    fn deliver(s: *Service) void {
        for (s.eng.events()) |ev| {
            const job = s.active.get(ev.id) orelse continue;
            job.events.append(s.gpa, ev) catch {
                _ = s.eng.abort(ev.id) catch {};
                s.complete(job, error.OutOfMemory);
                continue;
            };
            if (ev.finish != null) s.complete(job, null);
        }
        s.wake_clients.broadcast(s.io);
    }

    fn failAll(s: *Service, err: anyerror) void {
        s.broken = err;
        for (s.pending.items) |job| {
            job.err = err;
            job.state = .done;
        }
        s.pending.clearRetainingCapacity();
        var it = s.active.valueIterator();
        while (it.next()) |job| {
            job.*.err = err;
            job.*.state = .done;
        }
        s.active.clearRetainingCapacity();
        s.wake_clients.broadcast(s.io);
    }

    fn takeSnapshot(s: *Service) void {
        const e = s.eng;
        var snap_: Snapshot = .{ .stats = e.stats(), .tier = e.tierStats(), .n_groups = @intCast(e.plan.groups.len) };
        for (e.plan.groups, 0..) |g, i| {
            snap_.total_blocks[i] = g.n_blocks;
            snap_.free_blocks[i] = e.mgr.freeBlocks(i);
        }
        snap_.running = @intCast(e.sched.running.items.len);
        snap_.waiting = @intCast(e.sched.nWaiting());
        s.snapshot = snap_;
    }

    fn loop(s: *Service) void {
        s.mutex.lockUncancelable(s.io);
        defer s.mutex.unlock(s.io);
        s.takeSnapshot();
        while (true) {
            if (s.quit) {
                s.failAll(error.Stopping);
                return;
            }
            s.admit();
            if (!s.eng.hasWork()) {
                s.takeSnapshot();
                // Idle: let the persistent tier catch up with what was cached, without holding anyone up.
                s.mutex.unlock(s.io);
                const saved = s.eng.flushCache(4);
                s.mutex.lockUncancelable(s.io);
                if (saved > 0) continue;
                if (!s.quit and s.pending.items.len == 0) s.wake_engine.waitUncancelable(s.io, &s.mutex);
                continue;
            }
            s.mutex.unlock(s.io);
            const result = s.eng.step();
            s.mutex.lockUncancelable(s.io);
            if (result) |_| s.deliver() else |err| {
                s.failAll(err);
                return;
            }
            s.takeSnapshot();
        }
    }
};
