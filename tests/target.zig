//! The backends the end-to-end tests run on, and what each of them promises about its results.
const std = @import("std");
const lib = @import("uselessinfer");

const Allocator = std.mem.Allocator;
const fixture = lib.model.fixture;

pub const Target = enum {
    cpu,
    metal,

    /// A backend of this kind; `error.SkipZigTest` where the machine has none. `threads` is for the CPU.
    pub fn open(t: Target, gpa: Allocator, threads: u32) !lib.backend.Backend {
        return switch (t) {
            .cpu => lib.cpu.createWith(gpa, std.testing.io, .{ .threads = threads }),
            .metal => lib.metal.create(gpa, .{}) catch |err| switch (err) {
                error.Unsupported => error.SkipZigTest,
                else => err,
            },
        };
    }

    /// A generated model on a backend of this kind.
    pub fn load(t: Target, gpa: Allocator, opts: fixture.Options, threads: u32) !*fixture.Loaded {
        return fixture.Loaded.initOn(gpa, opts, try t.open(gpa, threads));
    }

    /// The thread counts worth testing: the GPU has no such setting.
    pub fn threadCounts(t: Target) []const u32 {
        return switch (t) {
            .cpu => &.{ 1, 3 },
            .metal => &.{1},
        };
    }

    /// Whether the oracles round the activations that meet an integer-kernel weight to its activation format (as the
    /// CPU's kernels do) or keep them in f32 (as the GPU's do).
    pub fn quantizeActs(t: Target) bool {
        return t == .cpu;
    }

    /// How far the logits of a request may move, as a fraction of the largest logit, when it is batched differently
    /// (beside other requests, in other chunks, recomputed after a preemption): 0 is bit for bit. The CPU gives a token
    /// the same arithmetic wherever it runs; the GPU sums in an order that depends on how many tokens share a step
    /// (a vector kernel for a few, a matrix kernel for many), so its logits differ in the last bits, and where that
    /// moves a K or V element across a rounding boundary of a half-precision or quantized cache, by a little more
    /// (measured: 1e-6 typically, 8e-5 at most over thousands of rows).
    pub fn batchTol(t: Target) f32 {
        return switch (t) {
            .cpu => 0,
            .metal => 5e-4,
        };
    }

    /// How far the logits of the model may be from the f64 oracle's: the same rounding of the cache is the reason the
    /// GPU, which does not quantize activations, is no closer than 1e-4 in the worst case (5e-7 with f32 caches).
    pub fn oracleTol(t: Target) f32 {
        return switch (t) {
            .cpu => 1e-3,
            .metal => 5e-4,
        };
    }
};
