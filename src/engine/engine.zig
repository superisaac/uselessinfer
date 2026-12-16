//! Generation machinery above the model: the runner (one sequence for now) and the sampler.
pub const runner = @import("runner.zig");
pub const sampler = @import("sampler.zig");

pub const Runner = runner.Runner;
pub const Sampler = sampler.Sampler;

test {
    _ = runner;
    _ = sampler;
}
