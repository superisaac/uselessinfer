//! Helpers shared by the CPU kernels.
const std = @import("std");
const backend = @import("../backend.zig");

pub const Error = backend.Error;
pub const Op = backend.Op;

/// The payload struct of op variant `name`.
pub fn Payload(comptime name: []const u8) type {
    return @FieldType(Op, name);
}

pub fn require(ok: bool) Error!void {
    if (!ok) return error.InvalidArgument;
}

/// Largest head dimension the attention kernel keeps in stack accumulators.
pub const max_head_dim = 512;
