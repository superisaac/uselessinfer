//! The Metal backend of this build: metal.zig with `-Dmetal`, the stub (which cannot create one) without. The one
//! place that decides, so that no other file needs to know about the build option.
pub const impl = if (@import("build_options").metal) @import("metal.zig") else @import("stub.zig");
