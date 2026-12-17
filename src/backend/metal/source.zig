//! The text of the shader library: the MSL header, the generated declarations (dtype ids, parameter structs) and the
//! kernel files, in the order the kernels need each other. Compiled as one unit when the first op runs.
const params = @import("params.zig");

pub const text: []const u8 = "#include <metal_stdlib>\nusing namespace metal;\n\n" ++
    params.dtype_defines ++
    params.fc_defines ++
    params.declarations ++
    @embedFile("kernels/common.metal") ++ "\n" ++
    @embedFile("kernels/elementwise.metal") ++ "\n" ++
    @embedFile("kernels/norm_rope.metal") ++ "\n" ++
    @embedFile("kernels/matmul.metal") ++ "\n" ++
    @embedFile("kernels/moe.metal") ++ "\n" ++
    @embedFile("kernels/attention.metal") ++ "\n" ++
    @embedFile("kernels/attention_mm.metal");

/// The same with the layout echo kernels appended, for the test that compares the two sides of the parameter structs.
pub const text_with_echo: []const u8 = text ++ "\n" ++ params.echo_kernels;
