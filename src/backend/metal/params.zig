//! The parameters of the kernels: one `extern struct` per kernel family, passed by value (`setBytes`), plus the MSL
//! text declaring the same structs and the dtype ids. The text is generated from these definitions, so the Zig and the
//! shader side cannot disagree about a layout. Every field is a 4-byte `u32`, `i32` or `f32` (or an array of them), so
//! neither language inserts padding; byte strides are `u32` too (the kernels widen them before multiplying).
const std = @import("std");
const DType = @import("../../core/dtype.zig").DType;

/// `add` and `act_mul`: `n` elements; `act` is 0 for silu and 1 for gelu.
pub const Elementwise = extern struct {
    n: u32,
    act: u32,
};

/// `get_rows`: gather `n_ids` rows of `ne0` elements from a table whose rows are `table_nb1` bytes apart, into rows
/// of `out_nb1` bytes.
pub const GetRows = extern struct {
    ne0: u32,
    n_ids: u32,
    table_nb1: u32,
    out_nb1: u32,
};

/// `rmsnorm`: rows of `n` elements; row `r` is `(d1, d2, d3)` with `r = d1 + ne1 * (d2 + ne2 * d3)`, found with the byte
/// strides of its tensor.
pub const Rmsnorm = extern struct {
    n: u32,
    ne1: u32,
    ne2: u32,
    x_nb1: u32,
    x_nb2: u32,
    x_nb3: u32,
    out_nb1: u32,
    out_nb2: u32,
    out_nb3: u32,
    eps: f32,
    has_weight: u32,
};

/// `kv_write`: `n_kv` heads of `hd` values per token, from `src` (`src_nb1` bytes between heads, `src_nb2` between
/// tokens) into the cache (`dst_nb1` between heads, `dst_nb2` between slots).
pub const KvWrite = extern struct {
    hd: u32,
    n_kv: u32,
    src_nb1: u32,
    src_nb2: u32,
    dst_nb1: u32,
    dst_nb2: u32,
};

/// The most rotated pairs of one head a rope op can have (a head dimension of 512).
pub const max_rope_pairs = 256;

/// `rope`: `n_pairs` pairs of each of `n_head` heads of q and `n_kv` heads of k, for `n_tok` tokens. The inverse
/// frequency of pair `i`, with the linear scale folded in, is `f_hi[i] + f_lo[i]` (an f64 split into two f32).
pub const Rope = extern struct {
    n_pairs: u32,
    /// 1 rotates (x[i], x[i + n_pairs]), 0 rotates (x[2i], x[2i + 1]).
    neox: u32,
    n_head: u32,
    n_kv: u32,
    q_nb1: u32,
    q_nb2: u32,
    k_nb1: u32,
    k_nb2: u32,
    f_hi: [max_rope_pairs]f32,
    f_lo: [max_rope_pairs]f32,
};

/// `mul_mv`: `out[t, o] = sum_i x[t, i] * w[o, i]` for `n_out` rows of `n_in` weights, `w_nb1` bytes apart, and the tokens
/// of a dispatch, whose rows of x and of out are `x_nb1` and `out_nb1` bytes apart.
pub const MulMv = extern struct {
    n_in: u32,
    n_out: u32,
    w_nb1: u32,
    x_nb1: u32,
    out_nb1: u32,
};

/// `mul_mm`: the same product for `n_tok` tokens at once, computed in tiles; `x_nb1` and `out_nb1` are multiples of 4.
pub const MulMm = extern struct {
    n_in: u32,
    n_out: u32,
    n_tok: u32,
    w_nb1: u32,
    x_nb1: u32,
    out_nb1: u32,
};

/// `attention`: `n_head` query heads over `n_kv` cache heads for `n_seqs` sequences; `max_blocks` is the row length of the
/// block table, `window` 0 means all keys. The strides are in bytes: `q_nb1` between heads of q, `q_nb2` between tokens,
/// `out_nb1` between rows of out, and the same for the K and V caches (between heads and between slots).
pub const Attention = extern struct {
    n_head: u32,
    n_kv: u32,
    n_seqs: u32,
    max_blocks: u32,
    block_size: u32,
    window: u32,
    q_nb1: u32,
    q_nb2: u32,
    out_nb1: u32,
    k_nb1: u32,
    k_nb2: u32,
    v_nb1: u32,
    v_nb2: u32,
    scale: f32,
    softcap: f32,
    /// Sequences with at least this many new tokens belong to `attention_mm`, the others to `attention` (0: all of them
    /// belong to `attention`).
    min_new: u32,
};

/// `moe_route`: `n_tok` rows of `n_expert` logits (`logits_nb1` bytes apart) to the `k` best of each, written to rows of
/// `ids` and `weights` (`ids_nb1` and `w_nb1` bytes apart); `norm` divides the weights by their sum.
pub const MoeRoute = extern struct {
    n_expert: u32,
    k: u32,
    n_tok: u32,
    logits_nb1: u32,
    ids_nb1: u32,
    w_nb1: u32,
    norm: u32,
    scale: f32,
};

/// `mul_mv_id`: pair `t * k + s` against the matrix of expert `ids[s, t]` of a stack `w_nb2` bytes apart. `x` has `n_x` rows
/// per token (1: every slot reads the first), `x_nb1` and `x_nb2` bytes between its rows and tokens; `out` is
/// `[n_out, k, n_tok]` with `out_nb1` and `out_nb2` between slots and tokens.
pub const MulMvId = extern struct {
    n_in: u32,
    n_out: u32,
    k: u32,
    n_x: u32,
    n_expert: u32,
    w_nb1: u32,
    w_nb2: u32,
    x_nb1: u32,
    x_nb2: u32,
    out_nb1: u32,
    out_nb2: u32,
    ids_nb1: u32,
};

/// `moe_map`: the pairs of `n_tok` tokens of `k` slots, grouped by expert.
pub const MoeMap = extern struct {
    n_expert: u32,
    k: u32,
    n_tok: u32,
    ids_nb1: u32,
};

/// `mul_mm_id`: the same product as `MulMvId` for the pairs `map` lists, in tiles.
pub const MulMmId = extern struct {
    n_in: u32,
    n_out: u32,
    k: u32,
    n_x: u32,
    n_expert: u32,
    w_nb1: u32,
    w_nb2: u32,
    x_nb1: u32,
    x_nb2: u32,
    out_nb1: u32,
    out_nb2: u32,
};

/// `moe_combine`: `n` elements of `n_tok` tokens from `k` slots (`y_nb1` and `y_nb2` bytes apart), their weights (`w_nb1`
/// between tokens), and the optional shared output.
pub const MoeCombine = extern struct {
    n: u32,
    k: u32,
    n_tok: u32,
    y_nb1: u32,
    y_nb2: u32,
    w_nb1: u32,
    out_nb1: u32,
    shared_nb1: u32,
    has_shared: u32,
};

/// Every parameter struct, for the generation of the shader declarations.
const all = .{ Elementwise, GetRows, Rmsnorm, KvWrite, Rope, MulMv, MulMm, Attention, MoeRoute, MulMvId, MoeMap, MulMmId, MoeCombine };

/// The name of a struct as the shaders know it: the last component of its Zig type name.
fn structName(comptime T: type) []const u8 {
    const full = @typeName(T);
    return full[(std.mem.lastIndexOfScalar(u8, full, '.') orelse return full) + 1 ..];
}

fn mslType(comptime T: type) []const u8 {
    return switch (T) {
        u32 => "uint",
        i32 => "int",
        f32 => "float",
        else => @compileError("kernel parameters are u32, i32 or f32, not " ++ @typeName(T)),
    };
}

/// The declaration of one field, `uint name` or `uint name[4]`.
fn mslField(comptime f: std.builtin.Type.StructField) []const u8 {
    return switch (@typeInfo(f.type)) {
        .array => |a| std.fmt.comptimePrint("{s} {s}[{d}]", .{ mslType(a.child), f.name, a.len }),
        else => mslType(f.type) ++ " " ++ f.name,
    };
}

/// The MSL declarations of all parameter structs.
pub const declarations: []const u8 = blk: {
    var s: []const u8 = "";
    for (all) |T| {
        s = s ++ "struct " ++ structName(T) ++ " {\n";
        for (@typeInfo(T).@"struct".fields) |f| s = s ++ "    " ++ mslField(f) ++ ";\n";
        s = s ++ "};\n\n";
    }
    break :blk s;
};

fn upper(comptime name: []const u8) []const u8 {
    var out: [name.len]u8 = undefined;
    for (name, 0..) |c, i| out[i] = std.ascii.toUpper(c);
    const result = out;
    return &result;
}

/// The function constants of the kernels: which specialization a pipeline is made for. The numbers are the constant
/// ids of the shaders (`FC_DTYPE` and so on are generated from this enum).
pub const Fc = enum(i32) {
    /// The element type of a table or weight matrix (get_rows, mul_mv, kv_write: the cache type).
    dtype = 0,
    /// Tokens in a dispatch of mul_mv.
    nt = 1,
    /// Rows per simdgroup in mul_mv.
    nr = 2,
    /// Element types of the K and V caches in attention.
    kdt = 3,
    vdt = 4,
    /// Head sizes of K and V in attention.
    dk = 5,
    dv = 6,
    /// Keys per tile in attention_mm.
    kt = 7,
};

/// One function constant and its value, as the shim takes them (so the layout is that of two i32).
pub const Const = extern struct {
    index: i32,
    value: i32,
};

pub fn fc(which: Fc, value: anytype) Const {
    return .{ .index = @intFromEnum(which), .value = @intCast(value) };
}

/// `#define FC_DTYPE 0` for every function constant.
pub const fc_defines: []const u8 = blk: {
    var s: []const u8 = "";
    for (@typeInfo(Fc).@"enum".fields) |f| s = s ++ std.fmt.comptimePrint("#define FC_{s} {d}\n", .{ upper(f.name), f.value });
    break :blk s ++ "\n";
};

/// `#define DT_Q8_0 4` for every dtype: the ids that function constants carry to the kernels.
pub const dtype_defines: []const u8 = blk: {
    var s: []const u8 = "";
    for (@typeInfo(DType).@"enum".fields) |f| s = s ++ std.fmt.comptimePrint("#define DT_{s} {d}\n", .{ upper(f.name), f.value });
    break :blk s ++ "\n";
};

/// A kernel per struct that writes back what it received, field by field (the test of the layouts): `echo_<Name>`
/// stores the size of the struct, then every field as 32-bit words.
pub const echo_kernels: []const u8 = blk: {
    var s: []const u8 = "";
    for (all) |T| {
        s = s ++ "kernel void echo_" ++ structName(T) ++ "(constant " ++ structName(T) ++ " &p [[buffer(0)]], device uint *out [[buffer(1)]]) {\n";
        s = s ++ "    uint k = 0;\n    out[k++] = sizeof(" ++ structName(T) ++ ");\n";
        for (@typeInfo(T).@"struct".fields) |f| switch (@typeInfo(f.type)) {
            .array => |a| s = s ++ std.fmt.comptimePrint("    for (uint i = 0; i < {d}; i++) out[k++] = as_type<uint>(p.{s}[i]);\n", .{ a.len, f.name }),
            else => s = s ++ "    out[k++] = as_type<uint>(p." ++ f.name ++ ");\n",
        };
        s = s ++ "}\n\n";
    }
    break :blk s;
};

/// The kernel names of `echo_kernels`, in the order of `all`.
pub const echo_names = blk: {
    var names: [all.len][:0]const u8 = undefined;
    for (all, 0..) |T, i| names[i] = "echo_" ++ structName(T);
    break :blk names;
};

/// The parameter structs as types, for the tests that walk them.
pub const types = all;

comptime {
    for (all) |T| {
        for (@typeInfo(T).@"struct".fields) |f| {
            const elem = switch (@typeInfo(f.type)) {
                .array => |a| a.child,
                else => f.type,
            };
            if (@sizeOf(elem) != 4) @compileError("parameter field " ++ f.name ++ " of " ++ @typeName(T) ++ " is not 4 bytes wide");
        }
        if (@typeInfo(T).@"struct".layout != .@"extern") @compileError(@typeName(T) ++ " must be an extern struct");
    }
}

test "function constants and dtypes get ids in the shaders" {
    try std.testing.expect(std.mem.indexOf(u8, fc_defines, "#define FC_DTYPE 0\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, fc_defines, "#define FC_DV 6\n") != null);
    try std.testing.expectEqual(@as(i32, 4), fc(.nr, 2).value + 2);
}

test "declarations list every struct with its fields in order" {
    try std.testing.expect(std.mem.indexOf(u8, declarations, "struct Elementwise {\n    uint n;\n    uint act;\n};") != null);
    try std.testing.expect(std.mem.indexOf(u8, declarations, "    float eps;\n    uint has_weight;\n};") != null);
    try std.testing.expect(std.mem.indexOf(u8, dtype_defines, "#define DT_Q8_0 4\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, dtype_defines, "#define DT_F32 0\n") != null);
}
