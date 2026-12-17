//! The options of the Metal backend, shared by the backend and by the stub of a build without `-Dmetal` so that the two
//! cannot drift apart.
pub const Options = struct {
    /// The largest buffer to create or wrap, in bytes; 0 means the device's limit. A small value lets tests
    /// exercise the splitting of large mappings without gigabytes of memory.
    max_buffer_bytes: usize = 0,
    /// Whether to use the matrix units for products of many tokens (`mul_mm`): null asks the device, false makes every
    /// product run on the vector kernel (what a GPU without matrix units does; tests use it to cover that path).
    simdgroup_matrix: ?bool = null,
    /// Whether the dispatches of a step may overlap, with a barrier only between ops that depend on each other: null
    /// says yes unless the environment has USELESSINFER_METAL_SERIAL (the way to find out whether a wrong result comes
    /// from a missing barrier); false runs them one after another.
    concurrent: ?bool = null,
    /// From how many (token, slot) pairs per expert, on average, a `matmul_id` with scratch groups the pairs by expert and
    /// multiplies in tiles instead of running one matrix-vector product per pair. A tile is 32 pairs wide and costs the same
    /// when it is mostly empty, so the tiles pay off only when the experts are busy: measured on OLMoE (64 experts, 8 used)
    /// the two cost the same at about 90 tokens, 11 pairs per expert. Tests set 0 to run every case on the tiles.
    moe_mm_min_pairs: u32 = 11,
};
