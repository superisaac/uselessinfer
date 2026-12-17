// get_rows, act_mul and add. One element per thread; all the tensors are contiguous f32 unless said otherwise.

// out[:, i] = table[:, ids[i]] dequantized to f32. Grid: (ceil(ne0 / 256), n_ids), 256 threads, one element each.
kernel void get_rows(
        device const uchar *table [[buffer(0)]],
        device const int *ids [[buffer(1)]],
        device uchar *out [[buffer(2)]],
        constant GetRows &p [[buffer(3)]],
        uint2 gid [[threadgroup_position_in_grid]],
        uint2 tid [[thread_position_in_threadgroup]]) {
    const uint col = gid.x * 256 + tid.x;
    if (col >= p.ne0) return;
    device const uchar *row = table + ulong(ids[gid.y]) * p.table_nb1;
    ((device float *)(out + ulong(gid.y) * p.out_nb1))[col] = load_elem(DTYPE, row, col);
}

// out = act(gate) * up, with silu or the tanh form of gelu.
kernel void act_mul(
        device const float *gate [[buffer(0)]],
        device const float *up [[buffer(1)]],
        device float *out [[buffer(2)]],
        constant Elementwise &p [[buffer(3)]],
        uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    const float g = gate[i];
    float a;
    if (p.act == 0) {
        a = g / (1.0f + exp(-g));
    } else {
        a = 0.5f * g * (1.0f + tanh(0.7978845608028654f * (g + 0.044715f * g * g * g)));
    }
    out[i] = a * up[i];
}

// out = a + b; `out` may be `a` or `b` (each thread touches only its own element).
kernel void add(
        device const float *a [[buffer(0)]],
        device const float *b [[buffer(1)]],
        device float *out [[buffer(2)]],
        constant Elementwise &p [[buffer(3)]],
        uint i [[thread_position_in_grid]]) {
    if (i < p.n) out[i] = a[i] + b[i];
}
