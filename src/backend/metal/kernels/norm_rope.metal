// RMS normalization (and, further down, rotary embeddings).

// out = x / rms(x) * w for one row per threadgroup. `x` and `out` may be the same memory: a thread writes only the
// elements it read, after the whole row has been summed.
kernel void rmsnorm(
        device const uchar *x [[buffer(0)]],
        device const float *w [[buffer(1)]],
        device uchar *out [[buffer(2)]],
        constant Rmsnorm &p [[buffer(3)]],
        uint row [[threadgroup_position_in_grid]],
        uint tid [[thread_position_in_threadgroup]],
        uint n_threads [[threads_per_threadgroup]]) {
    threadgroup float shared[32];
    const uint d1 = row % p.ne1;
    const uint r = row / p.ne1;
    const uint d2 = r % p.ne2;
    const uint d3 = r / p.ne2;
    device const float *src = (device const float *)(x + ulong(d1) * p.x_nb1 + ulong(d2) * p.x_nb2 + ulong(d3) * p.x_nb3);
    device float *dst = (device float *)(out + ulong(d1) * p.out_nb1 + ulong(d2) * p.out_nb2 + ulong(d3) * p.out_nb3);

    float sum = 0.0f;
    for (uint i = tid; i < p.n; i += n_threads) sum += src[i] * src[i];
    const float total = group_sum(sum, shared, tid, n_threads);
    const float scale = 1.0f / sqrt(total / float(p.n) + p.eps);
    for (uint i = tid; i < p.n; i += n_threads) {
        const float v = src[i] * scale;
        dst[i] = p.has_weight != 0 ? v * w[i] : v;
    }
}

// cos and sin of `position * (f_hi + f_lo)`. The product is formed in extended precision (an f64 frequency split in two
// f32, an exact error term from fma) and reduced modulo 2 pi before the f32 trigonometry, so that large positions keep
// their accuracy: the angle is good to about 2e-7 whatever the position, where a plain f32 product loses 1e-7 of it.
inline float2 rope_cos_sin(float position, float f_hi, float f_lo) {
    const float two_pi_hi = 6.28318548202514648f;   // float(2 pi)
    const float two_pi_lo = -1.7484556000744883e-7f; // 2 pi - float(2 pi)
    const float theta_hi = position * f_hi;
    const float theta_lo = fma(position, f_hi, -theta_hi) + position * f_lo;
    const float k = rint(theta_hi * 0.15915494309189535f);
    float r = fma(-k, two_pi_hi, theta_hi);
    r = fma(-k, two_pi_lo, r) + theta_lo;
    return float2(cos(r), sin(r));
}

// Rotary embedding in place on q and k. One thread per (pair, head, token); heads 0 .. n_head - 1 are q's, the rest k's.
kernel void rope(
        device uchar *q [[buffer(0)]],
        device uchar *k [[buffer(1)]],
        device const int *pos [[buffer(2)]],
        constant Rope &p [[buffer(3)]],
        uint3 gid [[thread_position_in_grid]]) {
    const uint i = gid.x;
    const uint h = gid.y;
    const uint t = gid.z;
    if (i >= p.n_pairs || h >= p.n_head + p.n_kv) return;
    device float *v = (device float *)(h < p.n_head
        ? q + ulong(h) * p.q_nb1 + ulong(t) * p.q_nb2
        : k + ulong(h - p.n_head) * p.k_nb1 + ulong(t) * p.k_nb2);
    const float2 cs = rope_cos_sin(float(pos[t]), p.f_hi[i], p.f_lo[i]);
    const uint a = p.neox != 0 ? i : 2 * i;
    const uint b = p.neox != 0 ? i + p.n_pairs : 2 * i + 1;
    const float x0 = v[a];
    const float x1 = v[b];
    v[a] = x0 * cs.x - x1 * cs.y;
    v[b] = x0 * cs.y + x1 * cs.x;
}
