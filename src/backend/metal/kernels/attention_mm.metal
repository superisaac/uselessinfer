// Attention for many new tokens at once, on the matrix units: the prefill case. One threadgroup takes one head and
// AMM_ROWS consecutive new tokens of one sequence; each of its ASG simdgroups owns 8 of them ("rows"). The keys are
// visited in tiles of KT that the simdgroups share: the threadgroup decodes the K and V tiles into threadgroup memory as
// f32, then every simdgroup
//   - multiplies its 8 query rows with the K tile (S = Q K^T, 8 x KT, in 8x8 fragments),
//   - runs the online softmax of its rows over S, through a small scratch, with the scale, the softcap and the masks of the
//     causal order and of the window (P, the weights of the tile, replaces S in the scratch),
//   - accumulates O += P V in fragments that stay in registers until the end.
// Sequences with fewer than `min_new` new tokens are left to the per-token kernel of attention.metal.
//
// The scratch round trips (a fragment stored, read by single lanes, written back, loaded as a fragment) are separated by
// threadgroup barriers, not simdgroup barriers: on Apple GPUs a simdgroup barrier does not order the scalar accesses of
// the lanes against simdgroup_load / simdgroup_store (the rows held by lanes 16 .. 31 came out stale). So all simdgroups
// run the same code, whether their rows exist or not; rows past the end of the sequence are masked and never stored.

constant int KT [[function_constant(FC_KT)]];
#define AMM_ROWS (ASG * 8)

// The oldest key a token at `pos` attends to (`window == 0`: all of them).
inline uint window_start(uint pos, uint window) {
    return (window > 0 && pos + 1 > window) ? pos + 1 - window : 0;
}

// Decode the keys `k0 .. k0 + KT - 1` below `hi` of one cache head into `tile` as f32, in blocks of 8 keys x 8 values
// ([key / 8][value / 8], each block row-major); `n_d` is the row length in blocks. The keys at `hi` and above are zero.
// `base` is the head's first slot; `blocks` the block table of the sequence.
inline void load_tile(int dt, int n_d, device const uchar *base, uint nb2, device const int *blocks, uint block_size,
        uint k0, uint hi, threadgroup float *tile, uint tid) {
    for (uint c = tid; c < uint(KT * n_d); c += ASG * 32) {
        const uint kl = c / uint(n_d);
        const uint dd = c % uint(n_d);
        const uint key = k0 + kl;
        float4 a = float4(0.0f);
        float4 b = float4(0.0f);
        if (key < hi) {
            const uint slot = uint(blocks[key / block_size]) * block_size + key % block_size;
            load_8(dt, base + ulong(slot) * nb2, dd * 8, a, b);
        }
        store8(tile + ((kl >> 3) * uint(n_d) + dd) * 64 + (kl & 7) * 8, a, b);
    }
}

kernel void attention_mm(
        device const uchar *q [[buffer(0)]],
        device const uchar *kc [[buffer(1)]],
        device const uchar *vc [[buffer(2)]],
        device uchar *out [[buffer(3)]],
        device const int *q_start [[buffer(4)]],
        device const int *ctx_len [[buffer(5)]],
        device const int *table [[buffer(6)]],
        constant Attention &p [[buffer(7)]],
        threadgroup float *shared [[threadgroup(0)]],
        uint3 tg [[threadgroup_position_in_grid]],
        uint3 n_tg [[threadgroups_per_grid]],
        uint lane [[thread_index_in_simdgroup]],
        uint sg [[simdgroup_index_in_threadgroup]],
        uint tid [[thread_index_in_threadgroup]]) {
    const uint h = tg.x;
    const uint seq = tg.z;
    const uint s0 = uint(q_start[seq]);
    const uint n_new = uint(q_start[seq + 1]) - s0;
    if (n_new < p.min_new) return;
    // The groups of tokens that come last attend to the most keys: they go first.
    const uint g0 = (n_tg.y - 1 - tg.y) * AMM_ROWS;
    if (g0 >= n_new) return;
    const uint pos0 = uint(ctx_len[seq]) - n_new;
    const uint hi_tg = pos0 + g0 + min(uint(AMM_ROWS), n_new - g0);   // one past the last key the group attends to
    const uint lo_tg = window_start(pos0 + g0, p.window);

    // This simdgroup owns the rows `g0 + sg * 8 .. + 7` of the sequence's new tokens. In the softmax step this lane works
    // on row `r` of them and on every fourth column of the tile.
    const uint r = lane >> 2;
    const uint sub = lane & 3;
    const uint ri = g0 + sg * 8 + r;
    const bool row_ok = ri < n_new;
    const uint pos_r = pos0 + ri;
    const uint lo_r = window_start(pos_r, p.window);

    const int ndk = DK / 8;
    const int ndv = DV / 8;
    threadgroup float *kt = shared;                                  // KT x DK
    threadgroup float *vt = kt + KT * DK;                            // KT x DV
    threadgroup float *ss = vt + KT * DV + sg * (8 * KT);            // S, then P: 8 x KT, row stride KT
    threadgroup float *dg = vt + KT * DV + ASG * 8 * KT + sg * 64;   // 8 x 8, zero but for the diagonal

    const uint kvh = h / (p.n_head / p.n_kv);
    device const int *blocks = table + ulong(seq) * p.max_blocks;
    device const uchar *kbase = kc + ulong(kvh) * p.k_nb1;
    device const uchar *vbase = vc + ulong(kvh) * p.v_nb1;

    simdgroup_float8x8 qf[32];   // the rows of Q, DK / 8 fragments
    simdgroup_float8x8 of[32];   // the rows of the output, DV / 8 fragments
    float m = -INFINITY;         // the running maximum and sum of the softmax of row `r`
    float l = 0.0f;

    // Q goes through the scratch: rows past the end of the sequence read the last row instead.
    device const float *qrow = (device const float *)(q + ulong(h) * p.q_nb1 + ulong(s0 + min(ri, n_new - 1)) * p.q_nb2);
    for (int kk = 0; kk < ndk; kk++) {
        ss[r * 8 + 2 * sub] = qrow[kk * 8 + 2 * sub];
        ss[r * 8 + 2 * sub + 1] = qrow[kk * 8 + 2 * sub + 1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_load(qf[kk], ss, 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int j = 0; j < ndv; j++) of[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    dg[lane] = 0.0f;
    dg[lane + 32] = 0.0f;

    for (uint k0 = lo_tg; k0 < hi_tg; k0 += uint(KT)) {
        load_tile(KDT, ndk, kbase, p.k_nb2, blocks, p.block_size, k0, hi_tg, kt, tid);
        load_tile(VDT, ndv, vbase, p.v_nb2, blocks, p.block_size, k0, hi_tg, vt, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S = Q K^T. The K blocks are stored [key][value]; the product wants [value][key].
        simdgroup_float8x8 sf[4];
        for (int b = 0; b < KT / 8; b++) sf[b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int dd = 0; dd < ndk; dd++) {
            for (int b = 0; b < KT / 8; b++) {
                simdgroup_float8x8 kf;
                simdgroup_load(kf, kt + (b * ndk + dd) * 64, 8, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(sf[b], qf[dd], kf, sf[b]);
            }
        }
        for (int b = 0; b < KT / 8; b++) simdgroup_store(sf[b], ss + b * 8, KT);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // The scores of this lane's columns, masked: key <= pos of the row, and inside its window.
        float sc[8];
        float mx = -INFINITY;
        for (int i = 0; i < KT / 4; i++) {
            const uint c = sub + 4 * uint(i);
            const uint key = k0 + c;
            float s = ss[r * KT + c] * p.scale;
            if (p.softcap > 0.0f) s = p.softcap * tanh(s / p.softcap);
            if (!(row_ok && key <= pos_r && key >= lo_r)) s = -INFINITY;
            sc[i] = s;
            mx = max(mx, s);
        }
        mx = max(mx, simd_shuffle_xor(mx, 1));
        mx = max(mx, simd_shuffle_xor(mx, 2));
        // A row that has seen no key yet has maximum -inf: exponentiate against 0 then, so that its weights are 0 and not
        // NaN.
        const float m_new = max(m, mx);
        const float m_use = m_new == -INFINITY ? 0.0f : m_new;
        const float corr = exp(m - m_use);
        float sum = 0.0f;
        for (int i = 0; i < KT / 4; i++) {
            const float w = exp(sc[i] - m_use);
            ss[r * KT + sub + 4 * uint(i)] = w;
            sum += w;
        }
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 2);
        l = l * corr + sum;
        m = m_new;
        if (sub == 0) dg[r * 9] = corr;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O = diag(corr) O, as a product with a diagonal matrix; not needed while no row's maximum moved.
        if (!simd_all(corr == 1.0f)) {
            simdgroup_float8x8 df;
            simdgroup_load(df, dg, 8);
            for (int dd = 0; dd < ndv; dd++) simdgroup_multiply(of[dd], df, of[dd]);
        }

        // O += P V
        simdgroup_float8x8 pf[4];
        for (int b = 0; b < KT / 8; b++) simdgroup_load(pf[b], ss + b * 8, KT);
        for (int b = 0; b < KT / 8; b++) {
            for (int dd = 0; dd < ndv; dd++) {
                simdgroup_float8x8 vf;
                simdgroup_load(vf, vt + (b * ndv + dd) * 64, 8);
                simdgroup_multiply_accumulate(of[dd], pf[b], vf, of[dd]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // The rows that exist, divided by their sums, through the scratch.
    for (int dd = 0; dd < ndv; dd++) {
        simdgroup_store(of[dd], ss, 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (row_ok) {
            device float *dst = (device float *)(out + ulong(s0 + ri) * p.out_nb1) + h * uint(DV) + dd * 8 + 2 * sub;
            dst[0] = ss[r * 8 + 2 * sub] / l;
            dst[1] = ss[r * 8 + 2 * sub + 1] / l;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
