// Mixture-of-experts kernels: choosing the experts of every token (moe_route), the products of every (token, slot) pair with
// the matrix of the expert it chose (mul_mv_id for a few tokens; moe_map and mul_mm_id for many), and adding the outputs of
// the experts up (moe_combine). The expert matrices of a layer are one stacked tensor: expert e starts `w_nb2` bytes after
// the first. The ids come from the router on the GPU, so they cannot be checked when the step is encoded: an id out of
// range is clamped, which gives a wrong result but never reads outside the tensor.

// ---- moe_route ---------------------------------------------------------------------------------------------------------

#define ROUTE_SG 4     // simdgroups, and so tokens, per threadgroup
#define ROUTE_SLOTS 16 // experts a lane holds: 16 * 32 = 512 experts at most

// One simdgroup per token. Lane l holds the logits of experts l, l + 32, l + 64, ... The softmax, then k rounds of "largest
// value, the lower index among equal ones", each a simd_max and a simd_min; the expert chosen is marked taken (-1: a
// probability is never negative, and the experts past the end hold -2, so they lose to everything). The weights are summed
// in slot order, as on the CPU.
kernel void moe_route(
        device const uchar *logits [[buffer(0)]],
        device uchar *ids [[buffer(1)]],
        device uchar *weights [[buffer(2)]],
        constant MoeRoute &p [[buffer(3)]],
        uint tg [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]],
        uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint t = tg * ROUTE_SG + sg;
    if (t >= p.n_tok) return;
    device const float *row = (device const float *)(logits + ulong(t) * p.logits_nb1);

    float v[ROUTE_SLOTS];
    float mx = -INFINITY;
    for (uint j = 0; j < ROUTE_SLOTS; j++) {
        v[j] = j * 32 + lane < p.n_expert ? row[j * 32 + lane] : -INFINITY;
        mx = max(mx, v[j]);
    }
    mx = simd_max(mx);
    float sum = 0.0f;
    for (uint j = 0; j < ROUTE_SLOTS; j++) {
        v[j] = j * 32 + lane < p.n_expert ? exp(v[j] - mx) : 0.0f;
        sum += v[j];
    }
    const float inv = 1.0f / simd_sum(sum);
    for (uint j = 0; j < ROUTE_SLOTS; j++) v[j] = j * 32 + lane < p.n_expert ? v[j] * inv : -2.0f;

    uint my_id = 0;
    float my_p = 0.0f;
    float total = 0.0f;
    for (uint s = 0; s < p.k; s++) {
        float best = -3.0f;
        uint best_j = 0;
        for (uint j = 0; j < ROUTE_SLOTS; j++) {
            if (v[j] > best) {
                best = v[j];
                best_j = j;
            }
        }
        const uint best_e = best_j * 32 + lane;
        const float top = simd_max(best);
        const uint chosen = simd_min(best == top ? best_e : 0xFFFFFFFFu);
        for (uint j = 0; j < ROUTE_SLOTS; j++) {
            if (best_e == chosen && j == best_j) v[j] = -1.0f;
        }
        if (lane == s) {
            my_id = chosen;
            my_p = top;
        }
        total += top;
    }
    if (lane < p.k) {
        float w = my_p;
        if (p.norm != 0) w = w / max(total, 6.103515625e-5f);
        if (p.scale != 1.0f) w *= p.scale;
        ((device int *)(ids + ulong(t) * p.ids_nb1))[lane] = int(my_id);
        ((device float *)(weights + ulong(t) * p.w_nb1))[lane] = w;
    }
}

// ---- products with the chosen experts ----------------------------------------------------------------------------------

// A few pairs (decode): grid (row groups, pairs), one pair per threadgroup row. Pair `i` is slot i % k of token i / k. The
// body is mul_mv's, for one token, so the result is the bits of a plain matmul with that expert's matrix.
kernel void mul_mv_id(
        device const uchar *w [[buffer(0)]],
        device const uchar *x [[buffer(1)]],
        device uchar *out [[buffer(2)]],
        device const uchar *ids [[buffer(3)]],
        constant MulMvId &p [[buffer(4)]],
        uint2 tg [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]],
        uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tg.x * NSG + sg) * NR;
    if (row0 >= p.n_out) return;
    const uint t = tg.y / p.k;
    const uint s = tg.y % p.k;
    const int id = ((device const int *)(ids + ulong(t) * p.ids_nb1))[s];
    const uint e = uint(clamp(id, 0, int(p.n_expert) - 1));
    device const uchar *xr = x + ulong(t) * p.x_nb2 + (p.n_x > 1 ? ulong(s) * p.x_nb1 : 0);
    device uchar *outr = out + ulong(t) * p.out_nb2 + ulong(s) * p.out_nb1;
    mv_run(w + ulong(e) * p.w_nb2, xr, outr, p.n_in, p.n_out, p.w_nb1, 0, 0, row0, lane);
}

#define MAP_THREADS 256
#define MAP_EXPERTS 512

inline uint pair_expert(device const uchar *ids, constant MoeMap &p, uint pair) {
    const int id = ((device const int *)(ids + ulong(pair / p.k) * p.ids_nb1))[pair % p.k];
    return uint(clamp(id, 0, int(p.n_expert) - 1));
}

// Groups the pairs by expert, in one threadgroup: map[0 .. n_expert] are the offsets at which the pairs of each expert start
// (and the total at the end), map[n_expert + 1 ..] the pairs themselves. The order inside one expert is whichever the threads
// reach first; the products do not depend on it.
kernel void moe_map(
        device const uchar *ids [[buffer(0)]],
        device int *map [[buffer(1)]],
        constant MoeMap &p [[buffer(2)]],
        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint cursor[MAP_EXPERTS];
    threadgroup uint start[MAP_EXPERTS + 1];
    const uint n_pairs = p.n_tok * p.k;
    for (uint e = tid; e < p.n_expert; e += MAP_THREADS) atomic_store_explicit(&cursor[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < n_pairs; i += MAP_THREADS) {
        atomic_fetch_add_explicit(&cursor[pair_expert(ids, p, i)], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint total = 0;
        for (uint e = 0; e < p.n_expert; e++) {
            start[e] = total;
            total += atomic_load_explicit(&cursor[e], memory_order_relaxed);
        }
        start[p.n_expert] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e <= p.n_expert; e += MAP_THREADS) map[e] = int(start[e]);
    for (uint e = tid; e < p.n_expert; e += MAP_THREADS) atomic_store_explicit(&cursor[e], start[e], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < n_pairs; i += MAP_THREADS) {
        const uint pos = atomic_fetch_add_explicit(&cursor[pair_expert(ids, p, i)], 1u, memory_order_relaxed);
        map[p.n_expert + 1 + pos] = int(i);
    }
}

// Many pairs (prefill): mul_mm's tiles (MM_BM weight rows x MM_BN pairs) for one expert, the grid being (row tiles, pair
// tiles, experts). The pairs of the expert come from `map`; their activation rows are gathered through it, and the tile is
// scattered to out[:, slot, token] through threadgroup memory. A threadgroup whose first pair tile lies past the expert's
// count has nothing to do and returns at once; one with more tiles than the grid has along y (an expert that most tokens
// chose, or one chosen twice by a token) takes every grid.y-th tile.
kernel void mul_mm_id(
        device const uchar *w [[buffer(0)]],
        device const uchar *x [[buffer(1)]],
        device uchar *out [[buffer(2)]],
        device const int *map [[buffer(3)]],
        constant MulMmId &p [[buffer(4)]],
        threadgroup uchar *shared [[threadgroup(0)]],
        uint3 tg [[threadgroup_position_in_grid]],
        uint3 grid [[threadgroups_per_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint e = tg.z;
    const uint first = uint(map[e]);
    const uint count = uint(map[e + 1]) - first;
    const uint o0 = tg.x * MM_BM;
    if (tg.y * MM_BN >= count) return;
    device const int *list = map + p.n_expert + 1 + first;
    device const uchar *we = w + ulong(e) * p.w_nb2;

    threadgroup float *wt = (threadgroup float *)shared;   // MM_BM x MM_BK
    threadgroup float *xt = wt + MM_BM * MM_BK;            // MM_BN x MM_BK
    threadgroup int pairs[MM_BN];

    const uint wr = tid >> 1;
    const uint wk = (tid & 1) * 16;
    device const uchar *wrow = we + ulong(min(o0 + wr, p.n_out - 1)) * p.w_nb1;
    threadgroup float *wdst = wt + ((wr >> 3) * (MM_BK / 8) + (wk >> 3)) * 64 + (wr & 7) * 8;
    const uint xr = tid >> 2;
    const uint xk = (tid & 3) * 8;
    threadgroup float *xdst = xt + ((xr >> 3) * (MM_BK / 8) + (xk >> 3)) * 64 + (xr & 7) * 8;
    const uint sg_o = (sg & 1) * 4;
    const uint sg_t = (sg >> 1) * 2;

    for (uint pt = tg.y; pt * MM_BN < count; pt += grid.y) {
        const uint j0 = pt * MM_BN;
        // The pairs of this tile; the columns past the end repeat the last pair (their results are not stored).
        if (tid < MM_BN) pairs[tid] = list[min(j0 + tid, count - 1)];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint pair = uint(pairs[xr]);
        device const float *xrow = (device const float *)(x + ulong(pair / p.k) * p.x_nb2 + (p.n_x > 1 ? ulong(pair % p.k) * p.x_nb1 : 0));

        simdgroup_float8x8 acc[2][4];
        for (uint i = 0; i < 2; i++) {
            for (uint j = 0; j < 4; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint k0 = 0; k0 < p.n_in; k0 += MM_BK) {
            for (uint h = 0; h < 2; h++) {
                float4 lo, hi;
                load_w8_tail(wrow, k0 + wk + h * 8, p.n_in, lo, hi);
                store8(wdst + h * 64, lo, hi);
            }
            {
                float4 lo, hi;
                load_x8(xrow, k0 + xk, p.n_in, lo, hi);
                store8(xdst, lo, hi);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kb = 0; kb < MM_BK / 8; kb++) {
                simdgroup_float8x8 a[2];
                simdgroup_float8x8 b[4];
                for (uint i = 0; i < 2; i++) simdgroup_load(a[i], xt + ((sg_t + i) * (MM_BK / 8) + kb) * 64, 8);
                for (uint j = 0; j < 4; j++) simdgroup_load(b[j], wt + ((sg_o + j) * (MM_BK / 8) + kb) * 64, 8, ulong2(0, 0), true);
                for (uint i = 0; i < 2; i++) {
                    for (uint j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float *cs = (threadgroup float *)shared;
        for (uint i = 0; i < 2; i++) {
            for (uint j = 0; j < 4; j++) simdgroup_store(acc[i][j], cs + (sg_t + i) * 8 * MM_BM + (sg_o + j) * 8, MM_BM);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < MM_BM * MM_BN; idx += MM_THREADS) {
            const uint tj = idx / MM_BM;
            const uint o = idx % MM_BM;
            if (j0 + tj < count && o0 + o < p.n_out) {
                const uint dst_pair = uint(pairs[tj]);
                *(device float *)(out + ulong(dst_pair / p.k) * p.out_nb2 + ulong(dst_pair % p.k) * p.out_nb1 + ulong(o0 + o) * 4) = cs[idx];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---- moe_combine -------------------------------------------------------------------------------------------------------

// out[i, t] = ((y[i, 0, t] * w[0, t]) + y[i, 1, t] * w[1, t]) + ... + shared[i, t]: each product rounded, then added in slot
// order (contraction is off for the whole library). `out` may be `shared`: an element is read before it is written.
kernel void moe_combine(
        device const uchar *y [[buffer(0)]],
        device const uchar *weights [[buffer(1)]],
        device const uchar *shared [[buffer(2)]],
        device uchar *out [[buffer(3)]],
        constant MoeCombine &p [[buffer(4)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x;
    const uint t = gid.y;
    if (i >= p.n || t >= p.n_tok) return;
    device const float *wt = (device const float *)(weights + ulong(t) * p.w_nb1);
    device const uchar *yt = y + ulong(t) * p.y_nb2 + ulong(i) * 4;
    float acc = *(device const float *)yt * wt[0];
    for (uint s = 1; s < p.k; s++) acc += *(device const float *)(yt + ulong(s) * p.y_nb1) * wt[s];
    if (p.has_shared != 0) acc += *(device const float *)(shared + ulong(t) * p.shared_nb1 + ulong(i) * 4);
    *(device float *)(out + ulong(t) * p.out_nb1 + ulong(i) * 4) = acc;
}
