// Matrix multiplication out[t, o] = sum_i x[t, i] * w[o, i]. The weights stay in their storage format and are decoded as
// they are read; activations and accumulators are f32.
//
// mul_mv is for a few tokens (decode): the weights are read once for all of them. A threadgroup is NSG simdgroups; a
// simdgroup computes NR output rows; the 32 lanes walk the row 256 elements at a time, a lane taking 8 consecutive
// elements. That slice never crosses a block of any format (a Q8_0 / Q4_0 block has 32 elements, a K-quant block 256),
// so each lane decodes from one block, and a simd_sum at the end adds up the lanes.
//
// mul_mm is for many tokens (prefill): the product is computed in tiles with the 8 x 8 matrix units of the GPU.

// Tokens per dispatch (1 .. 8) and rows per simdgroup (1 .. 4), as function constants.
constant int NT [[function_constant(FC_NT)]];
constant int NR [[function_constant(FC_NR)]];
#define NSG 4

// The weights of this pipeline: `load_8` in the matrix's format.
inline void load_w8(device const uchar *row, uint e0, thread float4 &lo, thread float4 &hi) {
    load_8(DTYPE, row, e0, lo, hi);
}

// `load_w8` for any element: the tail of a plain row (n_in not a multiple of 8) is read element by element and reads
// as zeros past its end.
inline void load_w8_tail(device const uchar *row, uint e0, uint n_in, thread float4 &lo, thread float4 &hi) {
    if (e0 + 8 <= n_in) {
        load_w8(row, e0, lo, hi);
    } else {
        float v[8];
        for (uint j = 0; j < 8; j++) v[j] = e0 + j < n_in ? load_elem(DTYPE, row, e0 + j) : 0.0f;
        lo = float4(v[0], v[1], v[2], v[3]);
        hi = float4(v[4], v[5], v[6], v[7]);
    }
}

// The 8 activations `e0 .. e0 + 7` of a row of n_in; zeros past its end.
inline void load_x8(device const float *row, uint e0, uint n_in, thread float4 &lo, thread float4 &hi) {
    if (e0 + 8 <= n_in) {
        lo = float4(*(device const packed_float4 *)(row + e0));
        hi = float4(*(device const packed_float4 *)(row + e0 + 4));
    } else {
        float v[8];
        for (uint j = 0; j < 8; j++) v[j] = e0 + j < n_in ? row[e0 + j] : 0.0f;
        lo = float4(v[0], v[1], v[2], v[3]);
        hi = float4(v[4], v[5], v[6], v[7]);
    }
}

// mv_run for Q4_0 rows, which are decoded in a way that costs far fewer instructions than the 8-element decoder of the other
// types. A lane takes half of a block (8 of its 16 quant bytes: 8 low-nibble and 8 high-nibble elements), 16 blocks to a step
// of the simdgroup, and sums x * (nibble) over them without shifting the nibbles down: a mask leaves 1, 256, 16 or 4096
// times the nibble in place, and the activation is divided by that power of two first (exact), so each product is the same
// number. The scale is applied once per block, and the -8 offset of the quants is taken off with the sum of the activations:
// block sum = d * (sum x * q - 8 * sum x). Needs n_in to be a multiple of 32 (it is, for a Q4_0 row) and NT <= 4.
inline void mv_q4_0(device const uchar *w, device const uchar *x, device uchar *out, uint n_in, uint n_out, uint w_nb1,
        uint x_nb1, uint out_nb1, uint row0, uint lane) {
    const uint nb = n_in >> 5;
    const uint ix = lane >> 1;
    const uint hf = (lane & 1) * 8;
    float acc[4][4];
    for (int r = 0; r < NR; r++) {
        for (int t = 0; t < NT; t++) acc[r][t] = 0.0f;
    }
    device const uchar *wrow[4];
    for (int r = 0; r < NR; r++) wrow[r] = w + ulong(min(row0 + uint(r), n_out - 1)) * w_nb1;

    for (uint ib = ix; ib < nb; ib += 16) {
        // This lane's 16 activations of every token: elements hf .. hf + 7 and 16 + hf .. 16 + hf + 7 of the block, split into
        // the even and the odd ones (a 16-bit load of the quants holds an even and an odd byte), pre-divided.
        float4 xe[4], xo[4], he[4], ho[4];
        float sumx[4];
        for (int t = 0; t < NT; t++) {
            device const float *xp = (device const float *)(x + ulong(t) * x_nb1) + ib * 32 + hf;
            const float4 l0 = float4(*(device const packed_float4 *)(xp));
            const float4 l1 = float4(*(device const packed_float4 *)(xp + 4));
            const float4 h0 = float4(*(device const packed_float4 *)(xp + 16));
            const float4 h1 = float4(*(device const packed_float4 *)(xp + 20));
            sumx[t] = ((l0.x + l0.y) + (l0.z + l0.w)) + ((l1.x + l1.y) + (l1.z + l1.w)) + ((h0.x + h0.y) + (h0.z + h0.w)) + ((h1.x + h1.y) + (h1.z + h1.w));
            xe[t] = float4(l0.x, l0.z, l1.x, l1.z);
            xo[t] = float4(l0.y, l0.w, l1.y, l1.w) * (1.0f / 256.0f);
            he[t] = float4(h0.x, h0.z, h1.x, h1.z) * (1.0f / 16.0f);
            ho[t] = float4(h0.y, h0.w, h1.y, h1.w) * (1.0f / 4096.0f);
        }
        for (int r = 0; r < NR; r++) {
            device const uchar *blk = wrow[r] + ulong(ib) * 18;
            const float d = load_half(blk);
            device const ushort *qs = (device const ushort *)(blk + 2 + hf);
            const uint4 u = uint4(qs[0], qs[1], qs[2], qs[3]);
            const float4 qa = float4(u & 0x000Fu);
            const float4 qb = float4(u & 0x0F00u);
            const float4 qc = float4(u & 0x00F0u);
            const float4 qd = float4(u & 0xF000u);
            for (int t = 0; t < NT; t++) {
                const float sq = dot(qa, xe[t]) + dot(qb, xo[t]) + dot(qc, he[t]) + dot(qd, ho[t]);
                acc[r][t] += d * (sq - 8.0f * sumx[t]);
            }
        }
    }

    for (int r = 0; r < NR; r++) {
        for (int t = 0; t < NT; t++) {
            const float sum = simd_sum(acc[r][t]);
            if (lane == 0 && row0 + uint(r) < n_out) ((device float *)(out + ulong(t) * out_nb1))[row0 + r] = sum;
        }
    }
}

// The body of mul_mv for the NR rows from `row0` of the matrix `w` (rows `w_nb1` bytes apart, `n_out` of them) against the NT
// tokens at `x` (rows `x_nb1` bytes apart): `out` is the first token's row of results, the others `out_nb1` bytes on.
// (mul_mv_id runs it on the expert a pair chose.)
inline void mv_run(device const uchar *w, device const uchar *x, device uchar *out, uint n_in, uint n_out, uint w_nb1,
        uint x_nb1, uint out_nb1, uint row0, uint lane) {
    if (DTYPE == DT_Q4_0 && NT <= 4) {
        mv_q4_0(w, x, out, n_in, n_out, w_nb1, x_nb1, out_nb1, row0, lane);
        return;
    }
    float acc[4][8];
    for (int r = 0; r < NR; r++) {
        for (int t = 0; t < NT; t++) acc[r][t] = 0.0f;
    }
    device const uchar *wrow[4];
    for (int r = 0; r < NR; r++) wrow[r] = w + ulong(min(row0 + uint(r), n_out - 1)) * w_nb1;

    for (uint base = 0; base < n_in; base += 256) {
        const uint e0 = base + lane * 8;
        if (e0 >= n_in) break;
        // x of every token for this lane's 8 elements.
        float4 xlo[8];
        float4 xhi[8];
        for (int t = 0; t < NT; t++) load_x8((device const float *)(x + ulong(t) * x_nb1), e0, n_in, xlo[t], xhi[t]);
        for (int r = 0; r < NR; r++) {
            float4 lo, hi;
            load_w8_tail(wrow[r], e0, n_in, lo, hi);
            for (int t = 0; t < NT; t++) acc[r][t] += dot(lo, xlo[t]) + dot(hi, xhi[t]);
        }
    }

    for (int r = 0; r < NR; r++) {
        for (int t = 0; t < NT; t++) {
            const float sum = simd_sum(acc[r][t]);
            if (lane == 0 && row0 + uint(r) < n_out) ((device float *)(out + ulong(t) * out_nb1))[row0 + r] = sum;
        }
    }
}

kernel void mul_mv(
        device const uchar *w [[buffer(0)]],
        device const uchar *x [[buffer(1)]],
        device uchar *out [[buffer(2)]],
        constant MulMv &p [[buffer(3)]],
        uint tg [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]],
        uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tg * NSG + sg) * NR;
    if (row0 >= p.n_out) return;
    mv_run(w, x, out, p.n_in, p.n_out, p.w_nb1, p.x_nb1, p.out_nb1, row0, lane);
}

// A threadgroup computes a MM_BM x MM_BN tile of out (weight rows x tokens) with 4 simdgroups, each owning 32 rows x 16
// tokens as 2 x 4 accumulators of 8 x 8. The inner dimension goes MM_BK elements at a time: the threads decode that slice
// of the weight tile and copy that slice of the activation tile into threadgroup memory (as f32, so the products are as
// exact as those of mul_mv), then the simdgroups multiply. The tiles are kept as 8 x 8 blocks, each contiguous, so that a
// block loads as 64 consecutive elements. Rows and tokens past the end are clamped when reading (their results are not
// stored); the inner dimension past its end reads as zeros.
#define MM_BM 64
#define MM_BN 32
#define MM_BK 32
#define MM_THREADS 128

kernel void mul_mm(
        device const uchar *w [[buffer(0)]],
        device const uchar *x [[buffer(1)]],
        device uchar *out [[buffer(2)]],
        constant MulMm &p [[buffer(3)]],
        threadgroup uchar *shared [[threadgroup(0)]],
        uint2 tg [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float *wt = (threadgroup float *)shared;   // MM_BM x MM_BK
    threadgroup float *xt = wt + MM_BM * MM_BK;            // MM_BN x MM_BK
    const uint o0 = tg.x * MM_BM;
    const uint t0 = tg.y * MM_BN;

    // Per step this thread decodes 16 weights of one tile row and copies 8 activations of one tile column.
    const uint wr = tid >> 1;
    const uint wk = (tid & 1) * 16;
    device const uchar *wrow = w + ulong(min(o0 + wr, p.n_out - 1)) * p.w_nb1;
    threadgroup float *wdst = wt + ((wr >> 3) * (MM_BK / 8) + (wk >> 3)) * 64 + (wr & 7) * 8;
    const uint xr = tid >> 2;
    const uint xk = (tid & 3) * 8;
    device const float *xrow = (device const float *)(x + ulong(min(t0 + xr, p.n_tok - 1)) * p.x_nb1);
    threadgroup float *xdst = xt + ((xr >> 3) * (MM_BK / 8) + (xk >> 3)) * 64 + (xr & 7) * 8;

    // The blocks of 8 weight rows and of 8 tokens of this simdgroup.
    const uint sg_o = (sg & 1) * 4;
    const uint sg_t = (sg >> 1) * 2;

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
            // The weight blocks are stored [row][k]; the product wants [k][row].
            for (uint j = 0; j < 4; j++) simdgroup_load(b[j], wt + ((sg_o + j) * (MM_BK / 8) + kb) * 64, 8, ulong2(0, 0), true);
            for (uint i = 0; i < 2; i++) {
                for (uint j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float *dst = (device float *)out;
    const ulong ldo = p.out_nb1 >> 2;
    if (o0 + MM_BM <= p.n_out && t0 + MM_BN <= p.n_tok) {
        for (uint i = 0; i < 2; i++) {
            for (uint j = 0; j < 4; j++) {
                simdgroup_store(acc[i][j], dst + ulong(t0 + (sg_t + i) * 8) * ldo + o0 + (sg_o + j) * 8, ldo);
            }
        }
    } else {
        // A tile on the edge: through threadgroup memory, so that only what exists is written.
        threadgroup float *cs = (threadgroup float *)shared;
        for (uint i = 0; i < 2; i++) {
            for (uint j = 0; j < 4; j++) simdgroup_store(acc[i][j], cs + (sg_t + i) * 8 * MM_BM + (sg_o + j) * 8, MM_BM);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < MM_BM * MM_BN; idx += MM_THREADS) {
            const uint t = idx / MM_BM;
            const uint o = idx % MM_BM;
            if (t0 + t < p.n_tok && o0 + o < p.n_out) dst[ulong(t0 + t) * ldo + o0 + o] = cs[idx];
        }
    }
}
