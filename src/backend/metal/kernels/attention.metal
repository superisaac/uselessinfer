// The KV cache: writes of this step's keys and values (and, further down, attention over the cache).

// bfloat16 as the top half of an f32, rounded to nearest even (NaN stays a quiet NaN).
inline ushort f32_to_bf16(float x) {
    const uint u = as_type<uint>(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return ushort(0x7fc0);
    return ushort((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// Store one 32-value block of f32 as Q8_0: scale = max|x| / 127 (an f16), quants = round(x / scale) in -127 .. 127.
// Values that are not finite are clamped, never undefined.
inline void write_q8_0(device const float *x, device uchar *blk) {
    float amax = 0.0f;
    for (uint i = 0; i < 32; i++) amax = fmax(amax, fabs(x[i]));
    const float d = amax / 127.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    *(device half *)blk = half(d);
    for (uint i = 0; i < 32; i++) {
        blk[2 + i] = as_type<uchar>(char(int(fmin(fmax(round(x[i] * id), -127.0f), 127.0f))));
    }
}

// Store one 32-value block as Q4_0 (x = d * (q - 8)): the scale is the element of largest magnitude, with its sign,
// divided by -8, so that element lands on quant 0; the quant of v is trunc(v / d + 8.5) limited to 0 .. 15. Byte j holds
// element j in its low and element j + 16 in its high nibble.
inline uchar q4_0_quant(float v) {
    return uchar(fmin(fmax(v + 8.5f, 0.0f), 15.0f));
}

inline void write_q4_0(device const float *x, device uchar *blk) {
    float amax = 0.0f;
    float mx = 0.0f;
    for (uint i = 0; i < 32; i++) {
        if (amax < fabs(x[i])) {
            amax = fabs(x[i]);
            mx = x[i];
        }
    }
    const float d = mx / -8.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    *(device half *)blk = half(d);
    for (uint j = 0; j < 16; j++) blk[2 + j] = q4_0_quant(x[j] * id) | (q4_0_quant(x[j + 16] * id) << 4);
}

// Write k (or v) of every token into its slot of the cache, converting to the cache type DTYPE. One thread per element
// (f32, f16, bf16) or per 32-value block (q8_0, q4_0); x covers the units of all heads, y the tokens.
kernel void kv_write(
        device const uchar *src [[buffer(0)]],
        device const int *slots [[buffer(1)]],
        device uchar *dst [[buffer(2)]],
        constant KvWrite &p [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint unit = (DTYPE == DT_Q8_0 || DTYPE == DT_Q4_0) ? 32 : 1;
    const uint units = p.hd / unit;
    if (gid.x >= units * p.n_kv) return;
    const uint h = gid.x / units;
    const uint u = gid.x % units;
    const uint t = gid.y;
    device const float *row = (device const float *)(src + ulong(h) * p.src_nb1 + ulong(t) * p.src_nb2);
    device uchar *out = dst + ulong(h) * p.dst_nb1 + ulong(slots[t]) * p.dst_nb2;
    if (DTYPE == DT_F32) {
        ((device float *)out)[u] = row[u];
    } else if (DTYPE == DT_F16) {
        ((device half *)out)[u] = half(row[u]);
    } else if (DTYPE == DT_BF16) {
        ((device ushort *)out)[u] = f32_to_bf16(row[u]);
    } else if (DTYPE == DT_Q8_0) {
        write_q8_0(row + u * 32, out + u * 34);
    } else if (DTYPE == DT_Q4_0) {
        write_q4_0(row + u * 32, out + u * 18);
    }
}

// ---- attention ---------------------------------------------------------------------------------------------------
//
// One threadgroup per (token, head), ASG simdgroups. A simdgroup takes every ASG-th tile of 32 consecutive keys of the
// token's window and keeps its own online softmax (maximum, sum, and the weighted sum of values); the scores of a tile
// are computed one key per lane, the values are accumulated one dimension per lane. At the end the simdgroups' partial
// results are merged through threadgroup memory.

constant int KDT [[function_constant(FC_KDT)]];
constant int VDT [[function_constant(FC_VDT)]];
constant int DK [[function_constant(FC_DK)]];
constant int DV [[function_constant(FC_DV)]];
#define ASG 4

// The dot product of the query (in threadgroup memory) with one key row of the K cache.
inline float dot_key(device const uchar *krow, threadgroup const float4 *q4) {
    float s = 0.0f;
    if (KDT == DT_F32) {
        for (int i = 0; i < DK / 4; i++) s += dot(float4(*(device const packed_float4 *)(krow + i * 16)), q4[i]);
    } else if (KDT == DT_F16) {
        for (int i = 0; i < DK / 4; i++) s += dot(float4(*(device const packed_half4 *)(krow + i * 8)), q4[i]);
    } else if (KDT == DT_BF16) {
        for (int i = 0; i < DK / 4; i++) s += dot(as_type<float4>(uint4(*(device const packed_ushort4 *)(krow + i * 8)) << 16), q4[i]);
    } else if (KDT == DT_Q8_0) {
        for (int b = 0; b < DK / 32; b++) {
            device const uchar *blk = krow + b * 34;
            float bs = 0.0f;
            for (int j = 0; j < 8; j++) bs += dot(float4(*(device const packed_char4 *)(blk + 2 + j * 4)), q4[b * 8 + j]);
            s += load_half(blk) * bs;
        }
    } else if (KDT == DT_Q4_0) {
        for (int b = 0; b < DK / 32; b++) {
            device const uchar *blk = krow + b * 18;
            float bs = 0.0f;
            for (int j = 0; j < 4; j++) {
                const uint4 u = uint4(*(device const packed_uchar4 *)(blk + 2 + j * 4));
                bs += dot(float4(u & 15) - 8.0f, q4[b * 8 + j]) + dot(float4(u >> 4) - 8.0f, q4[b * 8 + 4 + j]);
            }
            s += load_half(blk) * bs;
        }
    }
    return s;
}

kernel void attention(
        device const uchar *q [[buffer(0)]],
        device const uchar *kc [[buffer(1)]],
        device const uchar *vc [[buffer(2)]],
        device uchar *out [[buffer(3)]],
        device const int *q_start [[buffer(4)]],
        device const int *ctx_len [[buffer(5)]],
        device const int *table [[buffer(6)]],
        constant Attention &p [[buffer(7)]],
        threadgroup float *shared [[threadgroup(0)]],
        uint2 tg [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]],
        uint sg [[simdgroup_index_in_threadgroup]],
        uint tid [[thread_index_in_threadgroup]]) {
    const uint h = tg.x;
    const uint t = tg.y;
    // The sequence this token belongs to; a token that no sequence covers has no output.
    int seq = -1;
    for (uint s = 0; s < p.n_seqs; s++) {
        if (int(t) >= q_start[s] && int(t) < q_start[s + 1]) {
            seq = int(s);
            break;
        }
    }
    if (seq < 0) return;
    const uint n_new = uint(q_start[seq + 1] - q_start[seq]);
    if (p.min_new > 0 && n_new >= p.min_new) return;   // attention_mm's
    const uint pos = uint(ctx_len[seq]) - n_new + (t - uint(q_start[seq]));
    const uint lo = (p.window > 0 && pos + 1 > p.window) ? pos + 1 - p.window : 0;
    const uint kvh = h / (p.n_head / p.n_kv);

    threadgroup float *qs = shared;                // DK floats
    threadgroup float *part = qs + DK;             // ASG x DV floats: the partial sums of the simdgroups
    threadgroup float *ms = part + ASG * DV;       // ASG maxima
    threadgroup float *ls = ms + ASG;              // ASG sums
    device const float *qv = (device const float *)(q + ulong(h) * p.q_nb1 + ulong(t) * p.q_nb2);
    for (uint d = tid; d < uint(DK); d += ASG * 32) qs[d] = qv[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int nj = (DV + 31) / 32;
    float acc[16];
    for (int j = 0; j < nj; j++) acc[j] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;

    const uint n_keys = pos + 1 - lo;
    const uint n_tiles = (n_keys + 31) / 32;
    device const int *blocks = table + ulong(seq) * p.max_blocks;
    device const uchar *kbase = kc + ulong(kvh) * p.k_nb1;
    device const uchar *vbase = vc + ulong(kvh) * p.v_nb1;
    for (uint tile = sg; tile < n_tiles; tile += ASG) {
        const uint key = lo + tile * 32 + lane;
        const bool valid = key <= pos;
        float score = -INFINITY;
        uint slot = 0;
        if (valid) {
            slot = uint(blocks[key / p.block_size]) * p.block_size + key % p.block_size;
            score = dot_key(kbase + ulong(slot) * p.k_nb2, (threadgroup const float4 *)qs) * p.scale;
            if (p.softcap > 0.0f) score = p.softcap * tanh(score / p.softcap);
        }
        const float tile_max = simd_max(score);
        if (tile_max > m) {
            const float c = exp(m - tile_max);
            for (int j = 0; j < nj; j++) acc[j] *= c;
            l *= c;
            m = tile_max;
        }
        const float w = valid ? exp(score - m) : 0.0f;
        l += simd_sum(w);
        const uint n_valid = min(32u, n_keys - tile * 32);
        // Four keys at a time: their loads are issued together, then added in key order (the same sums as one by one).
        uint k = 0;
        for (; k + 4 <= n_valid; k += 4) {
            float wk[4];
            float v[4][16];
            for (uint u = 0; u < 4; u++) {
                wk[u] = simd_shuffle(w, ushort(k + u));
                device const uchar *vrow = vbase + ulong(simd_shuffle(slot, ushort(k + u))) * p.v_nb2;
                for (int j = 0; j < nj; j++) {
                    const uint d = lane + 32 * uint(j);
                    v[u][j] = d < uint(DV) ? load_elem(VDT, vrow, d) : 0.0f;
                }
            }
            for (uint u = 0; u < 4; u++) {
                for (int j = 0; j < nj; j++) acc[j] += wk[u] * v[u][j];
            }
        }
        for (; k < n_valid; k++) {
            const float wk = simd_shuffle(w, ushort(k));
            device const uchar *vrow = vbase + ulong(simd_shuffle(slot, ushort(k))) * p.v_nb2;
            for (int j = 0; j < nj; j++) {
                const uint d = lane + 32 * uint(j);
                if (d < uint(DV)) acc[j] += wk * load_elem(VDT, vrow, d);
            }
        }
    }

    // Merge the simdgroups: rescale each partial result to the largest maximum.
    if (lane == 0) {
        ms[sg] = m;
        ls[sg] = l;
    }
    for (int j = 0; j < nj; j++) {
        const uint d = lane + 32 * uint(j);
        if (d < uint(DV)) part[sg * DV + d] = acc[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float big = ms[0];
    for (uint s = 1; s < ASG; s++) big = max(big, ms[s]);
    float total = 0.0f;
    for (uint s = 0; s < ASG; s++) total += ls[s] * exp(ms[s] - big);
    device float *dst = (device float *)(out + ulong(t) * p.out_nb1) + h * uint(DV);
    for (uint d = tid; d < uint(DV); d += ASG * 32) {
        float a = 0.0f;
        for (uint s = 0; s < ASG; s++) a += part[s * DV + d] * exp(ms[s] - big);
        dst[d] = a / total;
    }
}
