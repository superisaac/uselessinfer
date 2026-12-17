// Shared by all kernels. The library is one compilation unit: <metal_stdlib>, the DT_* dtype ids and the parameter structs
// (both generated from params.zig) come first, then the files under kernels/ in the order of source.zig.
//
// Layouts of the weight formats are those of src/quant/*.zig; the decoding below is written from them.

// Arithmetic is not contracted into fused multiply-adds here: the decoders must give the same bits as the CPU's.
#pragma clang fp contract(off)

// The element type of a table or a weight matrix, as a function constant.
constant int DTYPE [[function_constant(FC_DTYPE)]];

// ---- reductions --------------------------------------------------------------------------------------------------

// Sum of `v` over the threadgroup; `shared` holds at least 32 floats. Every thread gets the total. The order of the
// additions is fixed, so the result does not change from run to run.
inline float group_sum(float v, threadgroup float *shared, uint tid, uint n_threads) {
    const uint lane = tid & 31;
    const uint n_simd = (n_threads + 31) / 32;
    v = simd_sum(v);
    if (n_simd == 1) return v;
    threadgroup_barrier(mem_flags::mem_threadgroup);   // `shared` may still be read by a previous reduction
    if (lane == 0) shared[tid / 32] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0; i < n_simd; i++) total += shared[i];
    return total;
}

// ---- element decoding --------------------------------------------------------------------------------------------

inline float load_half(device const uchar *p) {
    return float(*(device const half *)p);
}

// The 6-bit scale and minimum of sub-block `j` of a Q4_K / Q5_K block (12 packed bytes).
inline float2 scale_min_k4(device const uchar *q, uint j) {
    if (j < 4) return float2(float(q[j] & 63), float(q[j + 4] & 63));
    return float2(float((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4)), float((q[j + 4] >> 4) | ((q[j] >> 6) << 4)));
}

// Element `col` of a row stored in format `dt` (a function constant of the caller), as f32. Slow (it decodes the scales per element); used where rows are
// read once, like get_rows. The matmul kernels decode in blocks.
inline float load_elem(int dt, device const uchar *row, uint col) {
    if (dt == DT_F32) {
        return ((device const float *)row)[col];
    } else if (dt == DT_F16) {
        return float(((device const half *)row)[col]);
    } else if (dt == DT_BF16) {
        return as_type<float>(uint(((device const ushort *)row)[col]) << 16);
    } else if (dt == DT_Q8_0) {
        device const uchar *b = row + (col / 32) * 34;
        return load_half(b) * float(int(as_type<char>(b[2 + (col & 31)])));
    } else if (dt == DT_Q4_0) {
        device const uchar *b = row + (col / 32) * 18;
        const uint e = col & 31;
        const uint byte = b[2 + (e & 15)];
        return load_half(b) * float(int(e < 16 ? (byte & 15) : (byte >> 4)) - 8);
    } else if (dt == DT_Q4_K) {
        device const uchar *b = row + (col / 256) * 144;
        const uint e = col & 255;
        const uint j = (e / 64) * 2 + ((e >> 5) & 1);
        const float2 sm = scale_min_k4(b + 4, j);
        const uint byte = b[16 + (e / 64) * 32 + (e & 31)];
        const uint q = ((e >> 5) & 1) ? (byte >> 4) : (byte & 15);
        return load_half(b) * sm.x * float(q) - load_half(b + 2) * sm.y;
    } else if (dt == DT_Q5_K) {
        device const uchar *b = row + (col / 256) * 176;
        const uint e = col & 255;
        const uint j = (e / 64) * 2 + ((e >> 5) & 1);
        const float2 sm = scale_min_k4(b + 4, j);
        const uint l = e & 31;
        const uint byte = b[48 + (e / 64) * 32 + l];
        const uint q = (((e >> 5) & 1) ? (byte >> 4) : (byte & 15)) + (((uint(b[16 + l]) >> j) & 1) << 4);
        return load_half(b) * sm.x * float(q) - load_half(b + 2) * sm.y;
    } else if (dt == DT_Q6_K) {
        device const uchar *b = row + (col / 256) * 210;
        const uint e = col & 255;
        const uint half_i = e / 128;
        const uint quad = (e % 128) / 32;
        const uint l = e & 31;
        const uint byte = b[half_i * 64 + (quad & 1) * 32 + l];
        const uint low = quad < 2 ? (byte & 15) : (byte >> 4);
        const uint high = (uint(b[128 + half_i * 32 + l]) >> (quad * 2)) & 3;
        const int q = int(low | (high << 4)) - 32;
        const int scale = int(as_type<char>(b[192 + half_i * 8 + l / 16 + quad * 2]));
        return load_half(b + 208) * float(scale) * float(q);
    }
    return 0.0f;
}

// Decode the 8 elements `e0 .. e0 + 7` of `row`, stored in format `dt` (a function constant of the caller), into lo and hi
// (e0 a multiple of 8, e0 + 8 <= the row length).
inline void load_8(int dt, device const uchar *row, uint e0, thread float4 &lo, thread float4 &hi) {
    if (dt == DT_F32) {
        device const packed_float4 *p = (device const packed_float4 *)(row + e0 * 4);
        lo = float4(p[0]);
        hi = float4(p[1]);
    } else if (dt == DT_F16) {
        device const packed_half4 *p = (device const packed_half4 *)(row + e0 * 2);
        lo = float4(p[0]);
        hi = float4(p[1]);
    } else if (dt == DT_BF16) {
        device const packed_ushort4 *p = (device const packed_ushort4 *)(row + e0 * 2);
        lo = as_type<float4>(uint4(p[0]) << 16);
        hi = as_type<float4>(uint4(p[1]) << 16);
    } else if (dt == DT_Q8_0) {
        device const uchar *b = row + (e0 >> 5) * 34;
        const float d = load_half(b);
        device const packed_char4 *q = (device const packed_char4 *)(b + 2 + (e0 & 31));
        lo = float4(q[0]) * d;
        hi = float4(q[1]) * d;
    } else if (dt == DT_Q4_0) {
        device const uchar *b = row + (e0 >> 5) * 18;
        const float d = load_half(b);
        const uint il = (e0 >> 3) & 3;
        device const packed_uchar4 *q = (device const packed_uchar4 *)(b + 2 + (il & 1) * 8);
        uint4 a = uint4(q[0]);
        uint4 c = uint4(q[1]);
        if (il < 2) {
            a &= 15;
            c &= 15;
        } else {
            a >>= 4;
            c >>= 4;
        }
        lo = (float4(a) - 8.0f) * d;
        hi = (float4(c) - 8.0f) * d;
    } else if (dt == DT_Q4_K || dt == DT_Q5_K) {
        const uint stride = dt == DT_Q4_K ? 144 : 176;
        device const uchar *b = row + (e0 >> 8) * stride;
        const uint s = (e0 >> 5) & 7;      // sub-block of 32 elements
        const uint l0 = e0 & 31;           // position inside it
        const float2 sm = scale_min_k4(b + 4, s);
        const float d1 = load_half(b) * sm.x;
        const float m1 = load_half(b + 2) * sm.y;
        device const uchar *qs = b + (dt == DT_Q4_K ? 16 : 48) + (s >> 1) * 32 + l0;
        uint4 a = uint4(*(device const packed_uchar4 *)qs);
        uint4 c = uint4(*(device const packed_uchar4 *)(qs + 4));
        if ((s & 1) != 0) {
            a >>= 4;
            c >>= 4;
        } else {
            a &= 15;
            c &= 15;
        }
        if (dt == DT_Q5_K) {
            device const uchar *qh = b + 16 + l0;
            a += ((uint4(*(device const packed_uchar4 *)qh) >> s) & 1) << 4;
            c += ((uint4(*(device const packed_uchar4 *)(qh + 4)) >> s) & 1) << 4;
        }
        lo = float4(a) * d1 - m1;
        hi = float4(c) * d1 - m1;
    } else if (dt == DT_Q6_K) {
        device const uchar *b = row + (e0 >> 8) * 210;
        const uint s = (e0 >> 5) & 7;
        const uint half_i = s >> 2;
        const uint quad = s & 3;
        const uint l0 = e0 & 31;
        const float ds = load_half(b + 208) * float(int(as_type<char>(b[192 + half_i * 8 + (l0 >> 4) + quad * 2])));
        device const uchar *ql = b + half_i * 64 + (quad & 1) * 32 + l0;
        device const uchar *qh = b + 128 + half_i * 32 + l0;
        uint4 a = uint4(*(device const packed_uchar4 *)ql);
        uint4 c = uint4(*(device const packed_uchar4 *)(ql + 4));
        if (quad < 2) {
            a &= 15;
            c &= 15;
        } else {
            a >>= 4;
            c >>= 4;
        }
        a |= ((uint4(*(device const packed_uchar4 *)qh) >> (quad * 2)) & 3) << 4;
        c |= ((uint4(*(device const packed_uchar4 *)(qh + 4)) >> (quad * 2)) & 3) << 4;
        lo = (float4(a) - 32.0f) * ds;
        hi = (float4(c) - 32.0f) * ds;
    }
}

// Store 8 decoded elements to threadgroup memory (16-byte aligned).
inline void store8(threadgroup float *dst, float4 lo, float4 hi) {
    *(threadgroup float4 *)dst = lo;
    *(threadgroup float4 *)(dst + 4) = hi;
}
