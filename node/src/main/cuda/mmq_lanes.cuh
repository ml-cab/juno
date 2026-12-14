/*
 * One lane's share of a packed-weight GEMV for Q2_K, Q3_K, Q8_0, Q4_0 and IQ4_NL: what the lane loads from its weight row,
 * and the float it adds to its accumulator for one activation row packed as Q8_1. q4k_gemv.cu's single-row GEMVs and
 * batched_decode.cu's rows GEMVs both call these, so a batched row takes exactly the float operations of one
 * request's GEMV (KQuantGemvRowsTest holds the two to bit equality).
 *
 * Include after dp4a, byte_of and q8_scale are defined (kquant_gemv.cuh, or batched_decode.cu's own copies).
 *
 * Lane mapping as q4k_gemv.cu: 8 lanes per 256-weight super-block b, lane l owning weights 32l .. 32l + 31 of it,
 * which is Q8_1 block 8b + l of the activation row. Device layouts per super-block (DeviceQ4KMatrix, MmqLayout):
 *   Q2_K  [scales:16][qs:64][d:f16][dmin:f16]              84 bytes, as in the file
 *   Q3_K  [hmask:32][qs:64][scales:12][d:f16][pad:2]       112 bytes (110 in the file)
 *   Q8_0  8 x [d:f16][pad:2][qs:32 int8]                   288 bytes (8 x 34 in the file)
 *   Q4_0  8 x [d:f16][pad:2][qs:16]                        160 bytes (8 x 18 in the file)
 *   IQ4_NL as Q4_0                                         160 bytes (8 x 18 in the file)
 * Q2_K and Q3_K: weights 32l .. 32l + 31 are half n = l >> 2, shift 2j with j = l & 3: the first 16 from qs bytes
 * 32n .. 32n + 15, the second 16 from 32n + 16 .. 32n + 31, each half with its own 16-weight scale (index 8n + 2j
 * and 8n + 2j + 1); Q3_K's third bit is bit 4n + j of hmask byte i (i = the weight's position in its half, + 16 for
 * the second half), and the weight is (low2 | bit << 2) - 4.
 * Q4_0: weight i < 16 in the low nibble of qs byte i, weight 16 + i in its high nibble; w = (q - 8) * d.
 * IQ4_NL: the nibbles of Q4_0, each an index into 16 signed byte values (GgufIqGrids.IQ4NL_VALUES); w = d * v[q].
 * The lane looks the values up in registers (iq4nl_values below) and dots them like Q8_0's bytes.
 */
#pragma once
#include <stdint.h>
#include <cuda_fp16.h>

#define MMQ_Q2K_SLOT 84
#define MMQ_Q3K_SLOT 112
#define MMQ_Q80_SLOT 288
#define MMQ_Q40_SLOT 160
#define MMQ_IQ4NL_SLOT 160

static __device__ __forceinline__ int mmq_dot4(const uint32_t* w, const int* u, int acc) {
    return dp4a((int)w[0], u[0], dp4a((int)w[1], u[1], dp4a((int)w[2], u[2], dp4a((int)w[3], u[3], acc))));
}

static __device__ __forceinline__ int mmq_sum4(const int* u) {
    const int ones = 0x01010101;
    return dp4a(ones, u[0], dp4a(ones, u[1], dp4a(ones, u[2], dp4a(ones, u[3], 0))));
}

static __device__ __forceinline__ float mmq_half(const uint8_t* p) {
    return __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(p)));
}

/* Q3_K's 16 six-bit scales, word kk (scales 4kk .. 4kk + 3, biased by 32), from the 12 scale bytes at s. */
static __device__ __forceinline__ uint32_t q3k_scale_word(const uint8_t* s, int kk) {
    const uint32_t* a = reinterpret_cast<const uint32_t*>(s);
    const uint32_t lo = ((kk & 1) ? a[1] : a[0]) >> (4 * (kk >> 1));
    return (lo & 0x0F0F0F0Fu) | (((a[2] >> (2 * kk)) & 0x03030303u) << 4);
}

struct MmqLane {
    uint32_t lo[4];  /* weights 0..15 of the lane's 32, four per int */
    uint32_t hi[4];  /* weights 16..31 (Q8_0: also signed bytes) */
    float s0, s1;    /* Q2_K / Q3_K: d * scale of each 16-weight half; Q8_0 / Q4_0: d */
    float m0, m1;    /* Q2_K: dmin * min of each half */
};

static __device__ __forceinline__ void q2k_lane_load(const uint8_t* rp, int b, int l, MmqLane& w) {
    const uint8_t* blk = rp + (size_t)b * MMQ_Q2K_SLOT;
    const int n = l >> 2, sh = 2 * (l & 3);
    const uint32_t* q = reinterpret_cast<const uint32_t*>(blk + 16 + 32 * n);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        w.lo[i] = (q[i] >> sh) & 0x03030303u;
        w.hi[i] = (q[4 + i] >> sh) & 0x03030303u;
    }
    const uint32_t sa = blk[8 * n + sh], sb = blk[8 * n + sh + 1];
    const float d = mmq_half(blk + 80), dmin = mmq_half(blk + 82);
    w.s0 = d * (float)(sa & 15);
    w.s1 = d * (float)(sb & 15);
    w.m0 = dmin * (float)(sa >> 4);
    w.m1 = dmin * (float)(sb >> 4);
}

static __device__ __forceinline__ float q2k_lane_dot(const MmqLane& w, const uint8_t* q8) {
    const int* u = reinterpret_cast<const int*>(q8 + 4);
    const int da = mmq_dot4(w.lo, u, 0), db = mmq_dot4(w.hi, u + 4, 0);
    const int sa = mmq_sum4(u), sb = mmq_sum4(u + 4);
    return q8_scale(q8) * (w.s0 * (float)da + w.s1 * (float)db - w.m0 * (float)sa - w.m1 * (float)sb);
}

static __device__ __forceinline__ void q3k_lane_load(const uint8_t* rp, int b, int l, MmqLane& w) {
    const uint8_t* blk = rp + (size_t)b * MMQ_Q3K_SLOT;
    const int n = l >> 2, j = l & 3, sh = 2 * j, mb = 4 * n + j;
    const uint32_t* q = reinterpret_cast<const uint32_t*>(blk + 32 + 32 * n);
    const uint32_t* hm = reinterpret_cast<const uint32_t*>(blk);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        w.lo[i] = (uint32_t)__vsubss4((int)(((q[i] >> sh) & 0x03030303u) | (((hm[i] >> mb) & 0x01010101u) << 2)),
                0x04040404);
        w.hi[i] = (uint32_t)__vsubss4(
                (int)(((q[4 + i] >> sh) & 0x03030303u) | (((hm[4 + i] >> mb) & 0x01010101u) << 2)), 0x04040404);
    }
    const uint32_t word = q3k_scale_word(blk + 96, 2 * n + (j >> 1));
    const int e = 2 * (j & 1);
    const float d = mmq_half(blk + 108);
    w.s0 = d * (float)((int)byte_of(word, e) - 32);
    w.s1 = d * (float)((int)byte_of(word, e + 1) - 32);
}

static __device__ __forceinline__ float q3k_lane_dot(const MmqLane& w, const uint8_t* q8) {
    const int* u = reinterpret_cast<const int*>(q8 + 4);
    const int da = mmq_dot4(w.lo, u, 0), db = mmq_dot4(w.hi, u + 4, 0);
    return q8_scale(q8) * (w.s0 * (float)da + w.s1 * (float)db);
}

static __device__ __forceinline__ void q8_0_lane_load(const uint8_t* rp, int b, int l, MmqLane& w) {
    const uint8_t* blk = rp + (size_t)b * MMQ_Q80_SLOT + 36 * l;
    const uint32_t* q = reinterpret_cast<const uint32_t*>(blk + 4);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        w.lo[i] = q[i];
        w.hi[i] = q[4 + i];
    }
    w.s0 = mmq_half(blk);
}

static __device__ __forceinline__ float q8_0_lane_dot(const MmqLane& w, const uint8_t* q8) {
    const int* u = reinterpret_cast<const int*>(q8 + 4);
    const int dt = mmq_dot4(w.lo, u, mmq_dot4(w.hi, u + 4, 0));
    return w.s0 * (q8_scale(q8) * (float)dt);
}

static __device__ __forceinline__ void q4_0_lane_load(const uint8_t* rp, int b, int l, MmqLane& w) {
    const uint8_t* blk = rp + (size_t)b * MMQ_Q40_SLOT + 20 * l;
    const uint32_t* q = reinterpret_cast<const uint32_t*>(blk + 4);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        w.lo[i] = q[i] & 0x0F0F0F0Fu;
        w.hi[i] = (q[i] >> 4) & 0x0F0F0F0Fu;
    }
    w.s0 = mmq_half(blk);
}

static __device__ __forceinline__ float q4_0_lane_dot(const MmqLane& w, const uint8_t* q8) {
    const int* u = reinterpret_cast<const int*>(q8 + 4);
    const int dt = mmq_dot4(w.lo, u, mmq_dot4(w.hi, u + 4, 0));
    const int s = mmq_sum4(u) + mmq_sum4(u + 4);
    return w.s0 * (q8_scale(q8) * (float)(dt - 8 * s));
}

/*
 * IQ4_NL's 16 values as signed bytes, four per word: -127 -104 -83 -65 | -49 -35 -22 -10 | 1 13 25 38 | 53 69 89 113.
 * Indices 0..7 come from the first two words, 8..15 from the last two.
 */
#define IQ4NL_W0 0xBFAD9881u
#define IQ4NL_W1 0xF6EADDCFu
#define IQ4NL_W2 0x26190D01u
#define IQ4NL_W3 0x71594535u

/*
 * q holds eight 4-bit indices, two per byte (byte k: index of weight k in its low nibble, of weight 16 + k in its high
 * nibble, as a Q4_0 qs word). Returns the values of weights 0..3 in lo and of weights 16..19 in hi, one signed byte
 * each. For the four indices of bytes 0 and 1 (then 2 and 3), __byte_perm picks the value among indices 0..7 and among
 * 8..15 by the index's low three bits; a third __byte_perm keeps, per byte, the one the index's bit 3 names. Both
 * selectors are built once for the whole word: __byte_perm reads the low three bits of each of a selector's four low
 * nibbles (the mask below states it; the compiler emits it either way).
 */
static __device__ __forceinline__ void iq4nl_values(uint32_t q, uint32_t& lo, uint32_t& hi) {
    const uint32_t sel = q & 0x77777777u;
    const uint32_t pick = 0x32103210u | ((q >> 1) & 0x44444444u);
    /* bytes: values of weights 0, 16, 1, 17 (then 2, 18, 3, 19) */
    const uint32_t p0 = __byte_perm(__byte_perm(IQ4NL_W0, IQ4NL_W1, sel), __byte_perm(IQ4NL_W2, IQ4NL_W3, sel), pick);
    const uint32_t s1 = sel >> 16, k1 = pick >> 16;
    const uint32_t p1 = __byte_perm(__byte_perm(IQ4NL_W0, IQ4NL_W1, s1), __byte_perm(IQ4NL_W2, IQ4NL_W3, s1), k1);
    lo = __byte_perm(p0, p1, 0x6420u);
    hi = __byte_perm(p0, p1, 0x7531u);
}

static __device__ __forceinline__ void iq4_nl_lane_load(const uint8_t* rp, int b, int l, MmqLane& w) {
    const uint8_t* blk = rp + (size_t)b * MMQ_IQ4NL_SLOT + 20 * l;
    const uint32_t* q = reinterpret_cast<const uint32_t*>(blk + 4);
#pragma unroll
    for (int i = 0; i < 4; i++)
        iq4nl_values(q[i], w.lo[i], w.hi[i]);
    w.s0 = mmq_half(blk);
}

#define MMQ_Q2K 3
#define MMQ_Q3K 4
#define MMQ_Q80 5
#define MMQ_Q40 6
#define MMQ_IQ4NL 7

template <int T>
static __device__ __forceinline__ void mmq_lane_load(const uint8_t* rp, int b, int l, MmqLane& w) {
    if (T == MMQ_Q2K) q2k_lane_load(rp, b, l, w);
    else if (T == MMQ_Q3K) q3k_lane_load(rp, b, l, w);
    else if (T == MMQ_Q80) q8_0_lane_load(rp, b, l, w);
    else if (T == MMQ_IQ4NL) iq4_nl_lane_load(rp, b, l, w);
    else q4_0_lane_load(rp, b, l, w);
}

template <int T>
static __device__ __forceinline__ float mmq_lane_dot(const MmqLane& w, const uint8_t* q8) {
    if (T == MMQ_Q2K) return q2k_lane_dot(w, q8);
    if (T == MMQ_Q3K) return q3k_lane_dot(w, q8);
    if (T == MMQ_Q80 || T == MMQ_IQ4NL) return q8_0_lane_dot(w, q8);
    return q4_0_lane_dot(w, q8);
}

template <int T>
static __device__ __forceinline__ int mmq_slot_bytes() {
    return T == MMQ_Q2K ? MMQ_Q2K_SLOT : T == MMQ_Q3K ? MMQ_Q3K_SLOT : T == MMQ_Q80 ? MMQ_Q80_SLOT
         : T == MMQ_IQ4NL ? MMQ_IQ4NL_SLOT : MMQ_Q40_SLOT;
}
