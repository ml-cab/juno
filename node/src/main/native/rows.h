/*
 * Copyright 2026 Dmytro Soloviov (soulaway)
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
/*
 * The row kernels, included once per instruction level (NAME, TARGET and DOT from juno_cpu.c).
 *
 * juno_rows: out[r * batch + b] = dot(weight row r, activation row b) for `rows` rows of `cols` weights at `w`, of GGUF
 * tensor type `type`, and `batch` activations: q holds their 8-bit values, d the scale of each 32, sum the sum of each
 * 32 (Q4_K, Q5_K) or 16 (Q6_K). Four activation rows share each weight load, the rest go one at a time, and both forms
 * add in the same order: an output does not depend on the batch around it.
 */

#define INLINE static inline TARGET __attribute__((always_inline))
typedef const __attribute__((aligned(1), may_alias)) uint64_t *NAME(u64);

INLINE float NAME(hsum)(__m256 v) {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  return _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
}

INLINE __m256i NAME(load)(const void *p) { return _mm256_loadu_si256((const __m256i *)p); }

INLINE float NAME(f16)(const uint8_t *p) { return _cvtsh_ss((uint16_t)(p[0] | p[1] << 8)); }

/* acc + f * (the sums of w's products with x) */
INLINE __m256 NAME(add)(__m256 acc, __m256i w, const int8_t *x, __m256 f) {
  return _mm256_fmadd_ps(_mm256_cvtepi32_ps(DOT(w, NAME(load)(x))), f, acc);
}

/*
 * Q4_K and Q5_K, per 256 weights: d f16, dmin f16, 12 bytes of 6-bit scales and minimums, then for Q5_K 32 bytes of
 * fifth bits, and 128 bytes of nibbles. The low nibbles of each 32 bytes are one sub-block of 32, the high ones the next.
 */
INLINE void NAME(q45k)(const uint8_t *w, int64_t cols, const int8_t *q, const float *d, const int32_t *sum, float *out,
    const int n, const int five) {
  const __m256i low = _mm256_set1_epi8(15), top = _mm256_set1_epi8(16);
  const int64_t groups = cols / 32;
  __m256 lo[4], hi[4], off[4];
  for (int k = 0; k < n; k++)
    lo[k] = hi[k] = off[k] = _mm256_setzero_ps();
  for (int64_t b = 0; b < cols / 256; b++, w += five ? 176 : 144) {
    const uint64_t h0 = *(NAME(u64))w, h1 = *(NAME(u64))(w + 8);
    const uint64_t a = (h0 >> 32) | (h1 << 32), c = h1 >> 32;
    const uint64_t six = a & 0x3F3F3F3F3F3F3F3FULL, two = (a >> 6) & 0x0303030303030303ULL;
    const uint64_t scales = (six & 0xFFFFFFFFULL) | (((c & 0x0F0F0F0FULL) | ((two & 0xFFFFFFFFULL) << 4)) << 32);
    const uint64_t mins = (six >> 32) | ((((c >> 4) & 0x0F0F0F0FULL) | ((two >> 32) << 4)) << 32);
    const __m256 sc = _mm256_mul_ps(_mm256_set1_ps(NAME(f16)(w)),
        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((int64_t)scales))));
    const __m256 mn = _mm256_mul_ps(_mm256_set1_ps(NAME(f16)(w + 2)),
        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((int64_t)mins))));
    float f[4][8];
    for (int k = 0; k < n; k++) {
      const __m256 xd = _mm256_loadu_ps(d + k * groups + b * 8);
      const __m256 xs = _mm256_cvtepi32_ps(NAME(load)(sum + k * groups + b * 8));
      _mm256_storeu_ps(f[k], _mm256_mul_ps(sc, xd));
      off[k] = _mm256_fmadd_ps(mn, _mm256_mul_ps(xd, xs), off[k]);
    }
    const __m256i bits = five ? NAME(load)(w + 16) : low;
    const uint8_t *nibbles = w + (five ? 48 : 16);
    for (int g = 0; g < 4; g++) {
      const __m256i v = NAME(load)(nibbles + 32 * g);
      __m256i v0 = _mm256_and_si256(v, low), v1 = _mm256_and_si256(_mm256_srli_epi16(v, 4), low);
      if (five) {
        /* bit 2g of each byte is the fifth bit of the low sub-block, bit 2g + 1 of the high one */
        const __m128i up = _mm_cvtsi32_si128(4), dn0 = _mm_cvtsi32_si128(2 * g), dn1 = _mm_cvtsi32_si128(2 * g + 1);
        v0 = _mm256_or_si256(v0, _mm256_and_si256(_mm256_sll_epi16(_mm256_srl_epi16(bits, dn0), up), top));
        v1 = _mm256_or_si256(v1, _mm256_and_si256(_mm256_sll_epi16(_mm256_srl_epi16(bits, dn1), up), top));
      }
      for (int k = 0; k < n; k++) {
        const int8_t *x = q + k * cols + b * 256 + g * 64;
        lo[k] = NAME(add)(lo[k], v0, x, _mm256_broadcast_ss(&f[k][2 * g]));
        hi[k] = NAME(add)(hi[k], v1, x + 32, _mm256_broadcast_ss(&f[k][2 * g + 1]));
      }
    }
  }
  for (int k = 0; k < n; k++)
    out[k] = NAME(hsum)(_mm256_sub_ps(_mm256_add_ps(lo[k], hi[k]), off[k]));
}

/*
 * Q6_K, per 256 weights: 128 bytes of low nibbles, 64 of high bit pairs, 16 signed scales, d f16. Each half has four
 * vectors of 32 weights, each two sub-blocks of 16, one per 128-bit lane. Weights are stored plus 32.
 */
INLINE void NAME(q6k)(const uint8_t *w, int64_t cols, const int8_t *q, const float *d, const int32_t *sum16, float *out,
    const int n) {
  const __m256i low = _mm256_set1_epi8(15), top = _mm256_set1_epi8(48), twice = _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3);
  const int64_t groups = cols / 32;
  __m256 acc0[4], acc1[4], off[4];
  for (int k = 0; k < n; k++)
    acc0[k] = acc1[k] = off[k] = _mm256_setzero_ps();
  for (int64_t b = 0; b < cols / 256; b++, w += 210) {
    const __m256 scale = _mm256_set1_ps(NAME(f16)(w + 208));
    for (int half = 0; half < 2; half++) {
      const __m256 sc = _mm256_mul_ps(scale,
          _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(w + 192 + 8 * half)))));
      const int64_t at = b * 8 + half * 4;
      float f[4][8];
      for (int k = 0; k < n; k++) {
        const __m256 xd = _mm256_permutevar8x32_ps(_mm256_castps128_ps256(_mm_loadu_ps(d + k * groups + at)), twice);
        const __m256 fk = _mm256_mul_ps(sc, xd);
        _mm256_storeu_ps(f[k], fk);
        off[k] = _mm256_fmadd_ps(fk, _mm256_cvtepi32_ps(NAME(load)(sum16 + 2 * (k * groups + at))), off[k]);
      }
      const __m256i a = NAME(load)(w + 64 * half), c = NAME(load)(w + 64 * half + 32), h = NAME(load)(w + 128 + 32 * half);
      const __m256i v[4] = {
        _mm256_or_si256(_mm256_and_si256(a, low), _mm256_and_si256(_mm256_slli_epi16(h, 4), top)),
        _mm256_or_si256(_mm256_and_si256(c, low), _mm256_and_si256(_mm256_slli_epi16(h, 2), top)),
        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a, 4), low), _mm256_and_si256(h, top)),
        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(c, 4), low), _mm256_and_si256(_mm256_srli_epi16(h, 2), top)) };
      for (int j = 0; j < 4; j++)
        for (int k = 0; k < n; k++) {
          const __m256 fj = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_broadcast_ss(&f[k][2 * j])),
              _mm_broadcast_ss(&f[k][2 * j + 1]), 1);
          const int8_t *x = q + k * cols + b * 256 + half * 128 + j * 32;
          if (j & 1)
            acc1[k] = NAME(add)(acc1[k], v[j], x, fj);
          else
            acc0[k] = NAME(add)(acc0[k], v[j], x, fj);
        }
    }
  }
  for (int k = 0; k < n; k++)
    out[k] = NAME(hsum)(_mm256_fnmadd_ps(_mm256_set1_ps(32.0f), off[k], _mm256_add_ps(acc0[k], acc1[k])));
}

/* Q8_0, per 32 weights: d f16 and 32 signed bytes, taken as |w| times x with w's sign. */
INLINE void NAME(q80)(const uint8_t *w, int64_t cols, const int8_t *q, const float *d, float *out, const int n) {
  const int64_t groups = cols / 32;
  __m256 acc[4][2];
  for (int k = 0; k < n; k++)
    acc[k][0] = acc[k][1] = _mm256_setzero_ps();
  for (int64_t g = 0; g < groups; g++, w += 34) {
    const __m256i v = NAME(load)(w + 2), abs = _mm256_abs_epi8(v);
    const float scale = NAME(f16)(w);
    for (int k = 0; k < n; k++) {
      const __m256i x = _mm256_sign_epi8(NAME(load)(q + k * cols + g * 32), v);
      acc[k][g & 1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(DOT(abs, x)), _mm256_set1_ps(scale * d[k * groups + g]), acc[k][g & 1]);
    }
  }
  for (int k = 0; k < n; k++)
    out[k] = NAME(hsum)(_mm256_add_ps(acc[k][0], acc[k][1]));
}

INLINE void NAME(row)(int32_t type, const uint8_t *w, int64_t cols, const int8_t *q, const float *d, const int32_t *sum,
    float *out, const int n) {
  switch (type) {
  case 12: NAME(q45k)(w, cols, q, d, sum, out, n, 0); break;
  case 13: NAME(q45k)(w, cols, q, d, sum, out, n, 1); break;
  case 14: NAME(q6k)(w, cols, q, d, sum, out, n); break;
  default: NAME(q80)(w, cols, q, d, out, n);
  }
}

EXPORT TARGET void NAME(juno_rows)(int32_t type, const uint8_t *w, int64_t w_off, int64_t row_bytes, int64_t cols,
    int64_t rows, const int8_t *q, const float *d, const int32_t *sum, int64_t batch, float *out, int64_t out_off) {
  const int64_t groups = cols / 32, sums = type == 14 ? 2 * groups : groups;
  w += w_off;
  out += out_off;
  int64_t b = 0;
  for (; b + 4 <= batch; b += 4)
    for (int64_t r = 0; r < rows; r++)
      NAME(row)(type, w + r * row_bytes, cols, q + b * cols, d + b * groups, sum + b * sums, out + r * batch + b, 4);
  for (; b < batch; b++)
    for (int64_t r = 0; r < rows; r++)
      NAME(row)(type, w + r * row_bytes, cols, q + b * cols, d + b * groups, sum + b * sums, out + r * batch + b, 1);
}
#undef INLINE
