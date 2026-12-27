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
 * Juno's native CPU kernels, x86-64. Built by build.sh into the node module's resources; called by CpuNativeKernels.
 * No libc symbol is used, so the library loads on any Linux C library.
 */
#include <immintrin.h>
#include <stdint.h>

#define EXPORT __attribute__((visibility("default")))
#define BASE "avx2,fma,f16c"

/* Raised when a signature or a meaning changes; CpuNativeKernels refuses another number. */
EXPORT int32_t juno_cpu_abi(void) { return 1; }

/* 0: none of these kernels run here; 1: AVX2, FMA and F16C; 2: AVX-VNNI too. */
EXPORT int32_t juno_cpu_level(void) {
  __builtin_cpu_init();
  if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") || !__builtin_cpu_supports("f16c"))
    return 0;
  return __builtin_cpu_supports("avxvnni") ? 2 : 1;
}

/*
 * One activation row to 8 bits: per 32 values the scale max|x| / 127, the values floor(x / scale + 0.5), and their sums
 * per 32 (sum) and per 16 (sum16), as CpuIntegerKernels.Q8Activation computes them. A NaN in a group makes its scale NaN, so it reaches the output.
 */
EXPORT __attribute__((target(BASE)))
void juno_quantize(const float *x, int64_t cols, int8_t *q, float *d, int32_t *sum, int32_t *sum16) {
  const __m256 sign = _mm256_set1_ps(-0.0f), half = _mm256_set1_ps(0.5f);
  const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
  for (int64_t o = 0; o < cols; o += 32, x += 32, q += 32) {
    __m256 v[4], m = _mm256_setzero_ps(), nan = m;
    for (int i = 0; i < 4; i++) {
      v[i] = _mm256_loadu_ps(x + 8 * i);
      m = _mm256_max_ps(m, _mm256_andnot_ps(sign, v[i]));
      nan = _mm256_or_ps(nan, _mm256_cmp_ps(v[i], v[i], _CMP_UNORD_Q));
    }
    __m128 h = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
    h = _mm_max_ps(h, _mm_movehl_ps(h, h));
    float amax = _mm_cvtss_f32(_mm_max_ss(h, _mm_shuffle_ps(h, h, 1)));
    if (_mm256_movemask_ps(nan))
      amax = __builtin_nanf("");
    float scale = amax / 127.0f;
    __m256 inv = _mm256_set1_ps(scale == 0.0f ? 0.0f : 1.0f / scale);
    __m256i n[4];
    for (int i = 0; i < 4; i++)
      n[i] = _mm256_cvttps_epi32(_mm256_floor_ps(_mm256_add_ps(_mm256_mul_ps(v[i], inv), half)));

    __m256i b = _mm256_packs_epi16(_mm256_packs_epi32(n[0], n[1]), _mm256_packs_epi32(n[2], n[3]));
    _mm256_storeu_si256((__m256i *)q, _mm256_permutevar8x32_epi32(b, order));
    for (int h2 = 0; h2 < 2; h2++) {
      const __m256i s = _mm256_add_epi32(n[2 * h2], n[2 * h2 + 1]);
      __m128i t = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
      t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0x4E));
      sum16[(o >> 4) + h2] = _mm_cvtsi128_si32(_mm_add_epi32(t, _mm_shuffle_epi32(t, 0xB1)));
    }
    d[o >> 5] = scale;
    sum[o >> 5] = sum16[o >> 4] + sum16[(o >> 4) + 1];
  }
}

/* Eight 32-bit sums of four products, unsigned byte by signed byte. */
#define NAME(f) f##_avx2
#define TARGET __attribute__((target(BASE)))
/* two products of at most 128 x 127 stay below 2^15 */
#define DOT(w, x) _mm256_madd_epi16(_mm256_maddubs_epi16(w, x), _mm256_set1_epi16(1))
#include "rows.h"
#undef NAME
#undef TARGET
#undef DOT

#define NAME(f) f##_vnni
#define TARGET __attribute__((target(BASE ",avxvnni")))
#define DOT(w, x) _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w, x)
#include "rows.h"
