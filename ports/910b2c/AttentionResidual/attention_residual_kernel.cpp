/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR
 * A PARTICULAR PURPOSE. See LICENSE in the root of the software repository for
 * the full text of the License.
 */
#include <stdexcept>
#include <algorithm>
#include <tuple>
#include "kernel_operator.h"
#include "platform/platform_ascendc.h"
#include "attention_residual_launch.h"
static int64_t blocks(int64_t n) {
  int64_t aiv =
      platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAiv();
  return std::max<int64_t>(1, std::min(aiv, n));
}

using L = int64_t;
#define DEV __aicore__ inline
#define PTR(T, p) ((__gm__ T *)(p))
template <class T> DEV float readf(GM_ADDR p, L i) {
  if constexpr (std::is_same<T, uint16_t>::value) {
    union {
      uint32_t u;
      float f;
    } bits;
    bits.u = uint32_t(PTR(uint16_t, p)[i]) << 16;
    return bits.f;
  } else
    return float(PTR(T, p)[i]);
}
template <class T> DEV void writef(GM_ADDR p, L i, float x) {
  if constexpr (std::is_same<T, uint16_t>::value) {
    union {
      uint32_t u;
      float f;
    } bits;
    bits.f = x;
    PTR(uint16_t, p)
    [i] = uint16_t((bits.u + 32767 + ((bits.u >> 16) & 1)) >> 16);
  } else
    PTR(T, p)[i] = T(x);
}

// Exact conversion for nonnegative dimension indices below 2^23.
DEV float coord(unsigned i) {
  union {
    unsigned u;
    float f;
  } a;
  a.u = 0x4b000000u + i;
  return a.f - 8388608.f;
}

// Range reduction by log(2), FP32 exp polynomial on [-log(2)/2,log(2)/2].
DEV float ex(float x) {
  if (x < -87.f)
    return 0;
  if (x > 88.f)
    x = 88.f;
  union {
    float f;
    unsigned u;
  } a, b;
  a.f = 12582912.f + x * 1.44269504089f;
  float n = a.f - 12582912.f;
  float r = (x - n * 0.693145751953125f) - n * 1.42860677e-6f;
  b.u = (a.u - 0x4b400000u + 127u) << 23;
  return b.f *
         (1.f +
          r * (1.f + r * (0.5f + r * (0.16666667f +
                                      r * (0.041666667f +
                                           r * (0.008333333f +
                                                r * (0.001388889f +
                                                     r * 0.000198413f)))))));
}
DEV float invRoot(float x) {
  union {
    unsigned u;
    float f;
  } a;
  a.f = x;
  a.u = 0x5f3759df - (a.u >> 1);
  float y = a.f;
  for (int i = 0; i < 4; i++)
    y = y * (1.5f - 0.5f * x * y * y);
  return y;
}

template <class T>
__global__ __aicore__ void residual(GM_ADDR stack, GM_ADDR x, GM_ADDR w,
                                    GM_ADDR g, GM_ADDR out, L N, L rows, L D,
                                    float alpha, float eps) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  for (L i = AscendC::GetBlockIdx(); i < rows; i += AscendC::GetBlockNum()) {
    float score[64], maximum = -3.e38f;
    for (L k = 0; k < N; k++) {
      float norm = 0, dot = 0;
      for (L j = 0; j < D; ++j) {
        float v = readf<T>(stack, (k * rows + i) * D + j);
        norm += v * v;
        dot += v * readf<T>(w, j) * readf<T>(g, j);
      }
      score[k] = dot * invRoot(norm + coord(D) * eps);
      if (score[k] > maximum)
        maximum = score[k];
    }
    float sum = 0;
    for (L k = 0; k < N; k++) {
      score[k] = ex(score[k] - maximum);
      sum += score[k];
    }
    for (L j = 0; j < D; ++j) {
      float s = 0;
      for (L k = 0; k < N; k++)
        s += score[k] * readf<T>(stack, (k * rows + i) * D + j);
      writef<T>(out, i * D + j,
                (1.f - alpha) * readf<T>(x, i * D + j) + alpha * s / sum);
    }
  }
}
extern "C" void launch_attention_residual_bfloat16(
    GM_ADDR vStack, GM_ADDR x, GM_ADDR w, GM_ADDR gamma, GM_ADDR y, int64_t N,
    int64_t B, int64_t T, int64_t D, float alpha, float epsilon, void *stream) {
  residual<uint16_t><<<D % 32 ? 1 : blocks(B * T), nullptr, stream>>>(
      vStack, x, w, gamma, y, N, B * T, D, alpha, epsilon);
}
extern "C" void launch_attention_residual_float16(
    GM_ADDR vStack, GM_ADDR x, GM_ADDR w, GM_ADDR gamma, GM_ADDR y, int64_t N,
    int64_t B, int64_t T, int64_t D, float alpha, float epsilon, void *stream) {
  residual<half><<<D % 32 ? 1 : blocks(B * T), nullptr, stream>>>(
      vStack, x, w, gamma, y, N, B * T, D, alpha, epsilon);
}
