/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
 * FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
 * for the full text of the License.
 */
#include "kernel_operator.h"
#include "dynamic_mx_quant_launch.h"
#include "platform/platform_ascendc.h"
#include <algorithm>
#include <stdexcept>
#include <tuple>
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

namespace dmq {
template <class T> DEV unsigned bitsAt(GM_ADDR x, L i) {
  union {
    unsigned u;
    float f;
  } a;
  a.f = readf<T>(x, i);
  return a.u;
}
// Quantize using the input significand, avoiding device FP8 casts.
template <int mode> DEV unsigned encode(unsigned u, int scale, DmqParams p) {
  unsigned sign = u >> 31;
  int e = (u >> 23) & 255;
  if (scale == 255)
    return 0;
  unsigned m = (u & 0x7fffffu) | (e ? 0x800000u : 0);
  int relative = (e ? e : 1) - scale;
  int exp = relative < p.minExp ? p.minExp : relative;
  int shift = 23 - p.mantBits + exp - relative;
  unsigned q = shift >= 32 ? 0 : m >> shift;
  unsigned rem = shift >= 32 ? m : m - (q << shift);
  unsigned halfWay = shift >= 32 ? 0xffffffffu : 1u << (shift - 1);
  if (mode == 1 ? (sign && rem)
                : (rem > halfWay || (rem == halfWay && (mode == 2 || (q & 1)))))
    ++q;
  unsigned code = ((exp - p.minExp) << p.mantBits) + q;
  if (code > p.maxCode)
    code = p.maxCode;
  if (mode == 2 && !m)
    sign = 0;
  return code | (sign << (p.isFp4 ? 3 : 7));
}
template <class T, int mode>
__global__ __aicore__ void quantPort(GM_ADDR x, GM_ADDR y, GM_ADDR ms,
                                     DmqParams p) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  for (L o = 0; o < p.outer; o++)
    for (L b = 0; b < p.nBlocks; b++)
      for (L j = 0; j < p.inner; j++) {
        L start = b * p.bs,
          end = start + p.bs < p.axisLen ? start + p.bs : p.axisLen;
        unsigned peak = 0;
        for (L k = start; k < end; k++) {
          unsigned a =
              bitsAt<T>(x, (o * p.axisLen + k) * p.inner + j) & 0x7fffffff;
          if (a > peak)
            peak = a;
        }
        int scale = int(peak >> 23);
        if (scale != 255)
          scale = scale > p.expEmax ? scale - p.expEmax : 0;
        PTR(uint8_t, ms)[(o * p.nBlocks + b) * p.inner + j] = scale;
        for (L k = start; k < end; k++) {
          L i = (o * p.axisLen + k) * p.inner + j;
          unsigned code = encode<mode>(bitsAt<T>(x, i), scale, p);
          if (!p.isFp4)
            PTR(uint8_t, y)[i] = code;
          else if (i & 1)
            PTR(uint8_t, y)[i / 2] |= code << 4;
          else
            PTR(uint8_t, y)[i / 2] = code;
        }
      }
}
extern "C" void launch_dmq_half_rint_fp8(GM_ADDR x, GM_ADDR y, GM_ADDR ms,
                                         DmqParams p, int64_t numBlocks,
                                         void *stream) {
  quantPort<half, 0><<<1, nullptr, stream>>>(x, y, ms, p);
}
extern "C" void launch_dmq_half_rint_fp4(GM_ADDR x, GM_ADDR y, GM_ADDR ms,
                                         DmqParams p, int64_t numBlocks,
                                         void *stream) {
  quantPort<half, 0><<<1, nullptr, stream>>>(x, y, ms, p);
}
extern "C" void launch_dmq_half_floor_fp8(GM_ADDR x, GM_ADDR y, GM_ADDR ms,
                                          DmqParams p, int64_t numBlocks,
                                          void *stream) {
  quantPort<half, 1><<<1, nullptr, stream>>>(x, y, ms, p);
}
extern "C" void launch_dmq_half_floor_fp4(GM_ADDR x, GM_ADDR y, GM_ADDR ms,
                                          DmqParams p, int64_t numBlocks,
                                          void *stream) {
  quantPort<half, 1><<<1, nullptr, stream>>>(x, y, ms, p);
}
extern "C" void launch_dmq_half_round_fp8(GM_ADDR x, GM_ADDR y, GM_ADDR ms,
                                          DmqParams p, int64_t numBlocks,
                                          void *stream) {
  quantPort<half, 2><<<1, nullptr, stream>>>(x, y, ms, p);
}
extern "C" void launch_dmq_half_round_fp4(GM_ADDR x, GM_ADDR y, GM_ADDR ms,
                                          DmqParams p, int64_t numBlocks,
                                          void *stream) {
  quantPort<half, 2><<<1, nullptr, stream>>>(x, y, ms, p);
}
extern "C" void launch_dmq_bf16_rint_fp8(GM_ADDR x, GM_ADDR y, GM_ADDR ms,
                                         DmqParams p, int64_t numBlocks,
                                         void *stream) {
  quantPort<uint16_t, 0><<<1, nullptr, stream>>>(x, y, ms, p);
}
extern "C" void launch_dmq_bf16_rint_fp4(GM_ADDR x, GM_ADDR y, GM_ADDR ms,
                                         DmqParams p, int64_t numBlocks,
                                         void *stream) {
  quantPort<uint16_t, 0><<<1, nullptr, stream>>>(x, y, ms, p);
}
extern "C" void launch_dmq_bf16_floor_fp8(GM_ADDR x, GM_ADDR y, GM_ADDR ms,
                                          DmqParams p, int64_t numBlocks,
                                          void *stream) {
  quantPort<uint16_t, 1><<<1, nullptr, stream>>>(x, y, ms, p);
}
extern "C" void launch_dmq_bf16_floor_fp4(GM_ADDR x, GM_ADDR y, GM_ADDR ms,
                                          DmqParams p, int64_t numBlocks,
                                          void *stream) {
  quantPort<uint16_t, 1><<<1, nullptr, stream>>>(x, y, ms, p);
}
extern "C" void launch_dmq_bf16_round_fp8(GM_ADDR x, GM_ADDR y, GM_ADDR ms,
                                          DmqParams p, int64_t numBlocks,
                                          void *stream) {
  quantPort<uint16_t, 2><<<1, nullptr, stream>>>(x, y, ms, p);
}
extern "C" void launch_dmq_bf16_round_fp4(GM_ADDR x, GM_ADDR y, GM_ADDR ms,
                                          DmqParams p, int64_t numBlocks,
                                          void *stream) {
  quantPort<uint16_t, 2><<<1, nullptr, stream>>>(x, y, ms, p);
}
} // namespace dmq
