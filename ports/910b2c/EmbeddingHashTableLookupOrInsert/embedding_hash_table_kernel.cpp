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
#include "embedding_hash_table_launch.h"
#include "kernel_operator.h"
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

// Exact conversion for nonnegative dimension indices below 2^23.
DEV float coord(unsigned i) {
  union {
    unsigned u;
    float f;
  } a;
  a.u = 0x4b000000u + i;
  return a.f - 8388608.f;
}

// Serial ownership preserves the first insertion into each initially empty
// slot.
__global__ __aicore__ void lookupPort(GM_ADDR tk, GM_ADDR tv, GM_ADDR k,
                                      GM_ADDR y, GM_ADDR f, GM_ADDR win, int n,
                                      int b, int d, bool filter, L skip) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  for (int j = 0; j < b; j++)
    PTR(int, win)[j] = -1;
  for (L i = 0; i < n; i++) {
    L key = PTR(L, k)[i];
    bool active = !filter || key != skip;
    L slot = active ? key % b : 0;
    bool hit = PTR(L, tk)[slot] >= 0;
    int first = PTR(int, win)[slot];
    if (active && !hit && first < 0) {
      first = i;
      PTR(int, win)[slot] = first;
    }
    PTR(int, f)[i] = !active ? 0 : (!hit && first == i ? 1 : 2);
    unsigned seed =
        active && !hit ? unsigned(PTR(L, k)[first]) * 2654435761u : 0;
    for (L j = 0; j < d; j++)
      PTR(float, y)
      [i * d + j] = !active ? 0.f
                    : hit ? PTR(float, tv)[slot * d + j]
                          : coord((seed ^ (unsigned(j) * 2654435769u)) & 2047) *
                                    0.0009765625f -
                                1.f;
  }
}
void launch_embedding(const void *tk, const void *tv, const void *k, void *y,
                      void *f, void *win, int n, int b, int d, bool filter,
                      L skip, unsigned, bool, void *stream) {
  lookupPort<<<1, nullptr, stream>>>((GM_ADDR)tk, (GM_ADDR)tv, (GM_ADDR)k,
                                     (GM_ADDR)y, (GM_ADDR)f, (GM_ADDR)win, n, b,
                                     d, filter, skip);
}
