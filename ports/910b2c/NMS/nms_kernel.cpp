/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software and you can redistribute it and/or modify it
 * under the terms and conditions of CANN Open Software License Agreement
 * Version 2.0 (the "License"). Please refer to the License for details. You may
 * not use this file except in compliance with the License. THIS SOFTWARE IS
 * PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS
 * OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR
 * FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software
 * repository for the full text of the License.
 */
#include <stdexcept>
#include <algorithm>
#include <tuple>
#include "kernel_operator.h"
#include "platform/platform_ascendc.h"
#include "nms_launch.h"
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

// Keep the source plugin's two launches and dynamic output length.
// Workspace holds corners, scores, sorted indices, and a byte per suppression
// flag.
NmsTiling calc_nms_tiling_params(int n) {
  NmsTiling t{};
  t.numBlocks = 1;
  t.rpc = n;
  t.wsOrderOff = 20 * n;
  t.wsFlagsOff = 24 * n;
  t.wsMOff = (25 * n + 63) & ~63;
  t.wsBytes = t.wsMOff + 64;
  return t;
}
__global__ __aicore__ void sortPort(GM_ADDR boxes, GM_ADDR scores, GM_ADDR ws,
                                    L n, float threshold) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  auto order = PTR(int, ws + 20 * n);
  for (L i = 0; i < 4 * n; i++)
    PTR(float, ws)[i] = PTR(float, boxes)[i];
  for (L i = 0; i < n; i++) {
    float score = PTR(float, scores)[i];
    PTR(float, ws)[4 * n + i] = score;
    L j = i;
    while (j > 0 && PTR(float, ws)[4 * n + order[j - 1]] < score) {
      order[j] = order[j - 1];
      --j;
    }
    order[j] = i;
    ws[24 * n + i] = 0;
  }
  PTR(float, ws + ((25 * n + 63) & ~63))[0] = threshold;
}
DEV float overlap(float x, float y, float u, float v) {
  float extent = (y < v ? y : v) - (x > u ? x : u);
  return extent < 0 ? 0 : extent;
}
__global__ __aicore__ void keepPort(GM_ADDR ws, GM_ADDR out, L n, L offset) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  L count = 0;
  auto order = PTR(int, ws + 20 * n);
  auto skip = ws + 24 * n;
  float threshold = PTR(float, ws + offset)[0];
  for (L i = 0; i < n; i++)
    if (!skip[i]) {
      PTR(L, out)[count++] = order[i];
      auto a = PTR(float, ws) + 4 * order[i];
      float area = (a[2] - a[0]) * (a[3] - a[1]);
      for (L j = i + 1; j < n; j++)
        if (!skip[j]) {
          auto b = PTR(float, ws) + 4 * order[j];
          float inter =
              overlap(a[0], a[2], b[0], b[2]) * overlap(a[1], a[3], b[1], b[3]);
          float total = area + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-6f;
          if (inter / total > threshold)
            skip[j] = 1;
        }
    }
  PTR(L, ws + offset)[0] = count;
}
extern "C" void launch_nms_mat_kernel_float(
    GM_ADDR boxes, GM_ADDR scores, GM_ADDR ws, int32_t N, float thr,
    float thrHi, float thrLo, float E, int32_t rpc, int32_t CB,
    int32_t rowStride, int32_t wsDOff, int32_t wsOrderOff, int32_t wsFlagsOff,
    int32_t wsClearOff, void *stream) {
  sortPort<<<1, nullptr, stream>>>(boxes, scores, ws, N, thr);
}
extern "C" void launch_nms_greedy_kernel_float(
    GM_ADDR ws, GM_ADDR out, int32_t N, int32_t rpc, int32_t rowStride,
    int32_t flagsStride, int32_t wsDOff, int32_t wsOrderOff, int32_t wsFlagsOff,
    int32_t wsMOff, int32_t wsClearOff, void *stream) {
  keepPort<<<1, nullptr, stream>>>(ws, out, N, wsMOff);
}
