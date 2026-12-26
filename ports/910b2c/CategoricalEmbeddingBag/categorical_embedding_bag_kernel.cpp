/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software and you can redistribute it and/or modify it
 * under the terms and conditions of CANN Open Software License Agreement
 * Version 2.0 (the "License"). Please refer to the License for details. You may
 * not use this file except in compliance with the License. THIS SOFTWARE IS
 * PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS
 * OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR
 * FITNESS FOR A PARTICULAR PURPOSE. See the License for the specific language
 * governing permissions and limitations under the License.
 */
#include <algorithm>
#include <tuple>
#include "kernel_operator.h"
#include "platform/platform_ascendc.h"
#include "categorical_embedding_bag_launch.h"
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

std::tuple<L, L, L, L, L> calc_ceb_bag_tiling_params(L B, L F, L K, L D) {
  L n = blocks(B * F), q = B * F / n;
  return {n, q, B * F - (n - 1) * q, 1, 0};
}
template <class T, class I>
__global__ __aicore__ void bags(GM_ADDR ids, GM_ADDR table, GM_ADDR bias,
                                GM_ADDR out, L rows, L F, L K, L D, L pad,
                                L mean, L addBias) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  for (L off = AscendC::GetBlockIdx() * 64; off < rows * D;
       off += AscendC::GetBlockNum() * 64)
    for (L i = off; i < off + 64 && i < rows * D; ++i) {
      L row = i / D, col = i % D;
      float sum = 0, count = 0;
      // Keep the FP32 reduction grouped along K, including masked positions.
      for (L start = 0; start < K; start += 16) {
        float part = 0;
        for (L j = start; j < K && j < start + 16; ++j) {
          L id = PTR(I, ids)[row * K + j];
          if (id == pad)
            continue;
          part += readf<T>(table, id * D + col);
          count += 1.f;
        }
        sum += part;
      }
      if (mean && count > 0)
        sum /= count;
      if (addBias)
        sum += readf<T>(bias, (row % F) * D + col);
      writef<T>(out, i, sum);
    }
}
extern "C" void launch_ceb_bag_float_int64(
    GM_ADDR indices, GM_ADDR table, GM_ADDR bias, GM_ADDR tokens, int64_t F,
    int64_t K, int64_t D, int64_t numBlocks, int64_t rowsPerCore,
    int64_t lastCoreRows, int64_t warpsPerCore, int64_t cmaxKind,
    int64_t padIdx, int64_t meanPool, int64_t hasBias, void *stream) {
  bags<float, int64_t><<<numBlocks, nullptr, stream>>>(
      indices, table, bias, tokens,
      (numBlocks - 1) * rowsPerCore + lastCoreRows, F, K, D, padIdx, meanPool,
      hasBias);
}
extern "C" void launch_ceb_bag_half_int64(
    GM_ADDR indices, GM_ADDR table, GM_ADDR bias, GM_ADDR tokens, int64_t F,
    int64_t K, int64_t D, int64_t numBlocks, int64_t rowsPerCore,
    int64_t lastCoreRows, int64_t warpsPerCore, int64_t cmaxKind,
    int64_t padIdx, int64_t meanPool, int64_t hasBias, void *stream) {
  bags<half, int64_t><<<numBlocks, nullptr, stream>>>(
      indices, table, bias, tokens,
      (numBlocks - 1) * rowsPerCore + lastCoreRows, F, K, D, padIdx, meanPool,
      hasBias);
}
extern "C" void launch_ceb_bag_bfloat16_int64(
    GM_ADDR indices, GM_ADDR table, GM_ADDR bias, GM_ADDR tokens, int64_t F,
    int64_t K, int64_t D, int64_t numBlocks, int64_t rowsPerCore,
    int64_t lastCoreRows, int64_t warpsPerCore, int64_t cmaxKind,
    int64_t padIdx, int64_t meanPool, int64_t hasBias, void *stream) {
  bags<uint16_t, int64_t><<<numBlocks, nullptr, stream>>>(
      indices, table, bias, tokens,
      (numBlocks - 1) * rowsPerCore + lastCoreRows, F, K, D, padIdx, meanPool,
      hasBias);
}
extern "C" void launch_ceb_bag_float_int32(
    GM_ADDR indices, GM_ADDR table, GM_ADDR bias, GM_ADDR tokens, int64_t F,
    int64_t K, int64_t D, int64_t numBlocks, int64_t rowsPerCore,
    int64_t lastCoreRows, int64_t warpsPerCore, int64_t cmaxKind,
    int64_t padIdx, int64_t meanPool, int64_t hasBias, void *stream) {
  bags<float, int32_t><<<numBlocks, nullptr, stream>>>(
      indices, table, bias, tokens,
      (numBlocks - 1) * rowsPerCore + lastCoreRows, F, K, D, padIdx, meanPool,
      hasBias);
}
extern "C" void launch_ceb_bag_half_int32(
    GM_ADDR indices, GM_ADDR table, GM_ADDR bias, GM_ADDR tokens, int64_t F,
    int64_t K, int64_t D, int64_t numBlocks, int64_t rowsPerCore,
    int64_t lastCoreRows, int64_t warpsPerCore, int64_t cmaxKind,
    int64_t padIdx, int64_t meanPool, int64_t hasBias, void *stream) {
  bags<half, int32_t><<<numBlocks, nullptr, stream>>>(
      indices, table, bias, tokens,
      (numBlocks - 1) * rowsPerCore + lastCoreRows, F, K, D, padIdx, meanPool,
      hasBias);
}
extern "C" void launch_ceb_bag_bfloat16_int32(
    GM_ADDR indices, GM_ADDR table, GM_ADDR bias, GM_ADDR tokens, int64_t F,
    int64_t K, int64_t D, int64_t numBlocks, int64_t rowsPerCore,
    int64_t lastCoreRows, int64_t warpsPerCore, int64_t cmaxKind,
    int64_t padIdx, int64_t meanPool, int64_t hasBias, void *stream) {
  bags<uint16_t, int32_t><<<numBlocks, nullptr, stream>>>(
      indices, table, bias, tokens,
      (numBlocks - 1) * rowsPerCore + lastCoreRows, F, K, D, padIdx, meanPool,
      hasBias);
}
