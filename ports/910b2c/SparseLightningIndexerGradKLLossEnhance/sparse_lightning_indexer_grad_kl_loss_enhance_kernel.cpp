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
#include <stdexcept>
#include <algorithm>
#include <tuple>
#include "kernel_operator.h"
#include "platform/platform_ascendc.h"
#include "sparse_lightning_indexer_grad_kl_loss_enhance_launch.h"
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
DEV float logSum(float x) {
  union {
    float f;
    unsigned u;
  } a;
  a.f = x;
  float e = coord(a.u >> 23) - 127.f;
  a.u = (a.u & 8388607u) | 0x3f800000u;
  float r = (a.f - 1.f) / (a.f + 1.f), z = r * r;
  return e * 0.69314718056f +
         2.f * r *
             (1.f +
              z * (1.f / 3.f +
                   z * (1.f / 5.f +
                        z * (1.f / 7.f +
                             z * (1.f / 9.f + z * (1.f / 11.f + z / 13.f))))));
}
TilingParams calc_sparse_lightning_indexer_grad_kl_loss_enhance_tiling_params(
    int32_t Tq, int32_t Tkv, int32_t Nq, int32_t Nqi, int32_t Nkv, int32_t D,
    int32_t Di, int32_t K, float scale_value, int32_t sparse_mode,
    int32_t batchCount, const int32_t *qLens, const int32_t *kLens) {
  TilingParams tiling;
  tiling.Tq = Tq;
  tiling.Tkv = Tkv;
  tiling.Nq = Nq;
  tiling.Nqi = Nqi;
  tiling.Nkv = Nkv;
  tiling.D = D;
  tiling.Di = Di;
  tiling.K = K;
  tiling.scale_value = scale_value;
  tiling.sparse_mode = sparse_mode;
  tiling.batchCount =
      (batchCount < SLIGKLE_MAX_BATCH) ? batchCount : SLIGKLE_MAX_BATCH;

  int32_t cumSum = 0;
  for (int32_t b = 0; b < tiling.batchCount; ++b) {
    tiling.batchStarts[b] = cumSum;
    tiling.qLens[b] = qLens[b];
    tiling.kLens[b] = kLens[b];
    cumSum += qLens[b];
  }

  // Key batch starts: prefix sum of kLens (separate from query batch starts)
  int32_t kCumSum = 0;
  for (int32_t b = 0; b < tiling.batchCount; ++b) {
    tiling.batchKStart[b] = kCumSum;
    kCumSum += kLens[b];
  }

  int32_t totalTuples = Tq * Nkv;
  tiling.totalTuples = totalTuples;

  // Reserve three vectors of K floats using the plugin's Nqi*K workspace unit.
  tiling.numBlocks = 3;
  tiling.perCoreTuples = totalTuples;
  tiling.lastCoreTuples = 0;
  return tiling;
}
__global__ __aicore__ void clearPort(GM_ADDR p, L count) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  for (L i = 0; i < count; i++)
    PTR(float, p)[i] = 0;
}
template <class T>
__global__ __aicore__ void castPort(GM_ADDR src, GM_ADDR dst, L count) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  for (L i = 0; i < count; i++)
    writef<T>(dst, i, PTR(float, src)[i]);
}
template <class T> DEV float innerProd(GM_ADDR x, GM_ADDR y, L a, L b, L d) {
  float result = 0;
  for (L i = 0; i < d; i++)
    result += readf<T>(x, a * d + i) * readf<T>(y, b * d + i);
  return result;
}
struct Dimensions {
  int Nq, Nqi, Nkv, D, Di, K, sparse_mode, batchCount;
  float scale_value;
};
template <class T>
__global__ __aicore__ void sparsePort(GM_ADDR q, GM_ADDR k, GM_ADDR qi,
                                      GM_ADDR ki, GM_ADDR w, GM_ADDR idx,
                                      GM_ADDR dq, GM_ADDR dk, GM_ADDR dw,
                                      GM_ADDR loss, GM_ADDR tmp, Dimensions t) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  L K = t.K, G = t.Nq / t.Nkv, I = t.Nqi / t.Nkv, D = t.Di;
  auto target = PTR(float, tmp) + 4 * SLIGKLE_MAX_BATCH;
  auto pred = target + K;
  auto score = pred + K;
  float value = 0;
  for (L b = 0; b < t.batchCount; b++)
    for (L row = 0; row < PTR(int, tmp)[1 * SLIGKLE_MAX_BATCH + b]; row++)
      for (L h = 0; h < t.Nkv; h++) {
        L r = (PTR(int, tmp)[0 * SLIGKLE_MAX_BATCH + b] + row) * t.Nkv + h;
        auto ids = PTR(int, idx) + r * K;
        for (L j = 0; j < K; j++)
          target[j] = 0;
        for (L a = 0; a <= G; a++) {
          float peak = -3.4e38f;
          for (L j = 0; j < K; j++) {
            L z = ids[j];
            if (z < 0 || z >= PTR(int, tmp)[2 * SLIGKLE_MAX_BATCH + b])
              continue;
            L v = (PTR(int, tmp)[3 * SLIGKLE_MAX_BATCH + b] + z) * t.Nkv + h;
            float s = 0;
            if (a < G)
              s = t.sparse_mode == 3 &&
                          z > PTR(int, tmp)[2 * SLIGKLE_MAX_BATCH + b] -
                                  PTR(int, tmp)[1 * SLIGKLE_MAX_BATCH + b] + row
                      ? -40000.f
                      : innerProd<T>(q, k, r * G + a, v, t.D) * t.scale_value;
            else
              for (L e = 0; e < I; e++) {
                float dot = innerProd<T>(qi, ki, r * I + e, v, D);
                if (dot > 0)
                  s += readf<T>(w, r * I + e) * dot;
              }
            score[j] = s;
            if (s > peak)
              peak = s;
          }
          float sum = 0;
          for (L j = 0; j < K; j++) {
            score[j] =
                ids[j] >= 0 && ids[j] < PTR(int, tmp)[2 * SLIGKLE_MAX_BATCH + b]
                    ? ex(score[j] - peak)
                    : 0;
            sum += score[j];
          }
          for (L j = 0; j < K; j++) {
            float p = sum > 0 ? score[j] / sum : 0;
            if (a == G)
              pred[j] = p;
            else
              target[j] += p / coord(G);
          }
        }
        float active = 0;
        for (L j = 0; j < K; j++) {
          if (ids[j] < 0 || ids[j] >= PTR(int, tmp)[2 * SLIGKLE_MAX_BATCH + b])
            continue;
          float p = target[j] < 1e-8f ? 1e-8f : target[j],
                s = pred[j] < 1e-8f ? 1e-8f : pred[j];
          value += p * (logSum(p) - logSum(s));
          target[j] = pred[j] >= 1e-8f ? p : 0;
          active += target[j];
        }
        for (L a = r * I; a < (r + 1) * I; a++) {
          float weight = 0;
          for (L j = 0; j < K; j++) {
            score[j] = 0;
            L z = ids[j];
            if (z < 0 || z >= PTR(int, tmp)[2 * SLIGKLE_MAX_BATCH + b])
              continue;
            L v = (PTR(int, tmp)[3 * SLIGKLE_MAX_BATCH + b] + z) * t.Nkv + h;
            float dot = innerProd<T>(qi, ki, a, v, D),
                  ds = pred[j] * active - target[j];
            if (dot > 0) {
              weight += ds * dot;
              score[j] = ds * readf<T>(w, a);
            }
          }
          writef<T>(dw, a, weight);
          for (L d = 0; d < D; d++) {
            float grad = 0;
            for (L j = 0; j < K; j++)
              if (score[j] != 0) {
                L i = ((PTR(int, tmp)[3 * SLIGKLE_MAX_BATCH + b] + ids[j]) *
                           t.Nkv +
                       h) *
                          D +
                      d;
                grad += score[j] * readf<T>(ki, i);
                PTR(float, dk)[i] += score[j] * readf<T>(qi, a * D + d);
              }
            writef<T>(dq, a * D + d, grad);
          }
        }
      }
  PTR(float, loss)[0] = value;
}
extern "C" void launch_sparse_lightning_fp16(
    GM_ADDR query, GM_ADDR key, GM_ADDR query_index, GM_ADDR key_index,
    GM_ADDR weights, GM_ADDR topk_index, GM_ADDR dquery_index,
    GM_ADDR dkey_index, GM_ADDR dweights, GM_ADDR loss, GM_ADDR tuple_ws,
    TilingParams tiling, void *stream) {
  sparsePort<half><<<1, nullptr, stream>>>(
      query, key, query_index, key_index, weights, topk_index, dquery_index,
      dkey_index, dweights, loss, tuple_ws,
      Dimensions{tiling.Nq, tiling.Nqi, tiling.Nkv, tiling.D, tiling.Di,
                 tiling.K, tiling.sparse_mode, tiling.batchCount,
                 tiling.scale_value});
}
extern "C" void launch_sparse_lightning_bf16(
    GM_ADDR query, GM_ADDR key, GM_ADDR query_index, GM_ADDR key_index,
    GM_ADDR weights, GM_ADDR topk_index, GM_ADDR dquery_index,
    GM_ADDR dkey_index, GM_ADDR dweights, GM_ADDR loss, GM_ADDR tuple_ws,
    TilingParams tiling, void *stream) {
  sparsePort<uint16_t><<<1, nullptr, stream>>>(
      query, key, query_index, key_index, weights, topk_index, dquery_index,
      dkey_index, dweights, loss, tuple_ws,
      Dimensions{tiling.Nq, tiling.Nqi, tiling.Nkv, tiling.D, tiling.Di,
                 tiling.K, tiling.sparse_mode, tiling.batchCount,
                 tiling.scale_value});
}
extern "C" void launch_zero_gm(GM_ADDR buf, int64_t totalElements,
                               int32_t numBlocks, void *stream) {
  if (totalElements)
    clearPort<<<1, nullptr, stream>>>(buf, totalElements);
}
extern "C" void launch_cast_fp16(GM_ADDR src, GM_ADDR dst,
                                 int64_t totalElements, int32_t numBlocks,
                                 void *stream) {
  castPort<half><<<1, nullptr, stream>>>(src, dst, totalElements);
}
extern "C" void launch_cast_bf16(GM_ADDR src, GM_ADDR dst,
                                 int64_t totalElements, int32_t numBlocks,
                                 void *stream) {
  castPort<uint16_t><<<1, nullptr, stream>>>(src, dst, totalElements);
}
