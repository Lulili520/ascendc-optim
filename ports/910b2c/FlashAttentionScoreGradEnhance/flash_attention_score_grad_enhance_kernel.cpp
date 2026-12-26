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
#include "flash_attention_score_grad_enhance_launch.h"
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

namespace fagrad {
int64_t calc_fa_grad_tiling_params(
    FaGradTiling *t, int32_t batch, int32_t nHead, int32_t Wq, int32_t Wk,
    int32_t Wv, int32_t Wr, int32_t lsSink, int32_t maskKind, int32_t preEff,
    int32_t nextEff, float scale, int32_t tinBytes, int32_t numCores,
    const int32_t *qLen, const int32_t *kvLen, const int32_t *kvRowStart,
    const int32_t *qRowStart, int32_t offAZero, int32_t nKvHead, int32_t pseDt,
    int32_t pseN, int32_t pseSq, int32_t pseSkv, int32_t pseDim2,
    int32_t pseBatch, int32_t exchangeTerms) {
  *t = FaGradTiling{};
  t->batch = batch;
  t->nHead = nHead;
  t->Wq = Wq;
  t->Wk = Wk;
  t->Wv = Wv;
  t->Wr = Wr;
  t->Dqk = Wq + Wr;
  t->DoutQ = Wq;
  t->DoutK = Wk;
  t->Dv = Wv;
  t->C0E = 32 / tinBytes;
  t->lsSink = lsSink;
  t->hasRope = (Wr > 0) ? 1 : 0;
  t->maskKind = maskKind;
  t->preEff = preEff;
  t->nextEff = nextEff;
  t->scale = scale;
  // GQA/MQA: every q head h reads the K/V head h / kvGroup, and the kv head's
  // gradient is the sum over that group of q heads.
  t->nKvHead = (nKvHead > 0) ? nKvHead : nHead;
  t->kvGroup = nHead / t->nKvHead;
  if (t->kvGroup < 1) {
    t->kvGroup = 1;
  }
  t->hasPse = (pseDt >= 0) ? 1 : 0;
  t->pseDt = (pseDt >= 0) ? pseDt : 0;
  t->pseN = (pseN > 0) ? pseN : 1;
  t->pseDim2 = pseDim2;
  t->pseSq = pseSq;
  t->pseSkv = pseSkv;
  t->psePlane = (pseDim2 != 0) ? 0 : (int64_t)pseSq * (int64_t)pseSkv;
  t->pseBatchCount = pseBatch;
  t->pseBatch = (pseDim2 != 0) ? 0 : (int64_t)pseN * t->psePlane;

  L total = lsSink;
  for (int i = 0; i < batch; i++) {
    t->kvRowStart[i] = kvRowStart[i];
    t->qRowStart[i] = qRowStart[i];
    t->qLenA[i] = qLen[i];
    t->kvLenA[i] = kvLen[i];
    t->offA[i] = offAZero ? 0 : kvLen[i] - qLen[i];
    total = std::max<L>(total, kvRowStart[i] + kvLen[i]);
  }
  t->kvRowsTotal = total;
  t->numCores = (Wq * tinBytes % 64 || Wk * tinBytes % 64 || Wv * tinBytes % 64)
                    ? 1
                    : std::min(numCores, t->nKvHead);
  t->wsOffDkv = ((total * (Wk + Wv + 2) + Wq + 15) / 16) * 16;
  return t->wsBytes = 4 * t->wsOffDkv * t->nKvHead;
}
} // namespace fagrad
using namespace fagrad;
// One owner per KV head accumulates across query groups, including shared
// sinks.
template <class T>
__global__ __aicore__ void gradPort(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR dy,
                                    GM_ADDR pse, GM_ADDR qr, GM_ADDR kr,
                                    GM_ADDR dq, GM_ADDR dk, GM_ADDR dv,
                                    GM_ADDR ws, GM_ADDR meta) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  auto t = PTR(FaGradTiling, meta);
  L N = t->nHead, M = t->nKvHead, U = t->Wq, V = t->Wv, R = t->Wr,
    S = t->lsSink, total = t->kvRowsTotal;
  for (L m = AscendC::GetBlockIdx(); m < M; m += AscendC::GetBlockNum()) {
    auto gk = PTR(float, ws) + m * t->wsOffDkv;
    auto gv = gk + total * U;
    auto p = gv + total * V;
    auto dp = p + total;
    auto gq = dp + total;
    for (L j = 0; j < total * (U + V); j++)
      gk[j] = 0;
    for (L b = 0; b < t->batch; b++) {
      L Q = t->qLenA[b], K = t->kvLenA[b];
      for (L h = m * t->kvGroup; h < (m + 1) * t->kvGroup; h++)
        for (L i = 0; i < Q; i++) {
          L a = (t->qRowStart[b] + i) * N + h;
          float peak = -3.4e38f;
          for (L j = 0; j < K + S; j++) {
            L z = j - S, r = (z < 0 ? j : t->kvRowStart[b] + z) * M + m;
            float score = 0, grad = 0;
            for (L d = 0; d < U; d++)
              score += readf<T>(q, a * U + d) * readf<T>(k, r * U + d);
            for (L d = 0; d < R; d++)
              score += readf<T>(qr, a * R + d) * readf<T>(kr, r * R + d);
            score *= t->scale;
            if (t->hasPse && z >= 0) {
              L pos = (t->pseBatchCount == 1 ? 0 : b) * t->pseBatch +
                      (t->pseN == 1 ? 0 : h) * t->psePlane +
                      (t->pseSq - Q + i) * t->pseSkv + t->pseSkv - K + z;
              score += t->pseDt == PSE_F32    ? readf<float>(pse, pos)
                       : t->pseDt == PSE_BF16 ? readf<uint16_t>(pse, pos)
                                              : readf<half>(pse, pos);
            }
            bool blocked = false;
            if (z >= 0 && t->hasAttMask) {
              L plane = (b % t->maskBatches) * t->maskHeads + h % t->maskHeads;
              blocked =
                  PTR(uint8_t,
                      t->maskAddress)[(plane * t->maskSq + t->maskSq - Q + i) *
                                          t->maskSkv +
                                      t->maskSkv - K + z] != 0;
            } else if (z >= 0 && t->maskKind == MASK_BAND) {
              L center = i + t->offA[b];
              blocked = z < center - t->preEff || z > center + t->nextEff;
            }
            for (L d = 0; d < V; d++)
              grad += readf<T>(dy, a * V + d) * readf<T>(v, r * V + d);
            dp[j] = grad;
            p[j] = blocked ? -40000.f : score;
            if (p[j] > peak)
              peak = p[j];
          }
          float sum = 0, avg = 0;
          for (L j = 0; j < K + S; j++) {
            float wt = ex(p[j] - peak);
            sum += wt;
            avg += wt * dp[j];
          }
          avg /= sum;
          for (L d = 0; d < U; d++)
            gq[d] = 0;
          for (L j = 0; j < K + S; j++) {
            L row = j < S ? j : t->kvRowStart[b] + j - S, r = row * M + m;
            float prob = ex(p[j] - peak) / sum,
                  ds = p[j] == -40000.f ? 0 : prob * (dp[j] - avg) * t->scale;
            for (L d = 0; d < U; d++) {
              gq[d] += ds * readf<T>(k, r * U + d);
              gk[row * U + d] += ds * readf<T>(q, a * U + d);
            }
            for (L d = 0; d < V; d++)
              gv[row * V + d] += prob * readf<T>(dy, a * V + d);
          }
          for (L d = 0; d < U; d++)
            writef<T>(dq, a * U + d, gq[d]);
        }
    }
    for (L j = 0; j < total; j++) {
      for (L d = 0; d < U; d++)
        writef<T>(dk, (j * M + m) * U + d, gk[j * U + d]);
      for (L d = 0; d < V; d++)
        writef<T>(dv, (j * M + m) * V + d, gv[j * V + d]);
    }
  }
}
extern "C" void launch_fa_grad_enhance_fp16(GM_ADDR q, GM_ADDR k, GM_ADDR v,
                                            GM_ADDR dy, GM_ADDR pse, GM_ADDR qr,
                                            GM_ADDR kr, GM_ADDR dq, GM_ADDR dk,
                                            GM_ADDR dv, GM_ADDR ws,
                                            GM_ADDR tilingGm, int64_t numBlocks,
                                            void *stream) {
  gradPort<half><<<numBlocks, nullptr, stream>>>(q, k, v, dy, pse, qr, kr, dq,
                                                 dk, dv, ws, tilingGm);
}
extern "C" void launch_fa_grad_enhance_bf16(GM_ADDR q, GM_ADDR k, GM_ADDR v,
                                            GM_ADDR dy, GM_ADDR pse, GM_ADDR qr,
                                            GM_ADDR kr, GM_ADDR dq, GM_ADDR dk,
                                            GM_ADDR dv, GM_ADDR ws,
                                            GM_ADDR tilingGm, int64_t numBlocks,
                                            void *stream) {
  gradPort<uint16_t><<<numBlocks, nullptr, stream>>>(q, k, v, dy, pse, qr, kr,
                                                     dq, dk, dv, ws, tilingGm);
}
extern "C" void launch_fa_grad_enhance_fp32(GM_ADDR q, GM_ADDR k, GM_ADDR v,
                                            GM_ADDR dy, GM_ADDR pse, GM_ADDR qr,
                                            GM_ADDR kr, GM_ADDR dq, GM_ADDR dk,
                                            GM_ADDR dv, GM_ADDR ws,
                                            GM_ADDR tilingGm, int64_t numBlocks,
                                            void *stream) {
  gradPort<float><<<numBlocks, nullptr, stream>>>(q, k, v, dy, pse, qr, kr, dq,
                                                  dk, dv, ws, tilingGm);
}
