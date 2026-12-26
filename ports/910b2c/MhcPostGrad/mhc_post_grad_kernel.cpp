/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under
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
#include "mhc_post_grad_launch.h"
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

MhcPostGradTiling calc_mhc_post_grad_tiling_params(L bs, L n, L d) {
  L a = blocks(bs);
  return {a, (bs + a - 1) / a, bs, n, d, d, 1};
}
template <class T>
__global__ __aicore__ void mhc(GM_ADDR dy, GM_ADDR x, GM_ADDR res, GM_ADDR o,
                               GM_ADDR post, GM_ADDR dx, GM_ADDR dr,
                               GM_ADDR dout, GM_ADDR dp, L bs, L n, L d) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  for (L off = AscendC::GetBlockIdx() * 32; off < bs * n * d;
       off += AscendC::GetBlockNum() * 32)
    for (L i = off; i < off + 32 && i < bs * n * d; ++i) {
      L b = i / (n * d), k = (i / d) % n, j = i % d;
      float s = 0;
      for (L l = 0; l < n; ++l) {
        float g = readf<T>(dy, (b * n + l) * d + j);
        s += g * readf<float>(res, (b * n + k) * n + l);
      }
      writef<T>(dx, i, s);
    }
  // Partition the compact [bs,d] output independently of [bs,n,d].
  for (L off = AscendC::GetBlockIdx() * 32; off < bs * d;
       off += AscendC::GetBlockNum() * 32)
    for (L i = off; i < off + 32 && i < bs * d; ++i) {
      L b = i / d, j = i % d;
      float p = 0;
      for (L l = 0; l < n; ++l)
        p += readf<T>(dy, (b * n + l) * d + j) * readf<float>(post, b * n + l);
      writef<T>(dout, i, p);
    }
  for (int isPost = 0; isPost < 2; ++isPost) {
    L elements = isPost ? bs * n : bs * n * n;
    for (L off = AscendC::GetBlockIdx() * 16; off < elements;
         off += AscendC::GetBlockNum() * 16)
      for (L at = off; at < off + 16 && at < elements; ++at) {
        L b = isPost ? at / n : at / (n * n), k = (at / n) % n, l = at % n;
        float sum = 0, c = 0;
        for (L j = 0; j < d; ++j) {
          float v = readf<T>(dy, (b * n + l) * d + j) *
                        (isPost ? readf<T>(o, b * d + j)
                                : readf<T>(x, (b * n + k) * d + j)) -
                    c;
          float tmp = sum + v;
          c = (tmp - sum) - v;
          sum = tmp;
        }
        writef<float>(isPost ? dp : dr, at, sum);
      }
  }
}
extern "C" void launch_mhc_post_grad_half(
    GM_ADDR gradOutput, GM_ADDR x, GM_ADDR hRes, GM_ADDR hOut, GM_ADDR hPost,
    GM_ADDR gradX, GM_ADDR gradHRes, GM_ADDR gradHOut, GM_ADDR gradHPost,
    int64_t bs, int64_t n, int64_t d, int64_t dChunk, int64_t numBlocks,
    int64_t slicesPerCore, void *stream) {
  mhc<half><<<numBlocks, nullptr, stream>>>(gradOutput, x, hRes, hOut, hPost,
                                            gradX, gradHRes, gradHOut,
                                            gradHPost, bs, n, d);
}
extern "C" void launch_mhc_post_grad_bfloat16(
    GM_ADDR gradOutput, GM_ADDR x, GM_ADDR hRes, GM_ADDR hOut, GM_ADDR hPost,
    GM_ADDR gradX, GM_ADDR gradHRes, GM_ADDR gradHOut, GM_ADDR gradHPost,
    int64_t bs, int64_t n, int64_t d, int64_t dChunk, int64_t numBlocks,
    int64_t slicesPerCore, void *stream) {
  mhc<uint16_t><<<numBlocks, nullptr, stream>>>(gradOutput, x, hRes, hOut,
                                                hPost, gradX, gradHRes,
                                                gradHOut, gradHPost, bs, n, d);
}
