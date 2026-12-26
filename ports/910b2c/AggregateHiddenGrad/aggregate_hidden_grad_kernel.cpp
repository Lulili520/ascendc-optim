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
#include "aggregate_hidden_grad_launch.h"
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

AggregateHiddenGradTiling
calc_aggregate_hidden_grad_tiling(L S, L B, L H, L dtypeCode, L hasMask) {
  AggregateHiddenGradTiling t = {};
  t.S = S;
  t.B = B;
  t.H = H;
  t.hasMask = hasMask;
  t.supported = 1;
  t.completeRoute = 1;
  t.completeOwners = blocks((H + 63) / 64);
  return t;
}
template <class T>
__global__ __aicore__ void backward(GM_ADDR dy, GM_ADDR x, GM_ADDR w,
                                    GM_ADDR mask, GM_ADDR dx, GM_ADDR dw,
                                    AggregateHiddenGradTiling t) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  L B = t.B, H = t.H, S = t.S;
  // For a non-aligned H, column stripes from adjacent cores can share
  // a cache line. Give each full 64-byte output segment a single owner.
  if (H % 32) {
    const L rows = S * B, core = AscendC::GetBlockIdx(),
            cores = AscendC::GetBlockNum();
    for (L start = 32 * core; start < rows * H; start += 32 * cores) {
      for (L pos = start; pos < start + 32 && pos < rows * H; pos++) {
        L i = pos / H, h = pos % H;
        float sum = 0;
        for (L j = 0; j < 3 && i + j * B < rows; j++) {
          if (t.hasMask && !PTR(uint8_t, mask)[(i % B) * S + i / B + j])
            continue;
          sum += readf<T>(dy, pos + j * B * H) * readf<T>(w, (2 - j) * H + h);
        }
        writef<T>(dx, pos, sum);
      }
    }
    for (L start = 32 * core; start < 3 * H; start += 32 * cores) {
      for (L pos = start; pos < start + 32 && pos < 3 * H; pos++) {
        L j = 2 - pos / H, h = pos % H;
        float sum = 0;
        for (L i = 0; i + j * B < rows; i++) {
          if (t.hasMask && !PTR(uint8_t, mask)[(i % B) * S + i / B + j])
            continue;
          sum += readf<T>(x, i * H + h) * readf<T>(dy, (i + j * B) * H + h);
        }
        writef<T>(dw, pos, sum);
      }
    }
    return;
  }
  for (L start = 64 * AscendC::GetBlockIdx(); start < H;
       start += 64 * AscendC::GetBlockNum())
    for (L h = start; h < start + 64 && h < H; ++h) {
      float a = 0, b = 0, c = 0;
      for (L i = 0; i < S * B; ++i) {
        L pos = i * H + h;
        float v = readf<T>(x, pos), out = 0;
        for (L j = 0; j < 3 && i + j * B < S * B; ++j) {
          if (t.hasMask && !PTR(uint8_t, mask)[(i % B) * S + i / B + j])
            continue;
          float g = readf<T>(dy, pos + j * B * H);
          out += g * readf<T>(w, (2 - j) * H + h);
          if (j == 0)
            c += v * g;
          else if (j == 1)
            b += v * g;
          else
            a += v * g;
        }
        writef<T>(dx, pos, out);
      }
      writef<T>(dw, h, a);
      writef<T>(dw, H + h, b);
      writef<T>(dw, 2 * H + h, c);
    }
}
extern "C" void launch_aggregate_hidden_grad_kernel_half(
    GM_ADDR gradOutput, GM_ADDR input, GM_ADDR weight, GM_ADDR mask,
    GM_ADDR gradInput, GM_ADDR gradWeight, GM_ADDR workspace,
    AggregateHiddenGradTiling tiling, void *stream) {
  backward<half><<<tiling.completeOwners, nullptr, stream>>>(
      gradOutput, input, weight, mask, gradInput, gradWeight, tiling);
}
extern "C" void launch_aggregate_hidden_grad_kernel_bfloat16(
    GM_ADDR gradOutput, GM_ADDR input, GM_ADDR weight, GM_ADDR mask,
    GM_ADDR gradInput, GM_ADDR gradWeight, GM_ADDR workspace,
    AggregateHiddenGradTiling tiling, void *stream) {
  backward<uint16_t><<<tiling.completeOwners, nullptr, stream>>>(
      gradOutput, input, weight, mask, gradInput, gradWeight, tiling);
}
extern "C" void launch_aggregate_hidden_grad_reduce_kernel_half(
    GM_ADDR workspace, GM_ADDR gradWeight, AggregateHiddenGradTiling tiling,
    void *stream) {
  throw std::logic_error("split reduction is not used by complete ownership");
}
extern "C" void launch_aggregate_hidden_grad_reduce_kernel_bfloat16(
    GM_ADDR workspace, GM_ADDR gradWeight, AggregateHiddenGradTiling tiling,
    void *stream) {
  throw std::logic_error("split reduction is not used by complete ownership");
}
extern "C" void launch_aggregate_hidden_grad_reduce_kernel_shared_half(
    GM_ADDR workspace, GM_ADDR gradWeight, AggregateHiddenGradTiling tiling,
    void *stream) {
  throw std::logic_error("split reduction is not used by complete ownership");
}
extern "C" void launch_aggregate_hidden_grad_reduce_kernel_shared_bfloat16(
    GM_ADDR workspace, GM_ADDR gradWeight, AggregateHiddenGradTiling tiling,
    void *stream) {
  throw std::logic_error("split reduction is not used by complete ownership");
}
extern "C" void launch_aggregate_hidden_grad_complete_kernel_half(
    GM_ADDR gradOutput, GM_ADDR input, GM_ADDR weight, GM_ADDR mask,
    GM_ADDR gradInput, GM_ADDR gradWeight, AggregateHiddenGradTiling tiling,
    void *stream) {
  backward<half><<<tiling.completeOwners, nullptr, stream>>>(
      gradOutput, input, weight, mask, gradInput, gradWeight, tiling);
}
extern "C" void launch_aggregate_hidden_grad_complete_kernel_bfloat16(
    GM_ADDR gradOutput, GM_ADDR input, GM_ADDR weight, GM_ADDR mask,
    GM_ADDR gradInput, GM_ADDR gradWeight, AggregateHiddenGradTiling tiling,
    void *stream) {
  backward<uint16_t><<<tiling.completeOwners, nullptr, stream>>>(
      gradOutput, input, weight, mask, gradInput, gradWeight, tiling);
}
extern "C" void launch_aggregate_hidden_grad_batch_kernel_half(
    GM_ADDR gradOutput, GM_ADDR input, GM_ADDR weight, GM_ADDR mask,
    GM_ADDR gradInput, GM_ADDR gradWeight, GM_ADDR workspace,
    AggregateHiddenGradTiling tiling, void *stream) {
  backward<half><<<tiling.completeOwners, nullptr, stream>>>(
      gradOutput, input, weight, mask, gradInput, gradWeight, tiling);
}
extern "C" void launch_aggregate_hidden_grad_batch_kernel_bfloat16(
    GM_ADDR gradOutput, GM_ADDR input, GM_ADDR weight, GM_ADDR mask,
    GM_ADDR gradInput, GM_ADDR gradWeight, GM_ADDR workspace,
    AggregateHiddenGradTiling tiling, void *stream) {
  backward<uint16_t><<<tiling.completeOwners, nullptr, stream>>>(
      gradOutput, input, weight, mask, gradInput, gradWeight, tiling);
}
extern "C" void launch_aggregate_hidden_grad_singleton_kernel_half(
    GM_ADDR gradOutput, GM_ADDR input, GM_ADDR weight, GM_ADDR mask,
    GM_ADDR gradInput, GM_ADDR gradWeight, AggregateHiddenGradTiling tiling,
    void *stream) {
  backward<half><<<tiling.completeOwners, nullptr, stream>>>(
      gradOutput, input, weight, mask, gradInput, gradWeight, tiling);
}
extern "C" void launch_aggregate_hidden_grad_singleton_kernel_bfloat16(
    GM_ADDR gradOutput, GM_ADDR input, GM_ADDR weight, GM_ADDR mask,
    GM_ADDR gradInput, GM_ADDR gradWeight, AggregateHiddenGradTiling tiling,
    void *stream) {
  backward<uint16_t><<<tiling.completeOwners, nullptr, stream>>>(
      gradOutput, input, weight, mask, gradInput, gradWeight, tiling);
}
