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
#include "fused_causal_conv1d_tiling.h"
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

using namespace fcc1d;
__global__ __aicore__ void copyPort(GM_ADDR x, GM_ADDR y, L rows, L group,
                                    L stride, L span, L d) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  for (L r = 0; r < rows; r++)
    for (L j = 0; j < d; j++)
      PTR(uint16_t, y)
      [r * d + j] = PTR(uint16_t, x)[r / group * span + r % group * stride + j];
}
template <class T>
__global__ __aicore__ void convPort(GM_ADDR x, GM_ADDR w, GM_ADDR cs, GM_ADDR y,
                                    GM_ADDR qsl, GM_ADDR ci, GM_ADDR nat,
                                    GM_ADDR nct, GM_ADDR bf, GM_ADDR bl,
                                    GM_ADDR isi, TilingData t) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  L d = t.dim, C = t.stateLen, k = t.K - 1;
  bool apc = t.flags & F_HAS_APC;
  for (L b = 0; b < t.batch; b++) {
    L start = qsl ? PTR(int, qsl)[b] : b * t.seqLen3D;
    L len = qsl ? PTR(int, qsl)[b + 1] - start : t.seqLen3D;
    if (len <= 0)
      continue;
    L first = apc ? PTR(int, bf)[b] : 0, last = apc ? PTR(int, bl)[b] : 0;
    L slot = apc  ? PTR(int, ci)[b * t.ciStride0 + PTR(int, isi)[b]]
             : ci ? PTR(int, ci)[b]
                  : b;
    L dest = apc ? PTR(int, ci)[b * t.ciStride0 + last] : slot;
    L done = nct ? PTR(int, nct)[b] : 0;
    bool zero = nct && done == 0;
    L offset = zero ? 0 : nat ? PTR(int, nat)[b] - 1 : C - k;
    L base = (t.flags & F_IS2D) ? start * t.rowStrideX : b * t.batchStrideX;
    for (L j = AscendC::GetBlockIdx(); j < d; j += AscendC::GetBlockNum()) {
      if (slot == t.padSlotId || slot < 0 || slot >= t.numSlots || dest < 0 ||
          dest >= t.numSlots) {
        if (!(t.flags & F_INPLACE))
          for (L r = 0; r < len; r++)
            writef<T>(y, (start + r) * d + j, 0);
        continue;
      }
      float history[6];
      for (L a = 0; a < k; a++)
        history[a] = zero ? 0 : readf<T>(cs, (slot * C + offset + a) * d + j);
      // Save pending state before any in-place output changes the input.
      L total = offset + k + len, lo = total > C ? total - C : 0;
      for (L z = total; z-- > lo;) {
        L r = z - offset - k;
        float val = r >= 0 ? readf<T>(x, base + r * t.rowStrideX + j)
                    : zero ? 0
                           : readf<T>(cs, (slot * C + z) * d + j);
        if (total > C)
          break;
        writef<T>(cs, (dest * C + C - total + z) * d + j, val);
      }
      if (total > C)
        for (L z = lo; z < total; z++) {
          L r = z - offset - k;
          float val = r >= 0 ? readf<T>(x, base + r * t.rowStrideX + j)
                      : zero ? 0
                             : readf<T>(cs, (slot * C + z) * d + j);
          writef<T>(cs, (dest * C + z - lo) * d + j, val);
        }
      if (apc)
        for (L a = first; a < last; a++) {
          L cut = len - 1 - (len - 1 + done) % t.blockSize -
                  (last - 1 - a) * t.blockSize;
          L out = PTR(int, ci)[b * t.ciStride0 + a];
          if (out < 0 || out >= t.numSlots || cut <= 0 || cut > len)
            continue;
          for (L z = 0; z < k; z++)
            writef<T>(
                cs, (out * C + C - k + z) * d + j,
                cut + z < k
                    ? history[cut + z]
                    : readf<T>(x, base + (cut + z - k) * t.rowStrideX + j));
        }
      for (L r = len; r-- > 0;) {
        float sum = 0;
        if (!(t.flags & F_CONV_MODE1) || r + done >= k)
          for (L a = 0; a <= k; a++)
            sum += (r + a < k
                        ? history[r + a]
                        : readf<T>(x, base + (r + a - k) * t.rowStrideX + j)) *
                   readf<T>(w, a * t.rowStrideW + j);
        if (t.flags & F_RESIDUAL)
          sum += readf<T>(x, base + r * t.rowStrideX + j);
        if (t.flags & F_ACT_SILU)
          sum = sum / (1 + ex(-sum));
        writef<T>(y, (start + r) * d + j, sum);
      }
    }
  }
}
extern "C" {
void launch_fcc1d_copy_rows(GM_ADDR x, GM_ADDR y, L rows, L group, L stride,
                            L span, uint32_t d, uint32_t, void *stream) {
  if (rows)
    copyPort<<<1, nullptr, stream>>>(x, y, rows, group, stride, span, d);
}
void launch_fcc1d_bf16(GM_ADDR x, GM_ADDR w, GM_ADDR cs, GM_ADDR y, GM_ADDR qsl,
                       GM_ADDR ci, GM_ADDR nat, GM_ADDR nct, GM_ADDR bf,
                       GM_ADDR bl, GM_ADDR isi, TilingData t, void *stream) {
  convPort<uint16_t>
      <<<1, nullptr, stream>>>(x, w, cs, y, qsl, ci, nat, nct, bf, bl, isi, t);
}
void launch_fcc1d_half(GM_ADDR x, GM_ADDR w, GM_ADDR cs, GM_ADDR y, GM_ADDR qsl,
                       GM_ADDR ci, GM_ADDR nat, GM_ADDR nct, GM_ADDR bf,
                       GM_ADDR bl, GM_ADDR isi, TilingData t, void *stream) {
  convPort<half>
      <<<1, nullptr, stream>>>(x, w, cs, y, qsl, ci, nat, nct, bf, bl, isi, t);
}
// host side tiling (kept here so that kernel and plugin share one
// implementation)
bool fcc1d_calc_tiling(const fcc1d::TilingReq *req, fcc1d::TilingData *out) {
  uint32_t coreNum = fcc1d::NUM_CORES;
  uint32_t ubSize = 253952u;
  auto plat = platform_ascendc::PlatformAscendCManager::GetInstance();
  if (plat != nullptr) {
    int64_t cores = plat->GetCoreNumAiv();
    if (cores > 0) {
      coreNum = static_cast<uint32_t>(cores);
    }
    uint64_t ub = 0;
    plat->GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    if (ub > 0) {
      ubSize = static_cast<uint32_t>(ub);
    }
  }
  return fcc1d::CalcTiling(*req, coreNum, ubSize, *out);
}

} // extern "C"
