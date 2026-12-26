/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and CANN Open Software License Agreement Version 2.0 (the
 * "License"). You may not use this file except in compliance with the License.
 * WITHOUT ANY WARRANTY of any kind, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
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

std::tuple<L, L, L> calc_image_resize_normalize_tiling_params(L b, L c, L, L,
                                                              L h, L) {
  return {1, b * c * h, 0};
}
L irn_required_ub_bytes(bool) { return 0; }
L irn_batched_w_max(bool) { return 0; }
L irn_batched_required_ub_bytes(bool) { return 0; }
DEV bool invalid(float x) {
  union {
    float f;
    unsigned u;
  } a;
  a.f = x;
  return (a.u & 0x7f800000u) == 0x7f800000u;
}
DEV L edge(L i, L in, L out, bool ac, float scale, float &frac) {
  L base = ac ? (out == 1 ? 0 : i * (in - 1) / (out - 1))
              : ((2 * i + 1) * in - out) / (2 * out);
  float f = ac ? coord(i) * scale : (coord(i) + 0.5f) * scale - 0.5f;
  frac = f < 0 ? 0 : f - coord(base);
  return base;
}
template <class T>
__global__ __aicore__ void
resizePort(GM_ADDR x, GM_ADDR m, GM_ADDR s, GM_ADDR y, GM_ADDR flag, L h, L w,
           L oh, L ow, L c, float sh, float sw, L ac, L rows) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  int err = 0;
  for (L j = 0; j < c; j++) {
    float mu = readf<T>(m, j), sd = readf<T>(s, j);
    if (invalid(mu) || invalid(sd)) {
      err = 1;
      break;
    }
    if (sd <= 0)
      err = 2;
  }
  for (L j = 0; j < rows / oh * h * w; j++)
    if (invalid(readf<T>(x, j))) {
      err = 1;
      break;
    }
  PTR(int, flag)[0] = err;
  if (err)
    return;
  for (L r = 0; r < rows; r++) {
    L ch = r / oh % c;
    float fy;
    L a = edge(r % oh, h, oh, ac, sh, fy), b = a + 1 < h ? a + 1 : a;
    L u = (r / oh * h + a) * w, v = (r / oh * h + b) * w;
    for (L j = 0; j < ow; j++) {
      float fx;
      L l = edge(j, w, ow, ac, sw, fx), k = l + 1 < w ? l + 1 : l;
      float z =
          (1 - fy) * ((1 - fx) * readf<T>(x, u + l) + fx * readf<T>(x, u + k)) +
          fy * ((1 - fx) * readf<T>(x, v + l) + fx * readf<T>(x, v + k));
      writef<T>(y, r * ow + j, (z - readf<T>(m, ch)) / readf<T>(s, ch));
    }
  }
}
extern "C" void launch_image_resize_normalize_float(
    GM_ADDR x, GM_ADDR mean, GM_ADDR std, GM_ADDR y, GM_ADDR errFlag,
    int64_t imgH, int64_t imgW, int64_t outH, int64_t outW, int64_t channels,
    double scaleH, double scaleW, int64_t alignCorners, int64_t numBlocks,
    int64_t rowsPerCore, int64_t totalRows, int64_t useSingleBuffer,
    int64_t useBatched, int64_t useSpan, void *stream) {
  resizePort<float><<<1, nullptr, stream>>>(x, mean, std, y, errFlag, imgH,
                                            imgW, outH, outW, channels, scaleH,
                                            scaleW, alignCorners, totalRows);
}
extern "C" void launch_image_resize_normalize_half(
    GM_ADDR x, GM_ADDR mean, GM_ADDR std, GM_ADDR y, GM_ADDR errFlag,
    int64_t imgH, int64_t imgW, int64_t outH, int64_t outW, int64_t channels,
    double scaleH, double scaleW, int64_t alignCorners, int64_t numBlocks,
    int64_t rowsPerCore, int64_t totalRows, int64_t useSingleBuffer,
    int64_t useBatched, int64_t useSpan, void *stream) {
  resizePort<half><<<1, nullptr, stream>>>(x, mean, std, y, errFlag, imgH, imgW,
                                           outH, outW, channels, scaleH, scaleW,
                                           alignCorners, totalRows);
}
extern "C" void launch_image_resize_normalize_bfloat16(
    GM_ADDR x, GM_ADDR mean, GM_ADDR std, GM_ADDR y, GM_ADDR errFlag,
    int64_t imgH, int64_t imgW, int64_t outH, int64_t outW, int64_t channels,
    double scaleH, double scaleW, int64_t alignCorners, int64_t numBlocks,
    int64_t rowsPerCore, int64_t totalRows, int64_t useSingleBuffer,
    int64_t useBatched, int64_t useSpan, void *stream) {
  resizePort<uint16_t><<<1, nullptr, stream>>>(
      x, mean, std, y, errFlag, imgH, imgW, outH, outW, channels, scaleH,
      scaleW, alignCorners, totalRows);
}
