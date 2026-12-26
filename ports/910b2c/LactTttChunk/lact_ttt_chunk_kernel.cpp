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
#include "lact_ttt_chunk_launch.h"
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

// Store batched matrices in row-major FP32. Each launch ends before a
// dependent stage consumes the result, including the Newton-Schulz steps.
using Address = GM_ADDR;
using Meta = LactTttTiling;
Meta calc_lact_ttt_chunk_tiling_params(L b, L len, L h, L d, L f, L chunk,
                                       uint8_t mu, uint8_t first, L *size) {
  Meta t{};
  t.B = b;
  t.L = len;
  t.H = h;
  t.D = d;
  t.Dh = f;
  t.C = std::min(len, chunk);
  t.BH = b * h;
  t.useMuon = mu;
  t.updateFirst = first;
  *size = 4 * b * h * (10 * d * f + t.C * (3 * d + 4 * f));
  return t;
}
#define AIV KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)
#define ROWS(n)                                                                \
  for (L r = AscendC::GetBlockIdx(); r < (n); r += AscendC::GetBlockNum())
// Compensate reductions before repeated Muon normalization.
DEV void accumulatePort(float &sum, float &err, float term) {
  volatile float y = term - err;
  volatile float z = sum + y;
  volatile float delta = z - sum;
  err = delta - y;
  sum = z;
}
DEV float normFactor(float z, float eps) {
  return 1.f / ((z > 0 ? z * invRoot(z) : 0) + eps);
}
template <class T>
__global__ __aicore__ void weightsPort(GM_ADDR input, GM_ADDR buf, L count,
                                       bool save) {
  AIV;
  ROWS((count + 31) / 32)
  for (L i = 32 * r; i < 32 * r + 32 && i < count; i++) {
    if (save)
      writef<T>(input, i, PTR(float, buf)[i]);
    else
      PTR(float, buf)[i] = readf<T>(input, i);
  }
}
template <class T>
__global__ __aicore__ void chunkPort(GM_ADDR x, GM_ADDR v, GM_ADDR lr,
                                     GM_ADDR nx, GM_ADDR dv, Meta t, L start,
                                     L rows, bool update) {
  AIV;
  ROWS(t.BH * rows) {
    L at = ((r / rows / t.H * t.L + start + r % rows) * t.H + r / rows % t.H);
    float sum = 0, err = 0;
    for (L j = 0; j < t.D; j++) {
      float a = readf<T>(x, at * t.D + j);
      accumulatePort(sum, err, a * a);
    }
    float factor = normFactor(sum, 1e-6f);
    for (L j = 0; j < t.D; j++) {
      PTR(float, nx)[r * t.D + j] = factor * readf<T>(x, at * t.D + j);
      if (update)
        PTR(float, dv)
      [r * t.D + j] = -readf<T>(lr, at) * readf<T>(v, at * t.D + j);
    }
  }
}
template <class T>
__global__ __aicore__ void resultPort(GM_ADDR y, GM_ADDR buf, Meta t, L start,
                                      L rows) {
  AIV;
  ROWS(t.BH * rows) {
    L at = ((r / rows / t.H * t.L + start + r % rows) * t.H + r / rows % t.H);
    for (L j = 0; j < t.D; j++)
      writef<T>(y, at * t.D + j, PTR(float, buf)[r * t.D + j]);
  }
}
__global__ __aicore__ void productPort(GM_ADDR a, GM_ADDR b, GM_ADDR out,
                                       L batch, L m, L k, L n, bool ta, bool tb,
                                       float alpha, float beta, GM_ADDR add) {
  AIV;
  ROWS(batch * m) {
    L i = r % m, head = r / m;
    for (L j = 0; j < n; j++) {
      float acc = 0, err = 0;
      for (L z = 0; z < k; z++) {
        float x = PTR(float, a)[head * m * k + (ta ? z * m + i : i * k + z)];
        float y = PTR(float, b)[head * k * n + (tb ? j * k + z : z * n + j)];
        accumulatePort(acc, err, x * y);
      }
      PTR(float, out)
      [r * n + j] =
          alpha * acc + (beta ? beta * PTR(float, add)[r * n + j] : 0);
    }
  }
}
__global__ __aicore__ void gatePort(GM_ADDR a, GM_ADDR b, GM_ADDR u, GM_ADDR du,
                                    L count, bool update) {
  AIV;
  ROWS((count + 15) / 16)
  for (L i = r * 16; i < r * 16 + 16 && i < count; i++) {
    float x = PTR(float, a)[i], y = PTR(float, b)[i], s = 1.f / (1.f + ex(-x));
    PTR(float, u)[i] = x * s * y;
    if (update) {
      float g = PTR(float, du)[i];
      PTR(float, a)[i] = g * y * s * (1 + x * (1 - s));
      PTR(float, b)[i] = g * x * s;
    }
  }
}
__global__ __aicore__ void normalizePort(GM_ADDR w, GM_ADDR g, L rows, L cols,
                                         bool subtract) {
  AIV;
  ROWS(rows) {
    float sum = 0, err = 0;
    for (L j = 0; j < cols; j++) {
      L i = r * cols + j;
      float x = PTR(float, w)[i] - (subtract ? PTR(float, g)[i] : 0);
      accumulatePort(sum, err, x * x);
      PTR(float, w)[i] = x;
    }
    float factor = normFactor(sum, subtract ? 1e-6f : 1e-7f);
    for (L j = 0; j < cols; j++)
      PTR(float, w)[r * cols + j] *= factor;
  }
}
template <class T>
void processPort(Address q, Address k, Address v, Address w1, Address w2,
                 Address w3, Address lr, Address y, Address o1, Address o2,
                 Address o3, Address ws, Meta t, void *stream) {
  L d = t.D, f = t.Dh, h = t.BH, c = t.C, df = h * d * f;
  L cores = (d % 32 || f % 16) ? 1 : blocks(h * c);
  auto alloc = [&](L size) {
    Address p = ws;
    ws += size * 4;
    return p;
  };
  Address weights[3] = {w1, w2, w3}, outputs[3] = {o1, o2, o3};
  Address w[3], g[3];
  for (int i = 0; i < 3; i++) {
    w[i] = alloc(df);
    g[i] = alloc(df);
    weightsPort<T><<<cores, nullptr, stream>>>(weights[i], w[i], df, false);
  }
  Address aa = alloc(df), bb = alloc(df), temp = alloc(df);
  Address x = alloc(h * c * d), dv = alloc(h * c * d), a = alloc(h * c * f),
          b = alloc(h * c * f), u = alloc(h * c * f), du = alloc(h * c * f);
  auto product = [&](Address left, Address right, Address dest, L m, L z, L n,
                     bool ta, bool tb, float alpha = 1, float beta = 0,
                     Address add = nullptr) {
    productPort<<<cores, nullptr, stream>>>(left, right, dest, h, m, z, n, ta,
                                            tb, alpha, beta, add);
  };
  for (L start = 0; start < t.L; start += c) {
    L rows = std::min(c, t.L - start);
    for (int pass = 0; pass < 2; pass++) {
      bool update = pass != t.updateFirst;
      chunkPort<T><<<cores, nullptr, stream>>>(update ? k : q, v, lr, x, dv, t,
                                               start, rows, update);
      product(x, w[0], a, rows, d, f, false, true);
      product(x, w[2], b, rows, d, f, false, true);
      if (update)
        product(dv, w[1], du, rows, d, f, false, false);
      gatePort<<<cores, nullptr, stream>>>(a, b, u, du, h * rows * f, update);
      if (!update) {
        product(u, w[1], dv, rows, f, d, false, true);
        resultPort<T><<<cores, nullptr, stream>>>(y, dv, t, start, rows);
        continue;
      }
      product(a, x, g[0], f, rows, d, true, false);
      product(dv, u, g[1], d, rows, f, true, false);
      product(b, x, g[2], f, rows, d, true, false);
      for (int i = 0; i < 3; i++) {
        L m = i == 1 ? d : f, n = i == 1 ? f : d;
        if (t.useMuon) {
          normalizePort<<<cores, nullptr, stream>>>(g[i], nullptr, h, m * n,
                                                    false);
          L s = std::min(m, n), l = std::max(m, n);
          for (int step = 0; step < 5; step++) {
            product(g[i], g[i], aa, s, l, s, m > n, m <= n);
            product(aa, aa, bb, s, s, s, false, false, 2.0315f, -4.775f, aa);
            if (m > n)
              product(g[i], bb, temp, m, n, n, false, true, 1, 3.4445f, g[i]);
            else
              product(bb, g[i], temp, m, m, n, false, false, 1, 3.4445f, g[i]);
            std::swap(g[i], temp);
          }
        }
        normalizePort<<<cores, nullptr, stream>>>(w[i], g[i], h * m, n, true);
      }
    }
  }
  for (int i = 0; i < 3; i++)
    weightsPort<T><<<cores, nullptr, stream>>>(outputs[i], w[i], df, true);
}
extern "C" void
launch_lact_ttt_chunk_float(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR w1,
                            GM_ADDR w2, GM_ADDR w3, GM_ADDR lr, GM_ADDR y,
                            GM_ADDR w1Out, GM_ADDR w2Out, GM_ADDR w3Out,
                            GM_ADDR ws, LactTttTiling tiling, void *stream) {
  processPort<float>(q, k, v, w1, w2, w3, lr, y, w1Out, w2Out, w3Out, ws,
                     tiling, stream);
}
extern "C" void launch_lact_ttt_chunk_half(GM_ADDR q, GM_ADDR k, GM_ADDR v,
                                           GM_ADDR w1, GM_ADDR w2, GM_ADDR w3,
                                           GM_ADDR lr, GM_ADDR y, GM_ADDR w1Out,
                                           GM_ADDR w2Out, GM_ADDR w3Out,
                                           GM_ADDR ws, LactTttTiling tiling,
                                           void *stream) {
  processPort<half>(q, k, v, w1, w2, w3, lr, y, w1Out, w2Out, w3Out, ws, tiling,
                    stream);
}
extern "C" void
launch_lact_ttt_chunk_bfloat16(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR w1,
                               GM_ADDR w2, GM_ADDR w3, GM_ADDR lr, GM_ADDR y,
                               GM_ADDR w1Out, GM_ADDR w2Out, GM_ADDR w3Out,
                               GM_ADDR ws, LactTttTiling tiling, void *stream) {
  processPort<uint16_t>(q, k, v, w1, w2, w3, lr, y, w1Out, w2Out, w3Out, ws,
                        tiling, stream);
}
