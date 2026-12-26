/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <stdexcept>
#include <algorithm>
#include <tuple>
#include "kernel_operator.h"
#include "platform/platform_ascendc.h"
#include "fft_conv_launch.h"
static int64_t blocks(int64_t n){
 int64_t aiv=platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAiv();
 return std::max<int64_t>(1,std::min(aiv,n));
}

using L=int64_t;
#define DEV __aicore__ inline
#define PTR(T,p) ((__gm__ T*)(p))
template<class T> DEV float readf(GM_ADDR p,L i) {
 if constexpr(std::is_same<T,uint16_t>::value) {
  union {uint32_t u;float f;} bits;
  bits.u=uint32_t(PTR(uint16_t,p)[i])<<16;
  return bits.f;
 }else return float(PTR(T,p)[i]);
}
template<class T> DEV void writef(GM_ADDR p,L i,float x) {
 if constexpr(std::is_same<T,uint16_t>::value) {
  union {uint32_t u;float f;} bits;
  bits.f=x;
  PTR(uint16_t,p)[i]=uint16_t((bits.u+32767+((bits.u>>16)&1))>>16);
 }else PTR(T,p)[i]=T(x);
}

FftConvTiling calc_fft_conv_tiling(L B,L D,L length){
 FftConvTiling t;t.numBlocks=blocks(B*D);return t;
}
// Compute the equivalent causal convolution, with compensated summation.
__global__ __aicore__ void causal(GM_ADDR u,GM_ADDR w,GM_ADDR bias,GM_ADDR out,L B,L D,L len){
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 for(L tile=16*AscendC::GetBlockIdx();tile<B*D*len;tile+=16*AscendC::GetBlockNum())
 for(L i=tile;i<tile+16 && i<B*D*len;i++){
  L d=(i/len)%D;
  float s=readf<float>(bias,d)*readf<float>(u,i),c=0;
  for(L k=0;k<=i%len;++k){
   float v=readf<float>(u,i-k)*readf<float>(w,d*len+k)-c;
   float t=s+v;c=(t-s)-v;s=t;
  }
  writef<float>(out,i,s);
 }
}
extern "C" void launch_fft_conv_kernel(GM_ADDR u, GM_ADDR k, GM_ADDR bias, GM_ADDR y, GM_ADDR ws, int64_t B, int64_t D, int64_t L, int64_t mfft, int64_t path, int64_t wsPerCore, int64_t numBlocks, void *stream){
causal<<<numBlocks,nullptr,stream>>>(u,k,bias,y,B,D,L);
}
