/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software and you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You should not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <algorithm>
#include <tuple>
#include "kernel_operator.h"
#include "platform/platform_ascendc.h"
#include "aggregate_hidden_launch.h"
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

std::tuple<L,L,L,L,L> calc_aggregate_hidden_tiling_params(L S,L B,L H,L hasMask){return {blocks(H),1,1,1,1};}
template<class T>
__global__ __aicore__ void causal3(GM_ADDR x,GM_ADDR w,GM_ADDR m,GM_ADDR out,L S,L B,L H,L ss,L sb,L sh,L w0,L w1,L m0,L m1,L mask){
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 for(L t=AscendC::GetBlockIdx()*64;t<S*B*H;t+=AscendC::GetBlockNum()*64)
 for(L i=t;i<t+64 && i<S*B*H;++i){
  L h=i%H,b=(i/H)%B,s=i/(B*H);
  float y=0;
  if(!mask || PTR(uint8_t,m)[b*m0+s*m1])
   for(L j=0;j<3 && j<=s;j++)
    y+=readf<T>(x,(s-j)*ss+b*sb+h*sh)*readf<T>(w,(2-j)*w0+h*w1);
  writef<T>(out,i,y);
 }
}
extern "C" void launch_aggregate_hidden_kernel_bfloat16(GM_ADDR input, GM_ADDR weight, GM_ADDR mask, GM_ADDR output, int64_t S, int64_t B, int64_t H, int64_t sS, int64_t sB, int64_t sH, int64_t wS0, int64_t wS1, int64_t mS0, int64_t mS1, int64_t hasMask, int64_t bSplit, int64_t sSplit, int64_t Ti, int64_t jPer, int64_t Th, void *stream){
causal3<uint16_t><<<bSplit,nullptr,stream>>>(input,weight,mask,output,S,B,H,sS,sB,sH,wS0,wS1,mS0,mS1,hasMask);
}
extern "C" void launch_aggregate_hidden_kernel_half(GM_ADDR input, GM_ADDR weight, GM_ADDR mask, GM_ADDR output, int64_t S, int64_t B, int64_t H, int64_t sS, int64_t sB, int64_t sH, int64_t wS0, int64_t wS1, int64_t mS0, int64_t mS1, int64_t hasMask, int64_t bSplit, int64_t sSplit, int64_t Ti, int64_t jPer, int64_t Th, void *stream){
causal3<half><<<bSplit,nullptr,stream>>>(input,weight,mask,output,S,B,H,sS,sB,sH,wS0,wS1,mS0,mS1,hasMask);
}
