/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details.
 * You should not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <stdexcept>
#include <algorithm>
#include <tuple>
#include "kernel_operator.h"
#include "platform/platform_ascendc.h"
#include "tensor_program_vm_launch.h"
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

// Exact conversion for nonnegative dimension indices below 2^23.
DEV float coord(unsigned i){
 union {unsigned u;float f;} a;
 a.u=0x4b000000u+i;
 return a.f-8388608.f;
}

std::tuple<L,L,L,L,L> calc_tensor_program_vm_tiling_params(L P,L R,L W,L elemSize){
 // The plugin reserves 1024 bytes per workspace unit.
 return {(R*W+255)/256,W,W,1,0};
}
template<class T>
__global__ __aicore__ void interpret(GM_ADDR prog,GM_ADDR x,GM_ADDR out,GM_ADDR scratch,L P,L R,L W){
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 auto ins=PTR(int32_t,prog);
 auto r=(__gm__ volatile float*)scratch;
 for(L i=0;i<R*W;i++)r[i]=readf<T>(x,i);
 for(L pc=0;pc<P;pc++){
  L op=ins[pc*4]%8,d=ins[pc*4+1]%R*W,a=ins[pc*4+2]%R*W,b=ins[pc*4+3]%R*W;
  float mean=0,tail=r[a+W-1];
  if(op==3){
   for(L j=0;j<W;j++)mean+=r[a+j];
   mean/=coord(W);
  }
  for(L j=W-1;j>=0;--j){
   float u=r[a+j],v=r[b+j],s=u;
   if(op==0)s=u+v;
   if(op==1)s=u*v;
   if(op==2)s=u>0?u:0;
   if(op==3)s=mean;
   if(op==4)s=u>v?u:v;
   if(op==5)s=j?r[a+j-1]:tail;
   if(op==6)s=r[d+j]+u*v;
   if(op==0||op==1||op==6)s=s>10000.f?10000.f:(s< -10000.f?-10000.f:s);
   r[d+j]=s;
  }
 }
 for(L i=0;i<R*W;i++)writef<T>(out,i,r[i]);
}
extern "C" void launch_tensor_program_vm_float(GM_ADDR program, GM_ADDR initRegs, GM_ADDR finalRegs, GM_ADDR workspace, int64_t P, int64_t R, int64_t W, int64_t C, int64_t S, int64_t rowStride, int64_t K, int64_t lastNonEmptyCore, void *stream){
interpret<float><<<1,nullptr,stream>>>(program,initRegs,finalRegs,workspace,P,R,W);
}
extern "C" void launch_tensor_program_vm_half(GM_ADDR program, GM_ADDR initRegs, GM_ADDR finalRegs, GM_ADDR workspace, int64_t P, int64_t R, int64_t W, int64_t C, int64_t S, int64_t rowStride, int64_t K, int64_t lastNonEmptyCore, void *stream){
interpret<half><<<1,nullptr,stream>>>(program,initRegs,finalRegs,workspace,P,R,W);
}
extern "C" void launch_tensor_program_vm_bf16(GM_ADDR program, GM_ADDR initRegs, GM_ADDR finalRegs, GM_ADDR workspace, int64_t P, int64_t R, int64_t W, int64_t C, int64_t S, int64_t rowStride, int64_t K, int64_t lastNonEmptyCore, void *stream){
interpret<uint16_t><<<1,nullptr,stream>>>(program,initRegs,finalRegs,workspace,P,R,W);
}
