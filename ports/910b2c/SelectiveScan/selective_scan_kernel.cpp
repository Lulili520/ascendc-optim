/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <stdexcept>
#include <algorithm>
#include <tuple>
#include "kernel_operator.h"
#include "platform/platform_ascendc.h"
#include "selective_scan_launch.h"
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

// Range reduction by log(2), FP32 exp polynomial on [-log(2)/2,log(2)/2].
DEV float ex(float x){
 if(x < -87.f)return 0;
 if(x>88.f)x=88.f;
 union {float f;unsigned u;} a,b;
 a.f=12582912.f+x*1.44269504089f;
 float n=a.f-12582912.f;
 float r=(x-n*0.693145751953125f)-n*1.42860677e-6f;
 b.u=(a.u-0x4b400000u+127u)<<23;
 return b.f*(1.f+r*(1.f+r*(0.5f+r*(0.16666667f+r*(0.041666667f+r*(0.008333333f+r*(0.001388889f+r*0.000198413f)))))));
}
DEV float invRoot(float x){
 union {unsigned u;float f;} a;
 a.f=x; a.u=0x5f3759df-(a.u>>1);
 float y=a.f;
 for(int i=0;i<4;i++)y=y*(1.5f-0.5f*x*y*y);
 return y;
}

SelectiveScanTiling calc_selective_scan_tiling(L B,L len,L D,L N,L dtypeSize){
 SelectiveScanTiling t={};t.mode=1;t.wsFloats=B*D*N;t.numBlocks=D%32?1:blocks(B*D/32);return t;
}
template<class T>
__global__ __aicore__ void recur(GM_ADDR u,GM_ADDR delta,GM_ADDR a,GM_ADDR bb,GM_ADDR cc,GM_ADDR skip,GM_ADDR z,GM_ADDR out,GM_ADDR temp,L B,L len,L D,L N){
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 auto state=(__gm__ volatile float*)temp;
 for(L pos=AscendC::GetBlockIdx()*32;pos<B*D;pos+=AscendC::GetBlockNum()*32)
 for(L p=pos;p<pos+32 && p<B*D;p++){
  L d=p%D;
  for(L s=0;s<len;s++){
   L t=(p/D)*len+s,i=t*D+d;
   float step=readf<T>(delta,i),v=readf<T>(u,i),gate=readf<T>(z,i),sum=0;
   for(L j=0;j<N;j++){
    L r=p*N+j;
    float old=s?state[r]:0.f;
    float val=old*ex(step*readf<T>(a,d*N+j))+step*readf<T>(bb,t*N+j)*v;
    state[r]=val;
    sum+=val*readf<T>(cc,t*N+j);
   }
   writef<T>(out,i,(sum+readf<T>(skip,d)*v)*gate/(1.f+ex(-gate)));
  }
 }
}
extern "C" void launch_selective_scan_kernel_float(GM_ADDR u, GM_ADDR delta, GM_ADDR A, GM_ADDR B_mat, GM_ADDR C_mat, GM_ADDR D_skip, GM_ADDR z, GM_ADDR y, GM_ADDR ws, int64_t B, int64_t L, int64_t D, int64_t N, const SelectiveScanTiling *tp, void *stream){
recur<float><<<tp->numBlocks,nullptr,stream>>>(u,delta,A,B_mat,C_mat,D_skip,z,y,ws,B,L,D,N);
}
extern "C" void launch_selective_scan_kernel_half(GM_ADDR u, GM_ADDR delta, GM_ADDR A, GM_ADDR B_mat, GM_ADDR C_mat, GM_ADDR D_skip, GM_ADDR z, GM_ADDR y, GM_ADDR ws, int64_t B, int64_t L, int64_t D, int64_t N, const SelectiveScanTiling *tp, void *stream){
recur<half><<<tp->numBlocks,nullptr,stream>>>(u,delta,A,B_mat,C_mat,D_skip,z,y,ws,B,L,D,N);
}
extern "C" void launch_selective_scan_kernel_bfloat16(GM_ADDR u, GM_ADDR delta, GM_ADDR A, GM_ADDR B_mat, GM_ADDR C_mat, GM_ADDR D_skip, GM_ADDR z, GM_ADDR y, GM_ADDR ws, int64_t B, int64_t L, int64_t D, int64_t N, const SelectiveScanTiling *tp, void *stream){
recur<uint16_t><<<tp->numBlocks,nullptr,stream>>>(u,delta,A,B_mat,C_mat,D_skip,z,y,ws,B,L,D,N);
}
