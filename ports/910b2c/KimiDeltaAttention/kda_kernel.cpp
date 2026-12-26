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
#include "kda_launch.h"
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

#include <cmath>
KdaTiling calc_kda_tiling_params(L B,L len,L H,L Dk,L Dv,float scale,L norm){
 KdaTiling t;t.B=B;t.T=len;t.H=H;t.Dk=Dk;t.Dv=Dv;t.useNorm=norm;
 t.scale=scale>0?scale:1.f/std::sqrt(float(Dk));
 t.gridDim=(Dv%32)?1:blocks(B*H);
 return t;
}
template<class T>
__global__ __aicore__ void deltaKernel(GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR init,GM_ADDR out,GM_ADDR finalState,L B,L len,L H,L D,L V,float scale,bool norm){
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 auto mem=(__gm__ volatile float*)finalState;
 for(L bh=AscendC::GetBlockIdx();bh<B*H;bh+=AscendC::GetBlockNum()){
  L base=bh*D*V;
  for(L i=0;i<D*V;i++)mem[base+i]=readf<float>(init,base+i);
  for(L t=0;t<len;t++){
   L r=(bh/H*len+t)*H+bh%H;
   float kn=1,qn=1;
   if(norm){
    float s=0,z=0;
    for(L j=0;j<D;j++){
     float x=readf<T>(q,r*D+j),y=readf<T>(k,r*D+j);
     s+=x*x;z+=y*y;
    }
    qn=invRoot(s+1.e-6f);kn=invRoot(z+1.e-6f);
   }
   for(L col=0;col<V;col++){
    float dot=0;
    for(L j=0;j<D;j++){
     L at=base+j*V+col;
     float w=mem[at]*ex(readf<float>(g,r*D+j));
     mem[at]=w;dot+=w*(readf<T>(k,r*D+j)*kn);
    }
    float add=(readf<T>(v,r*V+col)-dot)*readf<float>(beta,r),s=0;
    for(L j=0;j<D;j++){
     L at=base+j*V+col;
     float w=mem[at]+add*(readf<T>(k,r*D+j)*kn);
     mem[at]=w;s+=w*(readf<T>(q,r*D+j)*qn*scale);
    }
    writef<T>(out,r*V+col,s);
   }
  }
 }
}
extern "C" void launch_kda_kernel_float_norm(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR initState, GM_ADDR y, GM_ADDR finalState, int64_t B, int64_t T, int64_t H, int64_t Dk, int64_t Dv, int64_t DkPad, int64_t R, int64_t DVc, int64_t nTasksTotal, int64_t numBlocks, float scale, int64_t nbTokens, int64_t useRowMajor, void *stream){
deltaKernel<float><<<numBlocks,nullptr,stream>>>(q,k,v,g,beta,initState,y,finalState,B,T,H,Dk,Dv,scale,true);
}
extern "C" void launch_kda_kernel_float_nonorm(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR initState, GM_ADDR y, GM_ADDR finalState, int64_t B, int64_t T, int64_t H, int64_t Dk, int64_t Dv, int64_t DkPad, int64_t R, int64_t DVc, int64_t nTasksTotal, int64_t numBlocks, float scale, int64_t nbTokens, int64_t useRowMajor, void *stream){
deltaKernel<float><<<numBlocks,nullptr,stream>>>(q,k,v,g,beta,initState,y,finalState,B,T,H,Dk,Dv,scale,false);
}
extern "C" void launch_kda_kernel_half_norm(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR initState, GM_ADDR y, GM_ADDR finalState, int64_t B, int64_t T, int64_t H, int64_t Dk, int64_t Dv, int64_t DkPad, int64_t R, int64_t DVc, int64_t nTasksTotal, int64_t numBlocks, float scale, int64_t nbTokens, int64_t useRowMajor, void *stream){
deltaKernel<half><<<numBlocks,nullptr,stream>>>(q,k,v,g,beta,initState,y,finalState,B,T,H,Dk,Dv,scale,true);
}
extern "C" void launch_kda_kernel_half_nonorm(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR initState, GM_ADDR y, GM_ADDR finalState, int64_t B, int64_t T, int64_t H, int64_t Dk, int64_t Dv, int64_t DkPad, int64_t R, int64_t DVc, int64_t nTasksTotal, int64_t numBlocks, float scale, int64_t nbTokens, int64_t useRowMajor, void *stream){
deltaKernel<half><<<numBlocks,nullptr,stream>>>(q,k,v,g,beta,initState,y,finalState,B,T,H,Dk,Dv,scale,false);
}
extern "C" void launch_kda_kernel_bfloat16_norm(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR initState, GM_ADDR y, GM_ADDR finalState, int64_t B, int64_t T, int64_t H, int64_t Dk, int64_t Dv, int64_t DkPad, int64_t R, int64_t DVc, int64_t nTasksTotal, int64_t numBlocks, float scale, int64_t nbTokens, int64_t useRowMajor, void *stream){
deltaKernel<uint16_t><<<numBlocks,nullptr,stream>>>(q,k,v,g,beta,initState,y,finalState,B,T,H,Dk,Dv,scale,true);
}
extern "C" void launch_kda_kernel_bfloat16_nonorm(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR initState, GM_ADDR y, GM_ADDR finalState, int64_t B, int64_t T, int64_t H, int64_t Dk, int64_t Dv, int64_t DkPad, int64_t R, int64_t DVc, int64_t nTasksTotal, int64_t numBlocks, float scale, int64_t nbTokens, int64_t useRowMajor, void *stream){
deltaKernel<uint16_t><<<numBlocks,nullptr,stream>>>(q,k,v,g,beta,initState,y,finalState,B,T,H,Dk,Dv,scale,false);
}
extern "C" void launch_kda_single_kernel_float_norm(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR initState, GM_ADDR y, GM_ADDR finalState, int64_t B, int64_t T, int64_t H, int64_t Dk, int64_t Dv, int64_t DkPad, int64_t R, int64_t DVc, int64_t nTasksTotal, int64_t numBlocks, float scale, int64_t nbTokens, int64_t useRowMajor, void *stream){
deltaKernel<float><<<numBlocks,nullptr,stream>>>(q,k,v,g,beta,initState,y,finalState,B,T,H,Dk,Dv,scale,true);
}
extern "C" void launch_kda_single_kernel_float_nonorm(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR initState, GM_ADDR y, GM_ADDR finalState, int64_t B, int64_t T, int64_t H, int64_t Dk, int64_t Dv, int64_t DkPad, int64_t R, int64_t DVc, int64_t nTasksTotal, int64_t numBlocks, float scale, int64_t nbTokens, int64_t useRowMajor, void *stream){
deltaKernel<float><<<numBlocks,nullptr,stream>>>(q,k,v,g,beta,initState,y,finalState,B,T,H,Dk,Dv,scale,false);
}
extern "C" void launch_kda_single_kernel_half_norm(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR initState, GM_ADDR y, GM_ADDR finalState, int64_t B, int64_t T, int64_t H, int64_t Dk, int64_t Dv, int64_t DkPad, int64_t R, int64_t DVc, int64_t nTasksTotal, int64_t numBlocks, float scale, int64_t nbTokens, int64_t useRowMajor, void *stream){
deltaKernel<half><<<numBlocks,nullptr,stream>>>(q,k,v,g,beta,initState,y,finalState,B,T,H,Dk,Dv,scale,true);
}
extern "C" void launch_kda_single_kernel_half_nonorm(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR initState, GM_ADDR y, GM_ADDR finalState, int64_t B, int64_t T, int64_t H, int64_t Dk, int64_t Dv, int64_t DkPad, int64_t R, int64_t DVc, int64_t nTasksTotal, int64_t numBlocks, float scale, int64_t nbTokens, int64_t useRowMajor, void *stream){
deltaKernel<half><<<numBlocks,nullptr,stream>>>(q,k,v,g,beta,initState,y,finalState,B,T,H,Dk,Dv,scale,false);
}
extern "C" void launch_kda_single_kernel_bfloat16_norm(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR initState, GM_ADDR y, GM_ADDR finalState, int64_t B, int64_t T, int64_t H, int64_t Dk, int64_t Dv, int64_t DkPad, int64_t R, int64_t DVc, int64_t nTasksTotal, int64_t numBlocks, float scale, int64_t nbTokens, int64_t useRowMajor, void *stream){
deltaKernel<uint16_t><<<numBlocks,nullptr,stream>>>(q,k,v,g,beta,initState,y,finalState,B,T,H,Dk,Dv,scale,true);
}
extern "C" void launch_kda_single_kernel_bfloat16_nonorm(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR initState, GM_ADDR y, GM_ADDR finalState, int64_t B, int64_t T, int64_t H, int64_t Dk, int64_t Dv, int64_t DkPad, int64_t R, int64_t DVc, int64_t nTasksTotal, int64_t numBlocks, float scale, int64_t nbTokens, int64_t useRowMajor, void *stream){
deltaKernel<uint16_t><<<numBlocks,nullptr,stream>>>(q,k,v,g,beta,initState,y,finalState,B,T,H,Dk,Dv,scale,false);
}
extern "C" void launch_kda_subgroup_kernel_float_norm(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR initState, GM_ADDR y, GM_ADDR finalState, int64_t B, int64_t T, int64_t H, int64_t Dk, int64_t Dv, int64_t DkPad, int64_t R, int64_t DVc, int64_t nTasksTotal, int64_t numBlocks, float scale, int64_t nbTokens, int64_t useRowMajor, void *stream){
deltaKernel<float><<<numBlocks,nullptr,stream>>>(q,k,v,g,beta,initState,y,finalState,B,T,H,Dk,Dv,scale,true);
}
extern "C" void launch_kda_subgroup_kernel_float_nonorm(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR initState, GM_ADDR y, GM_ADDR finalState, int64_t B, int64_t T, int64_t H, int64_t Dk, int64_t Dv, int64_t DkPad, int64_t R, int64_t DVc, int64_t nTasksTotal, int64_t numBlocks, float scale, int64_t nbTokens, int64_t useRowMajor, void *stream){
deltaKernel<float><<<numBlocks,nullptr,stream>>>(q,k,v,g,beta,initState,y,finalState,B,T,H,Dk,Dv,scale,false);
}
extern "C" void launch_kda_subgroup_kernel_half_norm(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR initState, GM_ADDR y, GM_ADDR finalState, int64_t B, int64_t T, int64_t H, int64_t Dk, int64_t Dv, int64_t DkPad, int64_t R, int64_t DVc, int64_t nTasksTotal, int64_t numBlocks, float scale, int64_t nbTokens, int64_t useRowMajor, void *stream){
deltaKernel<half><<<numBlocks,nullptr,stream>>>(q,k,v,g,beta,initState,y,finalState,B,T,H,Dk,Dv,scale,true);
}
extern "C" void launch_kda_subgroup_kernel_half_nonorm(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR initState, GM_ADDR y, GM_ADDR finalState, int64_t B, int64_t T, int64_t H, int64_t Dk, int64_t Dv, int64_t DkPad, int64_t R, int64_t DVc, int64_t nTasksTotal, int64_t numBlocks, float scale, int64_t nbTokens, int64_t useRowMajor, void *stream){
deltaKernel<half><<<numBlocks,nullptr,stream>>>(q,k,v,g,beta,initState,y,finalState,B,T,H,Dk,Dv,scale,false);
}
extern "C" void launch_kda_subgroup_kernel_bfloat16_norm(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR initState, GM_ADDR y, GM_ADDR finalState, int64_t B, int64_t T, int64_t H, int64_t Dk, int64_t Dv, int64_t DkPad, int64_t R, int64_t DVc, int64_t nTasksTotal, int64_t numBlocks, float scale, int64_t nbTokens, int64_t useRowMajor, void *stream){
deltaKernel<uint16_t><<<numBlocks,nullptr,stream>>>(q,k,v,g,beta,initState,y,finalState,B,T,H,Dk,Dv,scale,true);
}
extern "C" void launch_kda_subgroup_kernel_bfloat16_nonorm(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR initState, GM_ADDR y, GM_ADDR finalState, int64_t B, int64_t T, int64_t H, int64_t Dk, int64_t Dv, int64_t DkPad, int64_t R, int64_t DVc, int64_t nTasksTotal, int64_t numBlocks, float scale, int64_t nbTokens, int64_t useRowMajor, void *stream){
deltaKernel<uint16_t><<<numBlocks,nullptr,stream>>>(q,k,v,g,beta,initState,y,finalState,B,T,H,Dk,Dv,scale,false);
}
