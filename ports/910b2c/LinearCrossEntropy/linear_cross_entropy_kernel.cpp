/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). You may not use this file except in compliance with the
 * License. This program is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
 * ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include <stdexcept>
#include <algorithm>
#include <tuple>
#include "kernel_operator.h"
#include "platform/platform_ascendc.h"
#include "linear_cross_entropy_launch.h"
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

extern "C" void calc_linear_cross_entropy_tiling_params(L rows,L hidden,L vocab,L bytes,LceTiling *tiling,L *ws){
 *tiling={};tiling->usedCoreNum=blocks(rows); *ws=rows*64;
}
DEV float logSum(float x){
 union{float f;unsigned u;}a;a.f=x;
 float e=coord(a.u>>23)-127.f;
 a.u=(a.u&8388607u)|0x3f800000u;
 float r=(a.f-1.f)/(a.f+1.f),z=r*r;
 return e*0.69314718056f+2.f*r*(1.f+z*(1.f/3.f+z*(1.f/5.f+z*(1.f/7.f+z*(1.f/9.f+z*(1.f/11.f+z/13.f))))));
}
template<class T>
__global__ __aicore__ void losses(GM_ADDR x,GM_ADDR w,GM_ADDR labels,GM_ADDR ws,L rows,L H,L V,L ignore){
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 for(L i=AscendC::GetBlockIdx();i<rows;i+=AscendC::GetBlockNum()){
  L target=PTR(int32_t,labels)[i];
  if(target==ignore){writef<float>(ws,i*16,0);continue;}
  float mx=-3.e38f,sum=0,label=0;
  for(L j=0;j<V;j++){
   float dot=0;
   for(L k=0;k<H;k++)dot+=readf<T>(x,i*H+k)*readf<T>(w,j*H+k);
   if(j==target)label=dot;
   if(dot>mx){sum=sum*ex(mx-dot)+1;mx=dot;}else sum+=ex(dot-mx);
  }
  writef<float>(ws,i*16,mx-label+logSum(sum));
 }
}
__global__ __aicore__ void finishLoss(GM_ADDR ws,GM_ADDR label,GM_ADDR loss,L rows,L ignore,int reduction){
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 float sum=0,count=0;
 for(L i=0;i<rows;i++)if(PTR(int32_t,label)[i]!=ignore){sum+=readf<float>(ws,i*16);count+=1;}
 writef<float>(loss,0,reduction?sum:sum/count);
}
extern "C" void launch_linear_cross_entropy_kernel_bfloat16(GM_ADDR hidden, GM_ADDR weight, GM_ADDR labels, GM_ADDR loss, GM_ADDR workspace, int64_t tRows, int64_t hDim, int64_t vDim, struct LceTiling tiling, int32_t reduction, int64_t ignoreIndex, void* stream){
losses<uint16_t><<<tiling.usedCoreNum,nullptr,stream>>>(hidden,weight,labels,workspace,tRows,hDim,vDim,ignoreIndex);
 finishLoss<<<1,nullptr,stream>>>(workspace,labels,loss,tRows,ignoreIndex,reduction);
}
extern "C" void launch_linear_cross_entropy_kernel_half(GM_ADDR hidden, GM_ADDR weight, GM_ADDR labels, GM_ADDR loss, GM_ADDR workspace, int64_t tRows, int64_t hDim, int64_t vDim, struct LceTiling tiling, int32_t reduction, int64_t ignoreIndex, void* stream){
losses<half><<<tiling.usedCoreNum,nullptr,stream>>>(hidden,weight,labels,workspace,tRows,hDim,vDim,ignoreIndex);
 finishLoss<<<1,nullptr,stream>>>(workspace,labels,loss,tRows,ignoreIndex,reduction);
}
extern "C" void launch_linear_cross_entropy_kernel_float(GM_ADDR hidden, GM_ADDR weight, GM_ADDR labels, GM_ADDR loss, GM_ADDR workspace, int64_t tRows, int64_t hDim, int64_t vDim, struct LceTiling tiling, int32_t reduction, int64_t ignoreIndex, void* stream){
losses<float><<<tiling.usedCoreNum,nullptr,stream>>>(hidden,weight,labels,workspace,tRows,hDim,vDim,ignoreIndex);
 finishLoss<<<1,nullptr,stream>>>(workspace,labels,loss,tRows,ignoreIndex,reduction);
}
