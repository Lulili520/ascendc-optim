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
#include "q4_0_dequant_matmul_launch.h"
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

std::tuple<L,L,L> calc_castx_tiling_params(L M,L K){return {blocks(M),1,1};}
std::tuple<L,L,L,L> calc_dequant_tiling_params(L N,L K){return {blocks(N),1,1,32};}
std::tuple<L,L,L,L,L,L> calc_dequant_castx_tiling_params(L N,L K,L M){return {blocks(N),1,1,32,1,1};}
std::tuple<L,L,L,L> calc_matmul_tiling_params(L M,L N,L K){return {blocks(M*N),1,1,32};}
std::tuple<L,L,L> calc_fused_tiling_params(L M,L N,L K,L size){return {blocks(M*N),1,1};}
std::tuple<L,L,L> calc_fused_short_tiling_params(L M,L N,L K,L size){return calc_fused_tiling_params(M,N,K,size);}
DEV float code4(GM_ADDR q,GM_ADDR scale,L i){
 unsigned v=PTR(uint8_t,q)[i/32*16+i%16];
 return (coord(i%32<16?v&15:v>>4)-8.f)*readf<half>(scale,i/32);
}
template<class T>
__global__ __aicore__ void unpack(GM_ADDR q,GM_ADDR scale,GM_ADDR w,L N,L K,GM_ADDR x,GM_ADDR xp,L M){
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 for(L r=AscendC::GetBlockIdx();r<N+M;r+=AscendC::GetBlockNum())
 for(L j=0;j<K;j++){
  if(r<N)writef<float>(w,r*K+j,code4(q,scale,r*K+j));
  else writef<float>(xp,(r-N)*K+j,readf<T>(x,(r-N)*K+j));
 }
}
template<class T,bool packed>
__global__ __aicore__ void project(GM_ADDR x,GM_ADDR w,GM_ADDR scale,GM_ADDR y,L M,L N,L K){
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 for(L base=AscendC::GetBlockIdx()*32;base<M*N;base+=AscendC::GetBlockNum()*32)
 for(L i=base;i<base+32 && i<M*N;++i){
  float sum=0;
  for(L j=0;j<K;j++){
   L a=i/N*K+j,b=i%N*K+j;
   if constexpr(packed)sum+=readf<T>(x,a)*code4(w,scale,b);
   else sum+=readf<float>(x,a)*readf<float>(w,b);
  }
  writef<T>(y,i,sum);
 }
}
extern "C" void launch_dequant_kernel(GM_ADDR qweight, GM_ADDR scales, GM_ADDR w, int64_t N, int64_t K, int64_t numBlocks, int64_t rowsPerCore, int64_t rowsPerBlock, int64_t B, void* stream){
unpack<float><<<numBlocks,nullptr,stream>>>(qweight,scales,w,N,K,w,w,0);
}
extern "C" void launch_dequant_castx_kernel_half(GM_ADDR qweight, GM_ADDR scales, GM_ADDR x, GM_ADDR w, GM_ADDR xFp32, int64_t N, int64_t K, int64_t M, int64_t numBlocks, int64_t rowsPerCore, int64_t rowsPerBlock, int64_t rowsPerCoreX, int64_t rowsPerBlockX, void* stream){
unpack<half><<<numBlocks,nullptr,stream>>>(qweight,scales,w,N,K,x,xFp32,M);
}
extern "C" void launch_dequant_castx_kernel_bfloat16(GM_ADDR qweight, GM_ADDR scales, GM_ADDR x, GM_ADDR w, GM_ADDR xFp32, int64_t N, int64_t K, int64_t M, int64_t numBlocks, int64_t rowsPerCore, int64_t rowsPerBlock, int64_t rowsPerCoreX, int64_t rowsPerBlockX, void* stream){
unpack<uint16_t><<<numBlocks,nullptr,stream>>>(qweight,scales,w,N,K,x,xFp32,M);
}
extern "C" void launch_fused_dequant_matmul_half(GM_ADDR qweight, GM_ADDR scales, GM_ADDR x, GM_ADDR y, int64_t N, int64_t K, int64_t M, int64_t numBlocks, int64_t mRows, int64_t nCols, void* stream){
project<half,true><<<numBlocks,nullptr,stream>>>(x,qweight,scales,y,M,N,K);
}
extern "C" void launch_fused_dequant_matmul_bfloat16(GM_ADDR qweight, GM_ADDR scales, GM_ADDR x, GM_ADDR y, int64_t N, int64_t K, int64_t M, int64_t numBlocks, int64_t mRows, int64_t nCols, void* stream){
project<uint16_t,true><<<numBlocks,nullptr,stream>>>(x,qweight,scales,y,M,N,K);
}
extern "C" void launch_fused_dequant_matmul_float(GM_ADDR qweight, GM_ADDR scales, GM_ADDR x, GM_ADDR y, int64_t N, int64_t K, int64_t M, int64_t numBlocks, int64_t mRows, int64_t nCols, void* stream){
project<float,true><<<numBlocks,nullptr,stream>>>(x,qweight,scales,y,M,N,K);
}
extern "C" void launch_fused_dequant_matmul_short_half(GM_ADDR qweight, GM_ADDR scales, GM_ADDR x, GM_ADDR y, int64_t N, int64_t K, int64_t M, int64_t numBlocks, int64_t mRows, int64_t nCols, void* stream){
project<half,true><<<numBlocks,nullptr,stream>>>(x,qweight,scales,y,M,N,K);
}
extern "C" void launch_fused_dequant_matmul_short_bfloat16(GM_ADDR qweight, GM_ADDR scales, GM_ADDR x, GM_ADDR y, int64_t N, int64_t K, int64_t M, int64_t numBlocks, int64_t mRows, int64_t nCols, void* stream){
project<uint16_t,true><<<numBlocks,nullptr,stream>>>(x,qweight,scales,y,M,N,K);
}
extern "C" void launch_fused_dequant_matmul_short_float(GM_ADDR qweight, GM_ADDR scales, GM_ADDR x, GM_ADDR y, int64_t N, int64_t K, int64_t M, int64_t numBlocks, int64_t mRows, int64_t nCols, void* stream){
project<float,true><<<numBlocks,nullptr,stream>>>(x,qweight,scales,y,M,N,K);
}
extern "C" void launch_matmul_kernel_float(GM_ADDR a, GM_ADDR b, GM_ADDR c, int64_t M, int64_t N, int64_t K, int64_t mPerCore, int64_t nTile, int64_t kTile, int64_t numBlocks, void* stream){
project<float,false><<<numBlocks,nullptr,stream>>>(a,b,b,c,M,N,K);
}
extern "C" void launch_matmul_kernel_half(GM_ADDR a, GM_ADDR b, GM_ADDR c, int64_t M, int64_t N, int64_t K, int64_t mPerCore, int64_t nTile, int64_t kTile, int64_t numBlocks, void* stream){
project<half,false><<<numBlocks,nullptr,stream>>>(a,b,b,c,M,N,K);
}
extern "C" void launch_matmul_kernel_bf16(GM_ADDR a, GM_ADDR b, GM_ADDR c, int64_t M, int64_t N, int64_t K, int64_t mPerCore, int64_t nTile, int64_t kTile, int64_t numBlocks, void* stream){
project<uint16_t,false><<<numBlocks,nullptr,stream>>>(a,b,b,c,M,N,K);
}
