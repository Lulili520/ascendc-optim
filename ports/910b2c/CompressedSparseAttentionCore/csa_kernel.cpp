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
#include "csa_launch.h"
static int64_t blocks(int64_t n){
 int64_t aiv=platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAiv();
 return std::max<int64_t>(1,std::min(aiv,n));
}
#include <cmath>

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

CsaTilingData calc_csa_tiling_params(L B,L S,L H,L D,L K,L C,L start,float scale,L bytes){
 CsaTilingData t={};t.B=B;t.S=S;t.H=H;t.D=D;t.K=K;t.C=C;t.queryStart=start;t.scale=scale>0?scale:1.f/std::sqrt(float(D));
 t.numBlocks=blocks(B*S*H);t.dtypeSize=bytes;return t;
}
template<class T>
__global__ __aicore__ void attend(GM_ADDR q,GM_ADDR compressed,GM_ADDR window,GM_ADDR idx,GM_ADDR sink,GM_ADDR out,CsaTilingData t){
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 L D=t.D,rows=t.B*t.S*t.H,hist=t.queryStart<127?t.queryStart:127;
 for(L off=AscendC::GetBlockIdx()*32;off<rows*D;off+=AscendC::GetBlockNum()*32){
  for(L start=off;start<off+32 && start<rows*D;){
   L i=start/D,b=i/t.H/t.S,s=i/t.H%t.S;
   L end=(i+1)*D<off+32?(i+1)*D:off+32;
   float acc[32]={},mx=readf<float>(sink,i%t.H),den=1.f;
   for(L j=hist+s>127?hist+s-127:0;j<=hist+s+t.K;j++){
    GM_ADDR src=window; L row=b*(hist+t.S)+j;
    if(j>hist+s){
     L id=PTR(int32_t,idx)[(b*t.S+s)*t.K+j-hist-s-1];
     if(id<0||id>=t.C||(id+1)*4>t.queryStart+s+1)continue;
     src=compressed;row=b*t.C+id;
    }
    float dot=0;
    for(L k=0;k<D;k++)dot+=readf<T>(q,i*D+k)*readf<T>(src,row*D+k);
    dot*=t.scale;
    float next=dot>mx?dot:mx,a=ex(mx-next),v=ex(dot-next);
    for(L k=start;k<end;++k)acc[k-start]=acc[k-start]*a+v*readf<T>(src,row*D+k-i*D);
    mx=next;den=den*a+v;
   }
   for(L k=start;k<end;++k)writef<T>(out,k,acc[k-start]/den);
   start=end;
  }
 }
}
extern "C" void launch_csa_kernel_float(GM_ADDR query, GM_ADDR compressed_kv, GM_ADDR window_kv, GM_ADDR compressed_indices, GM_ADDR attn_sink, GM_ADDR y, CsaTilingData tiling, void *stream){
attend<float><<<tiling.numBlocks,nullptr,stream>>>(query,compressed_kv,window_kv,compressed_indices,attn_sink,y,tiling);
}
extern "C" void launch_csa_kernel_half(GM_ADDR query, GM_ADDR compressed_kv, GM_ADDR window_kv, GM_ADDR compressed_indices, GM_ADDR attn_sink, GM_ADDR y, CsaTilingData tiling, void *stream){
attend<half><<<tiling.numBlocks,nullptr,stream>>>(query,compressed_kv,window_kv,compressed_indices,attn_sink,y,tiling);
}
extern "C" void launch_csa_kernel_bfloat16(GM_ADDR query, GM_ADDR compressed_kv, GM_ADDR window_kv, GM_ADDR compressed_indices, GM_ADDR attn_sink, GM_ADDR y, CsaTilingData tiling, void *stream){
attend<uint16_t><<<tiling.numBlocks,nullptr,stream>>>(query,compressed_kv,window_kv,compressed_indices,attn_sink,y,tiling);
}
extern "C" void launch_csa_single_key_float(GM_ADDR query, GM_ADDR compressed_kv, GM_ADDR window_kv, GM_ADDR compressed_indices, GM_ADDR attn_sink, GM_ADDR y, CsaTilingData tiling, void *stream){
attend<float><<<tiling.numBlocks,nullptr,stream>>>(query,compressed_kv,window_kv,compressed_indices,attn_sink,y,tiling);
}
extern "C" void launch_csa_single_key_half(GM_ADDR query, GM_ADDR compressed_kv, GM_ADDR window_kv, GM_ADDR compressed_indices, GM_ADDR attn_sink, GM_ADDR y, CsaTilingData tiling, void *stream){
attend<half><<<tiling.numBlocks,nullptr,stream>>>(query,compressed_kv,window_kv,compressed_indices,attn_sink,y,tiling);
}
extern "C" void launch_csa_single_key_bfloat16(GM_ADDR query, GM_ADDR compressed_kv, GM_ADDR window_kv, GM_ADDR compressed_indices, GM_ADDR attn_sink, GM_ADDR y, CsaTilingData tiling, void *stream){
attend<uint16_t><<<tiling.numBlocks,nullptr,stream>>>(query,compressed_kv,window_kv,compressed_indices,attn_sink,y,tiling);
}
extern "C" void launch_csa_narrow_panel_float(GM_ADDR query, GM_ADDR compressed_kv, GM_ADDR window_kv, GM_ADDR compressed_indices, GM_ADDR attn_sink, GM_ADDR y, CsaTilingData tiling, void *stream){
attend<float><<<tiling.numBlocks,nullptr,stream>>>(query,compressed_kv,window_kv,compressed_indices,attn_sink,y,tiling);
}
extern "C" void launch_csa_narrow_panel_half(GM_ADDR query, GM_ADDR compressed_kv, GM_ADDR window_kv, GM_ADDR compressed_indices, GM_ADDR attn_sink, GM_ADDR y, CsaTilingData tiling, void *stream){
attend<half><<<tiling.numBlocks,nullptr,stream>>>(query,compressed_kv,window_kv,compressed_indices,attn_sink,y,tiling);
}
extern "C" void launch_csa_narrow_panel_bfloat16(GM_ADDR query, GM_ADDR compressed_kv, GM_ADDR window_kv, GM_ADDR compressed_indices, GM_ADDR attn_sink, GM_ADDR y, CsaTilingData tiling, void *stream){
attend<uint16_t><<<tiling.numBlocks,nullptr,stream>>>(query,compressed_kv,window_kv,compressed_indices,attn_sink,y,tiling);
}
