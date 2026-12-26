/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <tuple>
#include <algorithm>
#include "kernel_operator.h"
#include "platform/platform_ascendc.h"

template<class T,class I>
__global__ __aicore__ void kv_cache_append_kernel(GM_ADDR kc,GM_ADDR vc, GM_ADDR nk, GM_ADDR nv, GM_ADDR map,
    uint32_t rows,uint32_t width,uint32_t slots,uint32_t per) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    auto ids = (__gm__ I*)map;
    for (unsigned t=AscendC::GetBlockIdx()*per;t<rows && t<(AscendC::GetBlockIdx()+1)*per;++t){
        I dst=ids[t];
        if(dst<0 || dst>=slots)continue;
        bool last=true;
        for(unsigned j=t+1;j<rows;++j) if(ids[j]==dst){last=false;break;}
        if(!last)continue;
        for(unsigned j=0;j<width;++j){
            ((__gm__ T*)kc)[(int64_t)dst*width+j]=((__gm__ T*)nk)[(int64_t)t*width+j];
            ((__gm__ T*)vc)[(int64_t)dst*width+j]=((__gm__ T*)nv)[(int64_t)t*width+j];
        }
    }
}
std::tuple<int64_t,int64_t> calc_kv_cache_append_tiling_params(int64_t T){
    int64_t cores=platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAiv();
    int64_t n=std::max<int64_t>(1,std::min(T,cores));
    return {n,(T+n-1)/n};
}
extern "C" {

void launch_kv_cache_append_u16_i32(GM_ADDR k_cache, GM_ADDR v_cache, GM_ADDR new_k, GM_ADDR new_v,
    GM_ADDR slot_mapping, int64_t T, int64_t HD, int64_t S, int64_t numBlocks, int64_t perCoreTokens, void* stream)
{
    kv_cache_append_kernel<uint16_t, int32_t><<<numBlocks, 0, stream>>>(
        k_cache, v_cache, new_k, new_v, slot_mapping,
        (uint32_t)T, (uint32_t)HD, (uint32_t)S, (uint32_t)perCoreTokens);
}

void launch_kv_cache_append_u16_i64(GM_ADDR k_cache, GM_ADDR v_cache, GM_ADDR new_k, GM_ADDR new_v,
    GM_ADDR slot_mapping, int64_t T, int64_t HD, int64_t S, int64_t numBlocks, int64_t perCoreTokens, void* stream)
{
    kv_cache_append_kernel<uint16_t, int64_t><<<numBlocks, 0, stream>>>(
        k_cache, v_cache, new_k, new_v, slot_mapping,
        (uint32_t)T, (uint32_t)HD, (uint32_t)S, (uint32_t)perCoreTokens);
}

void launch_kv_cache_append_u32_i32(GM_ADDR k_cache, GM_ADDR v_cache, GM_ADDR new_k, GM_ADDR new_v,
    GM_ADDR slot_mapping, int64_t T, int64_t HD, int64_t S, int64_t numBlocks, int64_t perCoreTokens, void* stream)
{
    kv_cache_append_kernel<uint32_t, int32_t><<<numBlocks, 0, stream>>>(
        k_cache, v_cache, new_k, new_v, slot_mapping,
        (uint32_t)T, (uint32_t)HD, (uint32_t)S, (uint32_t)perCoreTokens);
}

void launch_kv_cache_append_u32_i64(GM_ADDR k_cache, GM_ADDR v_cache, GM_ADDR new_k, GM_ADDR new_v,
    GM_ADDR slot_mapping, int64_t T, int64_t HD, int64_t S, int64_t numBlocks, int64_t perCoreTokens, void* stream)
{
    kv_cache_append_kernel<uint32_t, int64_t><<<numBlocks, 0, stream>>>(
        k_cache, v_cache, new_k, new_v, slot_mapping,
        (uint32_t)T, (uint32_t)HD, (uint32_t)S, (uint32_t)perCoreTokens);
}

}
