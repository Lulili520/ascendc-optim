/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <algorithm>
#include <tuple>
#include "kernel_operator.h"
#include "platform/platform_ascendc.h"
#include "scatter_block_update_launch.h"
static int64_t blocks(int64_t n){
 int64_t aiv=platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAiv();
 return std::max<int64_t>(1,std::min(aiv,n));
}

ScatterBlockUpdateTilingParams calc_scatter_block_update_tiling_params(int64_t T,int64_t D){
 return {1,T,T,0,0};
}
// Preserve update order even when several tokens address the same row.
template<class T,class I>
__global__ __aicore__ void updateRows(GM_ADDR x,GM_ADDR u,GM_ADDR ids,ScatterBlockUpdateKernelArgs a){
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 auto idx=(__gm__ I*)ids;
 for(int64_t t=0;t<a.perCoreK;t++){
  int64_t base=idx[t*a.ist0]*a.is0+idx[t*a.ist0+a.ist1]*a.is1;
  for(int64_t j=0;j<a.D;++j)((__gm__ T*)x)[base+j*a.is2]=((__gm__ T*)u)[t*a.us0+j*a.us1];
 }
}
extern "C" void launch_scatter_block_update_f32_i32(GM_ADDR input, GM_ADDR update, GM_ADDR indices, ScatterBlockUpdateKernelArgs args, void* stream){
updateRows<uint32_t,int32_t><<<1,nullptr,stream>>>(input,update,indices,args);
}
extern "C" void launch_scatter_block_update_f32_i64(GM_ADDR input, GM_ADDR update, GM_ADDR indices, ScatterBlockUpdateKernelArgs args, void* stream){
updateRows<uint32_t,int64_t><<<1,nullptr,stream>>>(input,update,indices,args);
}
extern "C" void launch_scatter_block_update_f16_i32(GM_ADDR input, GM_ADDR update, GM_ADDR indices, ScatterBlockUpdateKernelArgs args, void* stream){
updateRows<uint16_t,int32_t><<<1,nullptr,stream>>>(input,update,indices,args);
}
extern "C" void launch_scatter_block_update_f16_i64(GM_ADDR input, GM_ADDR update, GM_ADDR indices, ScatterBlockUpdateKernelArgs args, void* stream){
updateRows<uint16_t,int64_t><<<1,nullptr,stream>>>(input,update,indices,args);
}
extern "C" void launch_scatter_block_update_bf16_i32(GM_ADDR input, GM_ADDR update, GM_ADDR indices, ScatterBlockUpdateKernelArgs args, void* stream){
updateRows<uint16_t,int32_t><<<1,nullptr,stream>>>(input,update,indices,args);
}
extern "C" void launch_scatter_block_update_bf16_i64(GM_ADDR input, GM_ADDR update, GM_ADDR indices, ScatterBlockUpdateKernelArgs args, void* stream){
updateRows<uint16_t,int64_t><<<1,nullptr,stream>>>(input,update,indices,args);
}
extern "C" void launch_scatter_block_update_i8_i32(GM_ADDR input, GM_ADDR update, GM_ADDR indices, ScatterBlockUpdateKernelArgs args, void* stream){
updateRows<int8_t,int32_t><<<1,nullptr,stream>>>(input,update,indices,args);
}
extern "C" void launch_scatter_block_update_i8_i64(GM_ADDR input, GM_ADDR update, GM_ADDR indices, ScatterBlockUpdateKernelArgs args, void* stream){
updateRows<int8_t,int64_t><<<1,nullptr,stream>>>(input,update,indices,args);
}
