// This software contains source code provided by Metax Integrated Circuits (Shanghai) Co., Ltd.
// Source: MXMACA SDK 3.7.2.0, include/mcr/mc_runtime_api_deprecated.h.
// Excluded non-scheduling deprecated entries: texture/array v0 and C++ std::map APIs.
// See THIRD_PARTY_NOTICES.md.

#pragma once

#include "mc_runtime_api.h"

#ifdef __cplusplus
extern "C" {
#endif

mcError_t mcMallocHost_v0(void **ptr, size_t size);
mcError_t mcHostAlloc_v0(void **pHost, size_t size, unsigned int flags);
mcError_t mcMemcpyAsync_v0(mcDeviceptr_t dst, mcDeviceptr_t src, size_t byteCount,
                           mcStream_t hStream);
mcError_t mcMemcpyPeer_v0(mcDeviceptr_t dstDevice, mcCtx_t dstContext, mcDeviceptr_t srcDevice,
                          mcCtx_t srcContext, size_t byteCount);
mcError_t mcMemcpyPeerAsync_v0(mcDeviceptr_t dstDevice, mcCtx_t dstContext, mcDeviceptr_t srcDevice,
                               mcCtx_t srcContext, size_t byteCount, mcStream_t hStream);
mcError_t mcStreamBatchMemOp(mcStream_t stream, unsigned int count,
                             mcStreamBatchMemOpParams *paramArray, unsigned int flags);
mcError_t mcGraphAddBatchMemOpNode(mcGraphNode_t *phGraphNode, mcGraph_t hGraph,
                                   const mcGraphNode_t *dependencies, size_t numDependencies,
                                   const mcBatchMemOpNodeParams *nodeParams);
mcError_t mcGraphBatchMemOpNodeGetParams(mcGraphNode_t hNode,
                                         mcBatchMemOpNodeParams *nodeParams_out);
mcError_t mcGraphBatchMemOpNodeSetParams(mcGraphNode_t hNode,
                                         const mcBatchMemOpNodeParams *nodeParams);
mcError_t mcGraphExecBatchMemOpNodeSetParams(mcGraphExec_t hGraphExec, mcGraphNode_t hNode,
                                             const mcBatchMemOpNodeParams *nodeParams);
mcError_t mcGetSymbolByFunc(void **symbolPtr, mcFunction_t functionPtr);
mcError_t mcDevicePrimaryCtxRelease(mcDevice_t dev);
mcError_t mcOccupancyAvailableDynamicSMemPerBlock_v0(size_t *dynamicSmemSize, mcFunction_t func,
                                                     int numBlocks, int blockSize);
mcError_t mcOccupancyMaxActiveBlocksPerMultiprocessor_v0(int *numBlocks, mcFunction_t func,
                                                         int blockSize, size_t dynamicSMemSize);
mcError_t mcOccupancyMaxActiveBlocksPerMultiprocessorWithFlags_v0(int *numBlocks, mcFunction_t func,
                                                                  int blockSize,
                                                                  size_t dynamicSMemSize,
                                                                  unsigned int flags);
mcError_t mcOccupancyMaxPotentialBlockSize_v0(int *minGridSize, int *blockSize, mcFunction_t func,
                                              mcOccupancyB2DSize blockSizeToDynamicSMemSize,
                                              size_t dynamicSMemSize, int blockSizeLimit);
mcError_t
mcOccupancyMaxPotentialBlockSizeWithFlags_v0(int *minGridSize, int *blockSize, mcFunction_t func,
                                             mcOccupancyB2DSize blockSizeToDynamicSMemSize,
                                             size_t dynamicSMemSize, int blockSizeLimit,
                                             unsigned int flags);
mcError_t mcMalloc_v0(void **ptr, size_t bytesize);
mcError_t mcMalloc_v1(void **ptr, size_t bytesize, unsigned int flag);
mcError_t mcGetLaunchKernelError();
mcError_t mcResetLaunchKernelError();
mcError_t mcSetPrimaryCtxBindState();
bool mcGetPrimaryCtxBindState();

#ifdef __cplusplus
}
#endif
