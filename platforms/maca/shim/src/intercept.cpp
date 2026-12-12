
#include <cstring>
#include <atomic>
#include "xsched/utils/function.h"
#include "xsched/utils/symbol.h"
#include "xsched/maca/hal/driver.h"
#include "xsched/maca/shim/shim.h"

using namespace xsched::maca;

// Queries and resource management

DEFINE_EXPORT_C_REDIRECT_CALL(Driver::Init, mcError_t, mcInit, unsigned int, flags);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::RuntimeGetVersion, mcError_t, mcRuntimeGetVersion, int *, version);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::DriverGetVersion, mcError_t, mcDriverGetVersion, int *, version);

DEFINE_EXPORT_C_REDIRECT_CALL(Driver::GetDevice, mcError_t, mcGetDevice, int *, deviceId);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::GetDeviceCount, mcError_t, mcGetDeviceCount, int *, count);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::SetDevice, mcError_t, mcSetDevice, int, deviceId);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::DeviceGetName, mcError_t, mcDeviceGetName, char *, name, int, len, mcDevice_t, device);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::DeviceGetPCIBusId, mcError_t, mcDeviceGetPCIBusId, char *, pciBusId, int, len, int, device);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::DeviceGetUuid, mcError_t, mcDeviceGetUuid, mcUuid_t *, uuid, mcDevice_t, device);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::DeviceGetAttribute, mcError_t, mcDeviceGetAttribute, int *, value, mcDeviceAttribute_t, attr, int, deviceId);
DEFINE_EXPORT_C_REDIRECT_CALL(XDeviceReset, mcError_t, mcDeviceReset);

DEFINE_EXPORT_C_REDIRECT_CALL(Driver::CtxCreate, mcError_t, mcCtxCreate, mcCtx_t *, pctx, unsigned int, flags, mcDevice_t, dev);
DEFINE_EXPORT_C_REDIRECT_CALL(XCtxDestroy, mcError_t, mcCtxDestroy, mcCtx_t, ctx);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::CtxSetCurrent, mcError_t, mcCtxSetCurrent, mcCtx_t, ctx);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::CtxGetCurrent, mcError_t, mcCtxGetCurrent, mcCtx_t *, pctx);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::CtxGetDevice, mcError_t, mcCtxGetDevice, mcDevice_t *, device);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::CtxPushCurrent, mcError_t, mcCtxPushCurrent, mcCtx_t, ctx);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::CtxPopCurrent, mcError_t, mcCtxPopCurrent, mcCtx_t *, pctx);

DEFINE_EXPORT_C_REDIRECT_CALL(Driver::StreamGetFlags, mcError_t, mcStreamGetFlags, mcStream_t, stream, unsigned int *, flags);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::StreamGetPriority, mcError_t, mcStreamGetPriority, mcStream_t, stream, int *, priority);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::StreamGetDevice, mcError_t, mcStreamGetDevice, mcStream_t, stream, mcDevice_t *, device);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::StreamGetCtx, mcError_t, mcStreamGetCtx, mcStream_t, stream, mcCtx_t *, ctx);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::StreamIsCapturing, mcError_t, mcStreamIsCapturing,
                              mcStream_t, stream, mcStreamCaptureStatus *, pCaptureStatus);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::StreamGetCaptureInfo, mcError_t, mcStreamGetCaptureInfo,
                              mcStream_t, stream, mcStreamCaptureStatus *, captureStatus_out,
                              unsigned long long *, id_out, mcGraph_t *, graph_out,
                              const mcGraphNode_t **, dependencies_out, size_t *, numDependencies_out);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::StreamGetAttribute, mcError_t, mcStreamGetAttribute,
                              mcStream_t, hStream, mcStreamAttrID, attr, mcStreamAttrValue *, value_out);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::StreamGetId, mcError_t, mcStreamGetId,
                              mcStream_t, hStream, unsigned long long *, streamId);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::StreamCheckReuseQueue, mcError_t, mcStreamCheckReuseQueue,
                              const mcStream_t *, streams, size_t, numStreams, bool *, isReuse);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::StreamCheckQueueAddtionalInfo, mcError_t,
                              mcStreamCheckQueueAddtionalInfo, mcStream_t, stream, uint64_t *, info);

// Track event ownership and pending records for elapsed-time queries.
DEFINE_EXPORT_C_REDIRECT_CALL(XEventCreate, mcError_t, mcEventCreate, mcEvent_t *, event);
DEFINE_EXPORT_C_REDIRECT_CALL(XEventCreateWithFlags, mcError_t, mcEventCreateWithFlags, mcEvent_t *, event, unsigned int, flags);
DEFINE_EXPORT_C_REDIRECT_CALL(XEventElapsedTime, mcError_t, mcEventElapsedTime, float *, ms, mcEvent_t, start, mcEvent_t, stop);

// Pinned memory can be used by delayed device work; FreeHost drains managed work first.
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::MallocHost, mcError_t, mcMallocHost, void **, ptr, size_t, size, unsigned int, flags);
DEFINE_EXPORT_C_REDIRECT_CALL(XFreeHost, mcError_t, mcFreeHost, void *, ptr);
DEFINE_EXPORT_C_REDIRECT_CALL(XHostUnregister, mcError_t, mcHostUnregister, void *, ptr);
DEFINE_EXPORT_C_REDIRECT_CALL(XModuleUnload, mcError_t, mcModuleUnload, mcModule_t, module);
DEFINE_EXPORT_C_REDIRECT_CALL(XMemPoolDestroy, mcError_t, mcMemPoolDestroy, mcMemPool_t, pool);

// Merge allocation failures with the caller's native last-error state.
DEFINE_EXPORT_C_REDIRECT_CALL(XGetLastError, mcError_t, mcGetLastError);
DEFINE_EXPORT_C_REDIRECT_CALL(XPeekAtLastError, mcError_t, mcPeekAtLastError);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::GetErrorString, const char *, mcGetErrorString, mcError_t, error);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::GetErrorName, const char *, mcGetErrorName, mcError_t, error);

// Stream-ordered operations
DEFINE_EXPORT_C_REDIRECT_CALL(XLaunchKernel, mcError_t, mcLaunchKernel,
                              const void *, function_address, dim3, numBlocks, dim3, dimBlocks,
                              void **, args, size_t, sharedMemBytes, mcStream_t, stream);
DEFINE_EXPORT_C_REDIRECT_CALL(XModuleLaunchKernel, mcError_t, mcModuleLaunchKernel,
                              mcFunction_t, f, unsigned int, gridDimX, unsigned int, gridDimY, unsigned int, gridDimZ,
                              unsigned int, blockDimX, unsigned int, blockDimY, unsigned int, blockDimZ,
                              unsigned int, sharedMemBytes, mcStream_t, stream, void **, kernelParams, void **, extra);
DEFINE_EXPORT_C_REDIRECT_CALL(XLaunchHostFunc, mcError_t, mcLaunchHostFunc,
                              mcStream_t, stream, mcHostFn_t, fn, void *, userData);

DEFINE_EXPORT_C_REDIRECT_CALL(XMemcpyAsync, mcError_t, mcMemcpyAsync,
                              void *, dst, const void *, src, size_t, count, mcMemcpyKind, kind, mcStream_t, stream);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::Memcpy, mcError_t, mcMemcpy,
                              void *, dst, const void *, src, size_t, count, mcMemcpyKind, kind);
DEFINE_EXPORT_C_REDIRECT_CALL(XMemsetAsync, mcError_t, mcMemsetAsync,
                              void *, dst, int, value, size_t, size_bytes, mcStream_t, stream);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::Memset, mcError_t, mcMemset,
                              void *, dst, int, value, size_t, size_bytes);

// Stream-less copies and memsets are forwarded to the runtime unchanged, matching the CUDA
// and HIP backends: they are not converted into commands and no queue is drained for them.
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::MemcpyHtoD, mcError_t, mcMemcpyHtoD,
                              mcDeviceptr_t, dstDevice, const void *, srcHost, size_t, ByteCount);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::MemcpyDtoH, mcError_t, mcMemcpyDtoH,
                              void *, dstHost, mcDeviceptr_t, srcDevice, size_t, ByteCount);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::MemcpyDtoD, mcError_t, mcMemcpyDtoD,
                              mcDeviceptr_t, dstDevice, mcDeviceptr_t, srcDevice, size_t, ByteCount);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::Memcpy2D, mcError_t, mcMemcpy2D,
                              void *, dst, size_t, dpitch, const void *, src, size_t, spitch,
                              size_t, width, size_t, height, mcMemcpyKind, kind);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::Memcpy2DUnaligned, mcError_t, mcMemcpy2DUnaligned,
                              const mc_Memcpy2D *, pCopy);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::Memcpy2DToArray, mcError_t, mcMemcpy2DToArray,
                              mcArray *, dst, size_t, wOffset, size_t, hOffset, const void *, src,
                              size_t, spitch, size_t, width, size_t, height, mcMemcpyKind, kind);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::Memcpy3D, mcError_t, mcMemcpy3D,
                              const mcMemcpy3DParms *, pCopy);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::MemcpyToArray, mcError_t, mcMemcpyToArray,
                              mcArray *, dst, size_t, wOffset, size_t, hOffset, const void *, src,
                              size_t, count, mcMemcpyKind, kind);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::MemcpyToSymbol, mcError_t, mcMemcpyToSymbol,
                              const void *, symbol, const void *, src, size_t, sizeBytes,
                              size_t, offset, mcMemcpyKind, kind);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::MemcpyFromSymbol, mcError_t, mcMemcpyFromSymbol,
                              void *, dst, const void *, symbol, size_t, sizeBytes,
                              size_t, offset, mcMemcpyKind, kind);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::MemcpyPeer, mcError_t, mcMemcpyPeer,
                              void *, dst, int, dstDevice, const void *, src, int, srcDevice,
                              size_t, sizeBytes);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::MemcpyParam2D, mcError_t, mcMemcpyParam2D,
                              const mc_Memcpy2D *, pCopy);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::MemcpyParam3D, mcError_t, mcMemcpyParam3D,
                              const mc_Memcpy3D *, pCopy);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::MemsetD8, mcError_t, mcMemsetD8,
                              mcDeviceptr_t, dstDevice, unsigned char, mValue, size_t, mSize);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::MemsetD16, mcError_t, mcMemsetD16,
                              mcDeviceptr_t, dstDevice, unsigned short, mValue, size_t, mSize);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::MemsetD32, mcError_t, mcMemsetD32,
                              mcDeviceptr_t, dstDevice, unsigned int, mValue, size_t, mSize);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::Memset2D, mcError_t, mcMemset2D,
                              void *, dst, size_t, pitch, int, value, size_t, width, size_t, height);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::Memset3D, mcError_t, mcMemset3D,
                              struct mcPitchedPtr, pitchedDevPtr, int, value,
                              struct mcExtent, extent);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::MemsetD2D8, mcError_t, mcMemsetD2D8,
                              mcDeviceptr_t, dstDevice, size_t, dstPitch, unsigned char, mValue,
                              size_t, mWidth, size_t, mHeight);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::MemsetD2D16, mcError_t, mcMemsetD2D16,
                              mcDeviceptr_t, dstDevice, size_t, dstPitch, unsigned short, mValue,
                              size_t, mWidth, size_t, mHeight);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::MemsetD2D32, mcError_t, mcMemsetD2D32,
                              mcDeviceptr_t, dstDevice, size_t, dstPitch, unsigned int, mValue,
                              size_t, mWidth, size_t, mHeight);
DEFINE_EXPORT_C_REDIRECT_CALL(Driver::MemcpyPeer_v0, mcError_t, mcMemcpyPeer_v0,
                              mcDeviceptr_t, dstDevice, mcCtx_t, dstContext,
                              mcDeviceptr_t, srcDevice, mcCtx_t, srcContext, size_t, byteCount);

// Deprecated stream-based entry points: rejected on managed streams.
DEFINE_EXPORT_C_REDIRECT_CALL(XMemcpyAsync_v0, mcError_t, mcMemcpyAsync_v0,
                              mcDeviceptr_t, dst, mcDeviceptr_t, src, size_t, byteCount,
                              mcStream_t, hStream);
DEFINE_EXPORT_C_REDIRECT_CALL(XMemcpyPeerAsync_v0, mcError_t, mcMemcpyPeerAsync_v0,
                              mcDeviceptr_t, dstDevice, mcCtx_t, dstContext,
                              mcDeviceptr_t, srcDevice, mcCtx_t, srcContext, size_t, byteCount,
                              mcStream_t, hStream);
DEFINE_EXPORT_C_REDIRECT_CALL(XStreamBatchMemOp, mcError_t, mcStreamBatchMemOp,
                              mcStream_t, stream, unsigned int, count,
                              mcStreamBatchMemOpParams *, paramArray, unsigned int, flags);
DEFINE_EXPORT_C_REDIRECT_CALL(XMalloc, mcError_t, mcMalloc, void **, ptr, size_t, size);
DEFINE_EXPORT_C_REDIRECT_CALL(XFree, mcError_t, mcFree, void *, ptr);

DEFINE_EXPORT_C_REDIRECT_CALL(XStreamCreate, mcError_t, mcStreamCreate, mcStream_t *, stream);
DEFINE_EXPORT_C_REDIRECT_CALL(XStreamCreateWithFlags, mcError_t, mcStreamCreateWithFlags, mcStream_t *, stream, unsigned int, flags);
DEFINE_EXPORT_C_REDIRECT_CALL(XStreamCreateWithPriority, mcError_t, mcStreamCreateWithPriority, mcStream_t *, stream, unsigned int, flags, int, priority);
DEFINE_EXPORT_C_REDIRECT_CALL(XStreamDestroy, mcError_t, mcStreamDestroy, mcStream_t, stream);
DEFINE_EXPORT_C_REDIRECT_CALL(XStreamQuery, mcError_t, mcStreamQuery, mcStream_t, stream);
DEFINE_EXPORT_C_REDIRECT_CALL(XStreamSynchronize, mcError_t, mcStreamSynchronize, mcStream_t, stream);
DEFINE_EXPORT_C_REDIRECT_CALL(XStreamWaitEvent, mcError_t, mcStreamWaitEvent, mcStream_t, stream, mcEvent_t, event, unsigned int, flags);

DEFINE_EXPORT_C_REDIRECT_CALL(XEventRecord, mcError_t, mcEventRecord, mcEvent_t, event, mcStream_t, stream);
DEFINE_EXPORT_C_REDIRECT_CALL(XEventRecordWithFlags, mcError_t, mcEventRecordWithFlags, mcEvent_t, event, mcStream_t, stream, unsigned int, flags);
DEFINE_EXPORT_C_REDIRECT_CALL(XEventQuery, mcError_t, mcEventQuery, mcEvent_t, event);
DEFINE_EXPORT_C_REDIRECT_CALL(XEventSynchronize, mcError_t, mcEventSynchronize, mcEvent_t, event);
DEFINE_EXPORT_C_REDIRECT_CALL(XEventDestroy, mcError_t, mcEventDestroy, mcEvent_t, event);

DEFINE_EXPORT_C_REDIRECT_CALL(XDeviceSynchronize, mcError_t, mcDeviceSynchronize);
DEFINE_EXPORT_C_REDIRECT_CALL(XCtxSynchronize, mcError_t, mcCtxSynchronize);

DEFINE_EXPORT_C_REDIRECT_CALL(XMemsetD8Async, mcError_t, mcMemsetD8Async,
                              mcDeviceptr_t, dst, unsigned char, value, size_t, count, mcStream_t, stream);
DEFINE_EXPORT_C_REDIRECT_CALL(XMemsetD16Async, mcError_t, mcMemsetD16Async,
                              mcDeviceptr_t, dst, unsigned short, value, size_t, count, mcStream_t, stream);
DEFINE_EXPORT_C_REDIRECT_CALL(XMemcpy2DAsync, mcError_t, mcMemcpy2DAsync,
                              void *, dst, size_t, dpitch, const void *, src, size_t, spitch,
                              size_t, width, size_t, height, mcMemcpyKind, kind, mcStream_t, stream);
DEFINE_EXPORT_C_REDIRECT_CALL(XMemcpy3DAsync, mcError_t, mcMemcpy3DAsync,
                              const mcMemcpy3DParms *, params, mcStream_t, stream);
DEFINE_EXPORT_C_REDIRECT_CALL(XMemcpyPeerAsync, mcError_t, mcMemcpyPeerAsync,
                              void *, dst, int, dst_device, const void *, src, int, src_device,
                              size_t, size, mcStream_t, stream);
DEFINE_EXPORT_C_REDIRECT_CALL(XFreeAsync, mcError_t, mcFreeAsync, void *, ptr, mcStream_t, stream);
DEFINE_EXPORT_C_REDIRECT_CALL(XMallocAsync, mcError_t, mcMallocAsync,
                              void **, ptr, size_t, size, mcStream_t, stream);
DEFINE_EXPORT_C_REDIRECT_CALL(XMallocFromPoolAsync, mcError_t, mcMallocFromPoolAsync,
                              void **, ptr, size_t, size, mcMemPool_t, pool, mcStream_t, stream);
DEFINE_EXPORT_C_REDIRECT_CALL(XMemsetD32Async, mcError_t, mcMemsetD32Async,
                              mcDeviceptr_t, dst, unsigned int, value, size_t, count, mcStream_t, stream);
DEFINE_EXPORT_C_REDIRECT_CALL(XStreamBeginCapture, mcError_t, mcStreamBeginCapture,
                              mcStream_t, stream, mcStreamCaptureMode, mode);
DEFINE_EXPORT_C_REDIRECT_CALL(XGraphLaunch, mcError_t, mcGraphLaunch,
                              mcGraphExec_t, graph, mcStream_t, stream);

// Entry points beyond the first minimal implementation. They are routed to the
// shim so that a managed stream fails explicitly instead of bypassing the queue.
DEFINE_EXPORT_C_REDIRECT_CALL(XMemAllocAsync, mcError_t, mcMemAllocAsync,
                              mcDeviceptr_t *, dptr, size_t, bytesize, mcStream_t, hStream);
DEFINE_EXPORT_C_REDIRECT_CALL(XMemAllocFromPoolAsync, mcError_t, mcMemAllocFromPoolAsync,
                              mcDeviceptr_t *, dptr, size_t, bytesize, mcMemPool_t, pool, mcStream_t, hStream);
DEFINE_EXPORT_C_REDIRECT_CALL(XMemFreeAsync, mcError_t, mcMemFreeAsync,
                              mcDeviceptr_t, dptr, mcStream_t, hStream);
DEFINE_EXPORT_C_REDIRECT_CALL(XMemcpyParam2DAsync, mcError_t, mcMemcpyParam2DAsync,
                              const mc_Memcpy2D *, pCopy, mcStream_t, stream);
DEFINE_EXPORT_C_REDIRECT_CALL(XMemcpyParam3DAsync, mcError_t, mcMemcpyParam3DAsync,
                              const mc_Memcpy3D *, pCopy, mcStream_t, hStream);
DEFINE_EXPORT_C_REDIRECT_CALL(XMemcpyWithStream, mcError_t, mcMemcpyWithStream,
                              void *, dst, const void *, src, size_t, sizeBytes, mcMemcpyKind, kind, mcStream_t, stream);
DEFINE_EXPORT_C_REDIRECT_CALL(XMemcpyFromSymbolAsync, mcError_t, mcMemcpyFromSymbolAsync,
                              void *, dst, const void *, symbol, size_t, sizeBytes, size_t, offset,
                              mcMemcpyKind, kind, mcStream_t, stream);
DEFINE_EXPORT_C_REDIRECT_CALL(XMemcpyToSymbolAsync, mcError_t, mcMemcpyToSymbolAsync,
                              const void *, symbol, const void *, src, size_t, sizeBytes, size_t, offset,
                              mcMemcpyKind, kind, mcStream_t, stream);
DEFINE_EXPORT_C_REDIRECT_CALL(XMemcpyDtoDAsync, mcError_t, mcMemcpyDtoDAsync,
                              mcDeviceptr_t, dstDevice, mcDeviceptr_t, srcDevice, size_t, ByteCount, mcStream_t, hStream);
DEFINE_EXPORT_C_REDIRECT_CALL(XMemcpyDtoHAsync, mcError_t, mcMemcpyDtoHAsync,
                              void *, dstHost, mcDeviceptr_t, srcDevice, size_t, ByteCount, mcStream_t, hStream);
DEFINE_EXPORT_C_REDIRECT_CALL(XMemcpyHtoDAsync, mcError_t, mcMemcpyHtoDAsync,
                              mcDeviceptr_t, dstDevice, const void *, srcHost, size_t, ByteCount, mcStream_t, hStream);
DEFINE_EXPORT_C_REDIRECT_CALL(XMemset2DAsync, mcError_t, mcMemset2DAsync,
                              void *, dst, size_t, pitch, int, value, size_t, width, size_t, height, mcStream_t, stream);
DEFINE_EXPORT_C_REDIRECT_CALL(XMemset3DAsync, mcError_t, mcMemset3DAsync,
                              struct mcPitchedPtr, pitchedDevPtr, int, value, struct mcExtent, extent, mcStream_t, stream);
DEFINE_EXPORT_C_REDIRECT_CALL(XMemsetD2D8Async, mcError_t, mcMemsetD2D8Async,
                              mcDeviceptr_t, dstDevice, size_t, dstPitch, unsigned char, mValue,
                              size_t, mWidth, size_t, mHeight, mcStream_t, hStream);
DEFINE_EXPORT_C_REDIRECT_CALL(XMemsetD2D16Async, mcError_t, mcMemsetD2D16Async,
                              mcDeviceptr_t, dstDevice, size_t, dstPitch, unsigned short, mValue,
                              size_t, mWidth, size_t, mHeight, mcStream_t, hStream);
DEFINE_EXPORT_C_REDIRECT_CALL(XMemsetD2D32Async, mcError_t, mcMemsetD2D32Async,
                              mcDeviceptr_t, dstDevice, size_t, dstPitch, unsigned int, mValue,
                              size_t, mWidth, size_t, mHeight, mcStream_t, hStream);
DEFINE_EXPORT_C_REDIRECT_CALL(XExtBatchCopyFlagAndWait, mcError_t, mcExtBatchCopyFlagAndWait,
                              mcCopyFlag_t *, copyBatch, size_t, cpBatchSize, mcWait_t *, waitBatch,
                              size_t, waitBatchSize, mcStream_t, stream);
DEFINE_EXPORT_C_REDIRECT_CALL(XExtBatchCopyFlagAndWaitV2, mcError_t, mcExtBatchCopyFlagAndWaitV2,
                              mcCopyFlag_t *, copyBatch, size_t, cpBatchSize, mcWait_t *, waitBatch,
                              size_t, waitBatchSize, mcStream_t, stream);
DEFINE_EXPORT_C_REDIRECT_CALL(XLaunchCooperativeKernel, mcError_t, mcLaunchCooperativeKernel,
                              const void *, f, dim3, gridDim, dim3, blockDim, void **, kernelParams,
                              unsigned int, sharedMemBytes, mcStream_t, stream);
DEFINE_EXPORT_C_REDIRECT_CALL(XGraphUpload, mcError_t, mcGraphUpload,
                              mcGraphExec_t, graphExec, mcStream_t, stream);
DEFINE_EXPORT_C_REDIRECT_CALL(XDeviceConfigAsync, mcError_t, mcDeviceConfigAsync,
                              enum mcDeviceConfig_t, config, void *, value, mcStream_t, stream);
DEFINE_EXPORT_C_REDIRECT_CALL(XMemPrefetchAsync, mcError_t, mcMemPrefetchAsync,
                              const void *, dev_ptr, size_t, count, int, device, mcStream_t, stream);

DEFINE_EXPORT_C_REDIRECT_CALL(XStreamWaitValue32, mcError_t, mcStreamWaitValue32,
                              mcStream_t, stream, void *, ptr, uint32_t, value, unsigned int, flags);
DEFINE_EXPORT_C_REDIRECT_CALL(XStreamWaitValue64, mcError_t, mcStreamWaitValue64,
                              mcStream_t, stream, void *, ptr, uint64_t, value, unsigned int, flags);
DEFINE_EXPORT_C_REDIRECT_CALL(XStreamWriteValue32, mcError_t, mcStreamWriteValue32,
                              mcStream_t, stream, void *, ptr, uint32_t, value, unsigned int, flags);
DEFINE_EXPORT_C_REDIRECT_CALL(XStreamWriteValue64, mcError_t, mcStreamWriteValue64,
                              mcStream_t, stream, void *, ptr, uint64_t, value, unsigned int, flags);
DEFINE_EXPORT_C_REDIRECT_CALL(XStreamBeginCaptureToGraph, mcError_t, mcStreamBeginCaptureToGraph,
                              mcStream_t, stream, mcGraph_t, graph, const mcGraphNode_t *, dependencies,
                              const mcGraphEdgeData *, dependencyData, size_t, numDependencies,
                              mcStreamCaptureMode, mode);
DEFINE_EXPORT_C_REDIRECT_CALL(XStreamEndCapture, mcError_t, mcStreamEndCapture,
                              mcStream_t, stream, mcGraph_t *, pGraph);
DEFINE_EXPORT_C_REDIRECT_CALL(XStreamUpdateCaptureDependencies, mcError_t, mcStreamUpdateCaptureDependencies,
                              mcStream_t, stream, mcGraphNode_t *, dependencies, size_t, numDependencies,
                              unsigned int, flags);
DEFINE_EXPORT_C_REDIRECT_CALL(XStreamSetAttribute, mcError_t, mcStreamSetAttribute,
                              mcStream_t, hStream, mcStreamAttrID, attr, const mcStreamAttrValue *, value);
DEFINE_EXPORT_C_REDIRECT_CALL(XStreamAttachMemAsync, mcError_t, mcStreamAttachMemAsync,
                              mcStream_t, stream, void *, devPtr, size_t, length, unsigned int, flags);
DEFINE_EXPORT_C_REDIRECT_CALL(XStreamAddCallback, mcError_t, mcStreamAddCallback,
                              mcStream_t, stream, mcStreamCallback_t, callback, void *, userData, unsigned int, flags);
DEFINE_EXPORT_C_REDIRECT_CALL(XExtLaunchKernelGGL, mcError_t, mcExtLaunchKernelGGL,
                              void *, kernel, dim3, numBlocks, dim3, dimBlocks, void **, args,
                              uint32_t, sharedMemBytes, mcStream_t, stream,
                              mcEvent_t, startEvent, mcEvent_t, stopEvent, uint32_t, flags);

// Same set, grouped where the signature needs an individual decision: two
// streams, configuration structures, batches, conditional upload, or timing.
DEFINE_EXPORT_C_REDIRECT_CALL(XStreamCopyAttributes, mcError_t, mcStreamCopyAttributes,
                              mcStream_t, dst, mcStream_t, src);
DEFINE_EXPORT_C_REDIRECT_CALL(XLaunchKernelExC, mcError_t, mcLaunchKernelExC,
                              const mcLaunchConfig_t *, config, const void *, func, void **, args);
DEFINE_EXPORT_C_REDIRECT_CALL(XModuleLaunchKernelEx, mcError_t, mcModuleLaunchKernelEx,
                              const mcLaunchConfigExtension *, config, mcFunction_t, f,
                              void **, kernelParams, void **, extra);
DEFINE_EXPORT_C_REDIRECT_CALL(XLaunchBatchKernels, mcError_t, mcLaunchBatchKernels,
                              const mcLaunchParams *, launchParamsList, unsigned int, numKernels);
DEFINE_EXPORT_C_REDIRECT_CALL(XModuleLaunchBatchKernels, mcError_t, mcModuleLaunchBatchKernels,
                              const mcModuleLaunchKernelParams *, launchParamsList, unsigned int, numKernels);
DEFINE_EXPORT_C_REDIRECT_CALL(XLaunchCooperativeKernelMultiDevice, mcError_t, mcLaunchCooperativeKernelMultiDevice,
                              mcLaunchParams *, launchParamsList, int, numDevices, unsigned int, flags);
DEFINE_EXPORT_C_REDIRECT_CALL(XExtLaunchMultiKernelMultiDevice, mcError_t, mcExtLaunchMultiKernelMultiDevice,
                              mcLaunchParams *, launchParamsList, int, numDevices, unsigned int, flags);
DEFINE_EXPORT_C_REDIRECT_CALL(XGraphInstantiateWithParams, mcError_t, mcGraphInstantiateWithParams,
                              mcGraphExec_t *, pGraphExec, mcGraph_t, graph,
                              mcGraphInstantiateParams *, instantiateParams);
DEFINE_EXPORT_C_REDIRECT_CALL(XEventElapsedTimeWithFlags, mcError_t, mcEventElapsedTimeWithFlags,
                              float *, ms, mcEvent_t, start, mcEvent_t, stop, unsigned int, flag);


// The loader can call dlsym before shim constructors run. Use a statically
// initialized symbol table and caller list rather than containers that require
// dynamic initialization.
struct SymbolEntry
{
    const char *name;
    void *addr;
};

// Select the exported C signature when the SDK also defines C++ overloads.
#define DLSYM_INTERCEPT_ENTRY_AS(signature, symbol) \
    { #symbol, (void *)static_cast<signature>(symbol) }

static const SymbolEntry intercept_symbol_map[] = {
    DLSYM_INTERCEPT_ENTRY(mcGetLastError),
    DLSYM_INTERCEPT_ENTRY(mcPeekAtLastError),
    DLSYM_INTERCEPT_ENTRY(mcModuleUnload),
    DLSYM_INTERCEPT_ENTRY(mcMemPoolDestroy),
    DLSYM_INTERCEPT_ENTRY(mcHostUnregister),
    DLSYM_INTERCEPT_ENTRY(mcDeviceReset),
    DLSYM_INTERCEPT_ENTRY(mcCtxDestroy),
    DLSYM_INTERCEPT_ENTRY_AS(mcError_t (*)(mcEvent_t *), mcEventCreate),
    DLSYM_INTERCEPT_ENTRY(mcEventCreateWithFlags),
    DLSYM_INTERCEPT_ENTRY(mcEventElapsedTime),
    DLSYM_INTERCEPT_ENTRY(mcFreeAsync),
    DLSYM_INTERCEPT_ENTRY_AS(mcError_t (*)(void **, size_t, mcStream_t), mcMallocAsync),
    DLSYM_INTERCEPT_ENTRY_AS(mcError_t (*)(void **, size_t, mcMemPool_t, mcStream_t), mcMallocFromPoolAsync),
    DLSYM_INTERCEPT_ENTRY(mcMemsetD32Async),
    DLSYM_INTERCEPT_ENTRY(mcMemsetD8Async),
    DLSYM_INTERCEPT_ENTRY(mcMemsetD16Async),
    DLSYM_INTERCEPT_ENTRY(mcMemcpy2DAsync),
    DLSYM_INTERCEPT_ENTRY(mcMemcpy3DAsync),
    DLSYM_INTERCEPT_ENTRY(mcMemcpyPeerAsync),
    DLSYM_INTERCEPT_ENTRY(mcStreamBeginCapture),
    DLSYM_INTERCEPT_ENTRY(mcGraphLaunch),
    DLSYM_INTERCEPT_ENTRY(mcLaunchKernel),
    DLSYM_INTERCEPT_ENTRY(mcModuleLaunchKernel),
    DLSYM_INTERCEPT_ENTRY(mcLaunchHostFunc),
    DLSYM_INTERCEPT_ENTRY(mcMemcpyAsync),
    DLSYM_INTERCEPT_ENTRY(mcMemcpy),
    DLSYM_INTERCEPT_ENTRY(mcMemsetAsync),
    DLSYM_INTERCEPT_ENTRY(mcMemset),
    DLSYM_INTERCEPT_ENTRY(mcMemcpyHtoD),
    DLSYM_INTERCEPT_ENTRY(mcMemcpyDtoH),
    DLSYM_INTERCEPT_ENTRY(mcMemcpyDtoD),
    DLSYM_INTERCEPT_ENTRY(mcMemcpy2D),
    DLSYM_INTERCEPT_ENTRY(mcMemcpy2DUnaligned),
    DLSYM_INTERCEPT_ENTRY(mcMemcpy2DToArray),
    DLSYM_INTERCEPT_ENTRY(mcMemcpy3D),
    DLSYM_INTERCEPT_ENTRY(mcMemcpyToArray),
    DLSYM_INTERCEPT_ENTRY_AS(mcError_t (*)(const void *, const void *, size_t, size_t, mcMemcpyKind),
                             mcMemcpyToSymbol),
    DLSYM_INTERCEPT_ENTRY_AS(mcError_t (*)(void *, const void *, size_t, size_t, mcMemcpyKind),
                             mcMemcpyFromSymbol),
    DLSYM_INTERCEPT_ENTRY(mcMemcpyPeer),
    DLSYM_INTERCEPT_ENTRY(mcMemcpyParam2D),
    DLSYM_INTERCEPT_ENTRY(mcMemcpyParam3D),
    DLSYM_INTERCEPT_ENTRY(mcMemsetD8),
    DLSYM_INTERCEPT_ENTRY(mcMemsetD16),
    DLSYM_INTERCEPT_ENTRY(mcMemsetD32),
    DLSYM_INTERCEPT_ENTRY(mcMemset2D),
    DLSYM_INTERCEPT_ENTRY(mcMemset3D),
    DLSYM_INTERCEPT_ENTRY(mcMemsetD2D8),
    DLSYM_INTERCEPT_ENTRY(mcMemsetD2D16),
    DLSYM_INTERCEPT_ENTRY(mcMemsetD2D32),
    DLSYM_INTERCEPT_ENTRY(mcMemcpyPeer_v0),
    DLSYM_INTERCEPT_ENTRY(mcMemcpyAsync_v0),
    DLSYM_INTERCEPT_ENTRY(mcMemcpyPeerAsync_v0),
    DLSYM_INTERCEPT_ENTRY(mcStreamBatchMemOp),
    DLSYM_INTERCEPT_ENTRY_AS(mcError_t (*)(void **, size_t), mcMalloc),
    DLSYM_INTERCEPT_ENTRY(mcFree),
    DLSYM_INTERCEPT_ENTRY(mcStreamCreate),
    DLSYM_INTERCEPT_ENTRY(mcStreamCreateWithFlags),
    DLSYM_INTERCEPT_ENTRY(mcStreamCreateWithPriority),
    DLSYM_INTERCEPT_ENTRY(mcStreamDestroy),
    DLSYM_INTERCEPT_ENTRY(mcStreamQuery),
    DLSYM_INTERCEPT_ENTRY(mcStreamSynchronize),
    DLSYM_INTERCEPT_ENTRY(mcStreamWaitEvent),
    DLSYM_INTERCEPT_ENTRY(mcEventRecord),
    DLSYM_INTERCEPT_ENTRY(mcEventRecordWithFlags),
    DLSYM_INTERCEPT_ENTRY(mcEventQuery),
    DLSYM_INTERCEPT_ENTRY(mcEventSynchronize),
    DLSYM_INTERCEPT_ENTRY(mcEventDestroy),
    DLSYM_INTERCEPT_ENTRY(mcDeviceSynchronize),
    DLSYM_INTERCEPT_ENTRY(mcCtxSynchronize),
    DLSYM_INTERCEPT_ENTRY_AS(mcError_t (*)(void **, size_t, unsigned int), mcMallocHost),
    DLSYM_INTERCEPT_ENTRY_AS(mcError_t (*)(void *), mcFreeHost),
    DLSYM_INTERCEPT_ENTRY(mcStreamGetFlags),
    DLSYM_INTERCEPT_ENTRY(mcStreamGetPriority),
    DLSYM_INTERCEPT_ENTRY(mcStreamGetDevice),
    DLSYM_INTERCEPT_ENTRY(mcStreamGetCtx),
    DLSYM_INTERCEPT_ENTRY(mcStreamIsCapturing),
    DLSYM_INTERCEPT_ENTRY(mcStreamGetCaptureInfo),
    DLSYM_INTERCEPT_ENTRY(mcStreamGetAttribute),
    DLSYM_INTERCEPT_ENTRY(mcStreamGetId),
    DLSYM_INTERCEPT_ENTRY(mcStreamCheckReuseQueue),
    DLSYM_INTERCEPT_ENTRY(mcStreamCheckQueueAddtionalInfo),

    // Entry points beyond the first minimal implementation: rejected on a
    // managed stream, native otherwise.
    DLSYM_INTERCEPT_ENTRY(mcMemAllocAsync),
    DLSYM_INTERCEPT_ENTRY(mcMemAllocFromPoolAsync),
    DLSYM_INTERCEPT_ENTRY(mcMemFreeAsync),
    DLSYM_INTERCEPT_ENTRY(mcMemcpyParam2DAsync),
    DLSYM_INTERCEPT_ENTRY(mcMemcpyParam3DAsync),
    DLSYM_INTERCEPT_ENTRY(mcMemcpyWithStream),
    DLSYM_INTERCEPT_ENTRY(mcMemcpyFromSymbolAsync),
    DLSYM_INTERCEPT_ENTRY(mcMemcpyToSymbolAsync),
    DLSYM_INTERCEPT_ENTRY(mcMemcpyDtoDAsync),
    DLSYM_INTERCEPT_ENTRY(mcMemcpyDtoHAsync),
    DLSYM_INTERCEPT_ENTRY(mcMemcpyHtoDAsync),
    DLSYM_INTERCEPT_ENTRY(mcMemset2DAsync),
    DLSYM_INTERCEPT_ENTRY(mcMemset3DAsync),
    DLSYM_INTERCEPT_ENTRY(mcMemsetD2D8Async),
    DLSYM_INTERCEPT_ENTRY(mcMemsetD2D16Async),
    DLSYM_INTERCEPT_ENTRY(mcMemsetD2D32Async),
    DLSYM_INTERCEPT_ENTRY(mcExtBatchCopyFlagAndWait),
    DLSYM_INTERCEPT_ENTRY(mcExtBatchCopyFlagAndWaitV2),
    DLSYM_INTERCEPT_ENTRY_AS(mcError_t (*)(const void *, dim3, dim3, void **, unsigned int, mcStream_t), mcLaunchCooperativeKernel),
    DLSYM_INTERCEPT_ENTRY(mcGraphUpload),
    DLSYM_INTERCEPT_ENTRY(mcDeviceConfigAsync),
    DLSYM_INTERCEPT_ENTRY(mcMemPrefetchAsync),
    DLSYM_INTERCEPT_ENTRY(mcStreamWaitValue32),
    DLSYM_INTERCEPT_ENTRY(mcStreamWaitValue64),
    DLSYM_INTERCEPT_ENTRY(mcStreamWriteValue32),
    DLSYM_INTERCEPT_ENTRY(mcStreamWriteValue64),
    DLSYM_INTERCEPT_ENTRY(mcStreamBeginCaptureToGraph),
    DLSYM_INTERCEPT_ENTRY(mcStreamEndCapture),
    DLSYM_INTERCEPT_ENTRY(mcStreamUpdateCaptureDependencies),
    DLSYM_INTERCEPT_ENTRY(mcStreamSetAttribute),
    DLSYM_INTERCEPT_ENTRY(mcStreamAttachMemAsync),
    DLSYM_INTERCEPT_ENTRY(mcStreamAddCallback),
    DLSYM_INTERCEPT_ENTRY_AS(mcError_t (*)(void *, dim3, dim3, void **, uint32_t, mcStream_t, mcEvent_t, mcEvent_t, uint32_t), mcExtLaunchKernelGGL),

    // Same set with an individual admission decision per entry point.
    DLSYM_INTERCEPT_ENTRY(mcStreamCopyAttributes),
    DLSYM_INTERCEPT_ENTRY_AS(mcError_t (*)(const mcLaunchConfig_t *, const void *, void **), mcLaunchKernelExC),
    DLSYM_INTERCEPT_ENTRY(mcModuleLaunchKernelEx),
    DLSYM_INTERCEPT_ENTRY(mcLaunchBatchKernels),
    DLSYM_INTERCEPT_ENTRY(mcModuleLaunchBatchKernels),
    DLSYM_INTERCEPT_ENTRY(mcLaunchCooperativeKernelMultiDevice),
    DLSYM_INTERCEPT_ENTRY(mcExtLaunchMultiKernelMultiDevice),
    DLSYM_INTERCEPT_ENTRY(mcGraphInstantiateWithParams),
    DLSYM_INTERCEPT_ENTRY(mcEventElapsedTimeWithFlags),
};

// Bypass interposition for lookups originating in the runtime, shim, or loader.
// Self-iteration if libmcruntime.so or libshimmaca.so is replaced.
// Dlopen re-enter if ld-linux is replaced.
static const char *const intercept_libs[] = {
    "libmcruntime.so",
    "libshimmaca.so",
    "ld-linux",
};

static void *InterceptSymbol(const char *name, void *caller)
{
    Dl_info info;
    if (caller != nullptr && dladdr(caller, &info) != 0 && info.dli_fname != nullptr) {
        for (const char *const lib : intercept_libs) {
            if (strstr(info.dli_fname, lib) != nullptr) {
                XDEBG("dlsym symbol ignored: %s required by %s", name, info.dli_fname);
                return nullptr;
            }
        }
    }

    for (const SymbolEntry &entry : intercept_symbol_map) {
        if (strcmp(entry.name, name) == 0) {
            XDEBG("dlsym symbol replaced: %s -> %p", name, entry.addr);
            return entry.addr;
        }
    }
    return nullptr;
}

#if defined(__linux__) && defined(__x86_64__)
struct DlSymResolution
{
    void *symbol;
    void *forward;
};

// Constant-initialized cache: no static-initialization guard. A blocking guard held
// across GetRealDlSym's loader calls can invert with a thread that already holds the
// loader lock and re-enters dlsym (deadlock). GetRealDlSym is idempotent, so concurrent
// first use may resolve redundantly but never waits on another thread's initializer.
static std::atomic<void *> real_dlsym_cache{nullptr};

extern "C" __attribute__((visibility("hidden"), used, noinline))
DlSymResolution MacaResolveDlSym(void *, const char *name, void *caller) noexcept
{
    if (void *symbol = InterceptSymbol(name, caller)) return {symbol, nullptr};
    void *real = real_dlsym_cache.load(std::memory_order_acquire);
    if (real == nullptr) {
        real = GetRealDlSym();
        real_dlsym_cache.store(real, std::memory_order_release);
    }
    XASSERT(real != nullptr, "missing native dlsym");
    return {nullptr, real};
}

// libc resolves RTLD_NEXT relative to its return address. Forward with the
// original caller's stack, not a C++ call frame or an optimizer-dependent tail call.
asm(
    ".text\n"
    ".globl dlsym\n"
    ".type dlsym, @function\n"
    "dlsym:\n"
    ".cfi_startproc\n"
    "endbr64\n"
    "subq $24, %rsp\n"
    ".cfi_def_cfa_offset 32\n"
    "movq %rdi, 0(%rsp)\n"
    "movq %rsi, 8(%rsp)\n"
    "movq 24(%rsp), %rdx\n"
    "call MacaResolveDlSym\n"
    "movq 0(%rsp), %rdi\n"
    "movq 8(%rsp), %rsi\n"
    "addq $24, %rsp\n"
    ".cfi_def_cfa_offset 8\n"
    "testq %rdx, %rdx\n"
    "jz .Lmaca_dlsym_return\n"
    "jmp *%rdx\n"
    ".Lmaca_dlsym_return:\n"
    "ret\n"
    ".cfi_endproc\n"
    ".size dlsym, .-dlsym\n"
);
#else
EXPORT_C_FUNC void *dlsym(void *handle, const char *name)
{
    if (void *symbol = InterceptSymbol(name, __builtin_return_address(0))) return symbol;
    return RealDlSym(handle, name);
}
#endif
