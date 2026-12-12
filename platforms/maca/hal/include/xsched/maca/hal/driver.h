#pragma once

#include <vector>
#include <string>

#include "xsched/protocol/def.h"
#include "xsched/utils/common.h"
#include "xsched/utils/symbol.h"
#include "xsched/utils/function.h"
#include "maca/mc_runtime_api.h"
// Deprecated entry points (mcMemcpyAsync_v0, mcStreamBatchMemOp, ...) are still exported by
// the runtime and have to be kept away from managed streams.
#include "maca/mc_runtime_api_deprecated.h"

namespace xsched::maca
{

class Driver
{
private:
    // Use the real runtime, not the shim that may shadow its name on the library path.
    DEFINE_GET_SYMBOL_FUNC(GetSymbol, XSCHED_MACA_LIB_ENV_NAME,
                           std::vector<std::string>({"libmcruntime.so"}),
                           std::vector<std::string>({"/opt/maca/lib"}));

public:
    STATIC_CLASS(Driver);

    // Runtime initialization and version
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcInit"), mcError_t, Init, unsigned int, flags);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcRuntimeGetVersion"), mcError_t, RuntimeGetVersion, int *, version);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcDriverGetVersion"), mcError_t, DriverGetVersion, int *, version);

    // Device management
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcGetDevice"), mcError_t, GetDevice, int *, deviceId);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcGetDeviceCount"), mcError_t, GetDeviceCount, int *, count);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcSetDevice"), mcError_t, SetDevice, int, deviceId);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcDeviceGetName"), mcError_t, DeviceGetName, char *, name, int, len, mcDevice_t, device);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcDeviceGetPCIBusId"), mcError_t, DeviceGetPCIBusId, char *, pciBusId, int, len, int, device);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcDeviceGetUuid"), mcError_t, DeviceGetUuid, mcUuid_t *, uuid, mcDevice_t, device);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcDeviceGetAttribute"), mcError_t, DeviceGetAttribute, int *, value, mcDeviceAttribute_t, attr, int, deviceId);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcDeviceSynchronize"), mcError_t, DeviceSynchronize);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcDeviceReset"), mcError_t, DeviceReset);

    // Context management
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcCtxCreate"), mcError_t, CtxCreate, mcCtx_t *, pctx, unsigned int, flags, mcDevice_t, dev);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcCtxDestroy"), mcError_t, CtxDestroy, mcCtx_t, ctx);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcCtxSetCurrent"), mcError_t, CtxSetCurrent, mcCtx_t, ctx);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcCtxGetCurrent"), mcError_t, CtxGetCurrent, mcCtx_t *, pctx);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcCtxGetDevice"), mcError_t, CtxGetDevice, mcDevice_t *, device);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcCtxPushCurrent"), mcError_t, CtxPushCurrent, mcCtx_t, ctx);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcCtxPopCurrent"), mcError_t, CtxPopCurrent, mcCtx_t *, pctx);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcCtxSynchronize"), mcError_t, CtxSynchronize);

    // Streams
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcStreamCreate"), mcError_t, StreamCreate, mcStream_t *, stream);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcStreamCreateWithFlags"), mcError_t, StreamCreateWithFlags, mcStream_t *, stream, unsigned int, flags);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcStreamCreateWithPriority"), mcError_t, StreamCreateWithPriority, mcStream_t *, stream, unsigned int, flags, int, priority);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcStreamDestroy"), mcError_t, StreamDestroy, mcStream_t, stream);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcStreamQuery"), mcError_t, StreamQuery, mcStream_t, stream);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcStreamSynchronize"), mcError_t, StreamSynchronize, mcStream_t, stream);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcStreamWaitEvent"), mcError_t, StreamWaitEvent, mcStream_t, stream, mcEvent_t, event, unsigned int, flags);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcStreamGetFlags"), mcError_t, StreamGetFlags, mcStream_t, stream, unsigned int *, flags);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcStreamGetPriority"), mcError_t, StreamGetPriority, mcStream_t, stream, int *, priority);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcStreamGetDevice"), mcError_t, StreamGetDevice, mcStream_t, stream, mcDevice_t *, device);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcStreamGetCtx"), mcError_t, StreamGetCtx, mcStream_t, stream, mcCtx_t *, ctx);

    // Events
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcEventCreate"), mcError_t, EventCreate, mcEvent_t *, event);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcEventCreateWithFlags"), mcError_t, EventCreateWithFlags, mcEvent_t *, event, unsigned int, flags);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcEventRecord"), mcError_t, EventRecord, mcEvent_t, event, mcStream_t, stream);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcEventRecordWithFlags"), mcError_t, EventRecordWithFlags, mcEvent_t, event, mcStream_t, stream, unsigned int, flags);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcEventQuery"), mcError_t, EventQuery, mcEvent_t, event);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcEventSynchronize"), mcError_t, EventSynchronize, mcEvent_t, event);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcEventDestroy"), mcError_t, EventDestroy, mcEvent_t, event);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcEventElapsedTime"), mcError_t, EventElapsedTime, float *, ms, mcEvent_t, start, mcEvent_t, stop);

    // Command submission
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcLaunchKernel"), mcError_t, LaunchKernel,
                               const void *, function_address, dim3, numBlocks, dim3, dimBlocks,
                               void **, args, size_t, sharedMemBytes, mcStream_t, stream);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcModuleLaunchKernel"), mcError_t, ModuleLaunchKernel,
                               mcFunction_t, f, unsigned int, gridDimX, unsigned int, gridDimY, unsigned int, gridDimZ,
                               unsigned int, blockDimX, unsigned int, blockDimY, unsigned int, blockDimZ,
                               unsigned int, sharedMemBytes, mcStream_t, stream, void **, kernelParams, void **, extra);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcModuleUnload"), mcError_t, ModuleUnload, mcModule_t, module);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemPoolDestroy"), mcError_t, MemPoolDestroy, mcMemPool_t, pool);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcHostUnregister"), mcError_t, HostUnregister, void *, ptr);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcLaunchHostFunc"), mcError_t, LaunchHostFunc, mcStream_t, stream, mcHostFn_t, fn, void *, userData);

    // Memory management
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMalloc"), mcError_t, Malloc, void **, ptr, size_t, bytesize);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcFree"), mcError_t, Free, void *, ptr);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMallocHost"), mcError_t, MallocHost, void **, ptr, size_t, size, unsigned int, flags);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcFreeHost"), mcError_t, FreeHost, void *, ptr);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcPointerGetAttributes"), mcError_t, PointerGetAttributes,
                               mcPointerAttribute_t *, attributes, const void *, ptr);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemcpy"), mcError_t, Memcpy, void *, dst, const void *, src, size_t, count, mcMemcpyKind, kind);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemcpyAsync"), mcError_t, MemcpyAsync, void *, dst, const void *, src, size_t, count, mcMemcpyKind, kind, mcStream_t, stream);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemset"), mcError_t, Memset, void *, dst, int, value, size_t, sizeBytes);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemsetAsync"), mcError_t, MemsetAsync, void *, dst, int, value, size_t, sizeBytes, mcStream_t, stream);

    // Stream-less copies and memsets are forwarded to the runtime unchanged, as in the CUDA
    // and HIP backends: they cannot observe work that XSched still holds in a queue, so they
    // are not converted into commands and no queue is drained for them.
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemcpyHtoD"), mcError_t, MemcpyHtoD,
                               mcDeviceptr_t, dstDevice, const void *, srcHost, size_t, ByteCount);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemcpyDtoH"), mcError_t, MemcpyDtoH,
                               void *, dstHost, mcDeviceptr_t, srcDevice, size_t, ByteCount);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemcpyDtoD"), mcError_t, MemcpyDtoD,
                               mcDeviceptr_t, dstDevice, mcDeviceptr_t, srcDevice, size_t, ByteCount);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemcpy2D"), mcError_t, Memcpy2D,
                               void *, dst, size_t, dpitch, const void *, src, size_t, spitch,
                               size_t, width, size_t, height, mcMemcpyKind, kind);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemcpy2DUnaligned"), mcError_t, Memcpy2DUnaligned,
                               const mc_Memcpy2D *, pCopy);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemcpy2DToArray"), mcError_t, Memcpy2DToArray,
                               mcArray *, dst, size_t, wOffset, size_t, hOffset, const void *, src,
                               size_t, spitch, size_t, width, size_t, height, mcMemcpyKind, kind);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemcpy3D"), mcError_t, Memcpy3D,
                               const mcMemcpy3DParms *, pCopy);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemcpyToArray"), mcError_t, MemcpyToArray,
                               mcArray *, dst, size_t, wOffset, size_t, hOffset, const void *, src,
                               size_t, count, mcMemcpyKind, kind);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemcpyToSymbol"), mcError_t, MemcpyToSymbol,
                               const void *, symbol, const void *, src, size_t, sizeBytes,
                               size_t, offset, mcMemcpyKind, kind);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemcpyFromSymbol"), mcError_t, MemcpyFromSymbol,
                               void *, dst, const void *, symbol, size_t, sizeBytes,
                               size_t, offset, mcMemcpyKind, kind);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemcpyPeer"), mcError_t, MemcpyPeer,
                               void *, dst, int, dstDevice, const void *, src, int, srcDevice,
                               size_t, sizeBytes);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemcpyParam2D"), mcError_t, MemcpyParam2D,
                               const mc_Memcpy2D *, pCopy);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemcpyParam3D"), mcError_t, MemcpyParam3D,
                               const mc_Memcpy3D *, pCopy);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemsetD8"), mcError_t, MemsetD8,
                               mcDeviceptr_t, dstDevice, unsigned char, mValue, size_t, mSize);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemsetD16"), mcError_t, MemsetD16,
                               mcDeviceptr_t, dstDevice, unsigned short, mValue, size_t, mSize);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemsetD32"), mcError_t, MemsetD32,
                               mcDeviceptr_t, dstDevice, unsigned int, mValue, size_t, mSize);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemset2D"), mcError_t, Memset2D,
                               void *, dst, size_t, pitch, int, value, size_t, width, size_t, height);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemset3D"), mcError_t, Memset3D,
                               struct mcPitchedPtr, pitchedDevPtr, int, value,
                               struct mcExtent, extent);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemsetD2D8"), mcError_t, MemsetD2D8,
                               mcDeviceptr_t, dstDevice, size_t, dstPitch, unsigned char, mValue,
                               size_t, mWidth, size_t, mHeight);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemsetD2D16"), mcError_t, MemsetD2D16,
                               mcDeviceptr_t, dstDevice, size_t, dstPitch, unsigned short, mValue,
                               size_t, mWidth, size_t, mHeight);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemsetD2D32"), mcError_t, MemsetD2D32,
                               mcDeviceptr_t, dstDevice, size_t, dstPitch, unsigned int, mValue,
                               size_t, mWidth, size_t, mHeight);
    // Deprecated context-based peer copy; synchronous, so it follows the same policy.
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemcpyPeer_v0"), mcError_t, MemcpyPeer_v0,
                               mcDeviceptr_t, dstDevice, mcCtx_t, dstContext,
                               mcDeviceptr_t, srcDevice, mcCtx_t, srcContext, size_t, byteCount);
    // Deprecated stream-based entry points: rejected on a managed stream instead of
    // bypassing the XQueue, forwarded as usual on any other stream.
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemcpyAsync_v0"), mcError_t, MemcpyAsync_v0,
                               mcDeviceptr_t, dst, mcDeviceptr_t, src, size_t, byteCount,
                               mcStream_t, hStream);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemcpyPeerAsync_v0"), mcError_t, MemcpyPeerAsync_v0,
                               mcDeviceptr_t, dstDevice, mcCtx_t, dstContext,
                               mcDeviceptr_t, srcDevice, mcCtx_t, srcContext, size_t, byteCount,
                               mcStream_t, hStream);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcStreamBatchMemOp"), mcError_t, StreamBatchMemOp,
                               mcStream_t, stream, unsigned int, count,
                               mcStreamBatchMemOpParams *, paramArray, unsigned int, flags);

    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcFreeAsync"), mcError_t, FreeAsync, void *, ptr, mcStream_t, stream);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMallocAsync"), mcError_t, MallocAsync, void **, ptr, size_t, size, mcStream_t, stream);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMallocFromPoolAsync"), mcError_t, MallocFromPoolAsync,
                               void **, ptr, size_t, size, mcMemPool_t, pool, mcStream_t, stream);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemsetD32Async"), mcError_t, MemsetD32Async,
                               mcDeviceptr_t, dst, unsigned int, value, size_t, count, mcStream_t, stream);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemsetD8Async"), mcError_t, MemsetD8Async,
                               mcDeviceptr_t, dst, unsigned char, value, size_t, count, mcStream_t, stream);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemsetD16Async"), mcError_t, MemsetD16Async,
                               mcDeviceptr_t, dst, unsigned short, value, size_t, count, mcStream_t, stream);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemcpy2DAsync"), mcError_t, Memcpy2DAsync,
                               void *, dst, size_t, dpitch, const void *, src, size_t, spitch,
                               size_t, width, size_t, height, mcMemcpyKind, kind, mcStream_t, stream);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemcpy3DAsync"), mcError_t, Memcpy3DAsync,
                               const mcMemcpy3DParms *, params, mcStream_t, stream);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemcpyPeerAsync"), mcError_t, MemcpyPeerAsync,
                               void *, dst, int, dst_device, const void *, src, int, src_device,
                               size_t, size, mcStream_t, stream);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcStreamBeginCapture"), mcError_t, StreamBeginCapture,
                               mcStream_t, stream, mcStreamCaptureMode, mode);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcGraphLaunch"), mcError_t, GraphLaunch,
                               mcGraphExec_t, graph, mcStream_t, stream);

    // Stream-ordered entry points handled outside the first minimal set.
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemAllocAsync"), mcError_t, MemAllocAsync,
                               mcDeviceptr_t *, dptr, size_t, bytesize, mcStream_t, hStream);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemAllocFromPoolAsync"), mcError_t, MemAllocFromPoolAsync,
                               mcDeviceptr_t *, dptr, size_t, bytesize, mcMemPool_t, pool, mcStream_t, hStream);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemFreeAsync"), mcError_t, MemFreeAsync,
                               mcDeviceptr_t, dptr, mcStream_t, hStream);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemcpyParam2DAsync"), mcError_t, MemcpyParam2DAsync,
                               const mc_Memcpy2D *, pCopy, mcStream_t, stream);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemcpyParam3DAsync"), mcError_t, MemcpyParam3DAsync,
                               const mc_Memcpy3D *, pCopy, mcStream_t, hStream);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemcpyWithStream"), mcError_t, MemcpyWithStream,
                               void *, dst, const void *, src, size_t, sizeBytes, mcMemcpyKind, kind, mcStream_t, stream);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemcpyFromSymbolAsync"), mcError_t, MemcpyFromSymbolAsync,
                               void *, dst, const void *, symbol, size_t, sizeBytes, size_t, offset,
                               mcMemcpyKind, kind, mcStream_t, stream);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemcpyToSymbolAsync"), mcError_t, MemcpyToSymbolAsync,
                               const void *, symbol, const void *, src, size_t, sizeBytes, size_t, offset,
                               mcMemcpyKind, kind, mcStream_t, stream);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemcpyDtoDAsync"), mcError_t, MemcpyDtoDAsync,
                               mcDeviceptr_t, dstDevice, mcDeviceptr_t, srcDevice, size_t, ByteCount, mcStream_t, hStream);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemcpyDtoHAsync"), mcError_t, MemcpyDtoHAsync,
                               void *, dstHost, mcDeviceptr_t, srcDevice, size_t, ByteCount, mcStream_t, hStream);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemcpyHtoDAsync"), mcError_t, MemcpyHtoDAsync,
                               mcDeviceptr_t, dstDevice, const void *, srcHost, size_t, ByteCount, mcStream_t, hStream);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemset2DAsync"), mcError_t, Memset2DAsync,
                               void *, dst, size_t, pitch, int, value, size_t, width, size_t, height, mcStream_t, stream);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemset3DAsync"), mcError_t, Memset3DAsync,
                               struct mcPitchedPtr, pitchedDevPtr, int, value, struct mcExtent, extent, mcStream_t, stream);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemsetD2D8Async"), mcError_t, MemsetD2D8Async,
                               mcDeviceptr_t, dstDevice, size_t, dstPitch, unsigned char, mValue,
                               size_t, mWidth, size_t, mHeight, mcStream_t, hStream);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemsetD2D16Async"), mcError_t, MemsetD2D16Async,
                               mcDeviceptr_t, dstDevice, size_t, dstPitch, unsigned short, mValue,
                               size_t, mWidth, size_t, mHeight, mcStream_t, hStream);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemsetD2D32Async"), mcError_t, MemsetD2D32Async,
                               mcDeviceptr_t, dstDevice, size_t, dstPitch, unsigned int, mValue,
                               size_t, mWidth, size_t, mHeight, mcStream_t, hStream);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcExtBatchCopyFlagAndWait"), mcError_t, ExtBatchCopyFlagAndWait,
                               mcCopyFlag_t *, copyBatch, size_t, cpBatchSize, mcWait_t *, waitBatch,
                               size_t, waitBatchSize, mcStream_t, stream);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcExtBatchCopyFlagAndWaitV2"), mcError_t, ExtBatchCopyFlagAndWaitV2,
                               mcCopyFlag_t *, copyBatch, size_t, cpBatchSize, mcWait_t *, waitBatch,
                               size_t, waitBatchSize, mcStream_t, stream);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcMemPrefetchAsync"), mcError_t, MemPrefetchAsync,
                               const void *, dev_ptr, size_t, count, int, device, mcStream_t, stream);

    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcLaunchCooperativeKernel"), mcError_t, LaunchCooperativeKernel,
                               const void *, f, dim3, gridDim, dim3, blockDim, void **, kernelParams,
                               unsigned int, sharedMemBytes, mcStream_t, stream);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcExtLaunchKernelGGL"), mcError_t, ExtLaunchKernelGGL,
                               void *, kernel, dim3, numBlocks, dim3, dimBlocks, void **, args,
                               uint32_t, sharedMemBytes, mcStream_t, stream,
                               mcEvent_t, startEvent, mcEvent_t, stopEvent, uint32_t, flags);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcLaunchKernelExC"), mcError_t, LaunchKernelExC,
                               const mcLaunchConfig_t *, config, const void *, func, void **, args);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcModuleLaunchKernelEx"), mcError_t, ModuleLaunchKernelEx,
                               const mcLaunchConfigExtension *, config, mcFunction_t, f,
                               void **, kernelParams, void **, extra);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcLaunchBatchKernels"), mcError_t, LaunchBatchKernels,
                               const mcLaunchParams *, launchParamsList, unsigned int, numKernels);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcModuleLaunchBatchKernels"), mcError_t, ModuleLaunchBatchKernels,
                               const mcModuleLaunchKernelParams *, launchParamsList, unsigned int, numKernels);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcLaunchCooperativeKernelMultiDevice"), mcError_t, LaunchCooperativeKernelMultiDevice,
                               mcLaunchParams *, launchParamsList, int, numDevices, unsigned int, flags);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcExtLaunchMultiKernelMultiDevice"), mcError_t, ExtLaunchMultiKernelMultiDevice,
                               mcLaunchParams *, launchParamsList, int, numDevices, unsigned int, flags);

    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcStreamWaitValue32"), mcError_t, StreamWaitValue32,
                               mcStream_t, stream, void *, ptr, uint32_t, value, unsigned int, flags);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcStreamWaitValue64"), mcError_t, StreamWaitValue64,
                               mcStream_t, stream, void *, ptr, uint64_t, value, unsigned int, flags);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcStreamWriteValue32"), mcError_t, StreamWriteValue32,
                               mcStream_t, stream, void *, ptr, uint32_t, value, unsigned int, flags);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcStreamWriteValue64"), mcError_t, StreamWriteValue64,
                               mcStream_t, stream, void *, ptr, uint64_t, value, unsigned int, flags);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcStreamBeginCaptureToGraph"), mcError_t, StreamBeginCaptureToGraph,
                               mcStream_t, stream, mcGraph_t, graph, const mcGraphNode_t *, dependencies,
                               const mcGraphEdgeData *, dependencyData, size_t, numDependencies,
                               mcStreamCaptureMode, mode);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcStreamEndCapture"), mcError_t, StreamEndCapture,
                               mcStream_t, stream, mcGraph_t *, pGraph);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcStreamUpdateCaptureDependencies"), mcError_t, StreamUpdateCaptureDependencies,
                               mcStream_t, stream, mcGraphNode_t *, dependencies, size_t, numDependencies,
                               unsigned int, flags);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcStreamSetAttribute"), mcError_t, StreamSetAttribute,
                               mcStream_t, hStream, mcStreamAttrID, attr, const mcStreamAttrValue *, value);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcStreamGetAttribute"), mcError_t, StreamGetAttribute,
                               mcStream_t, hStream, mcStreamAttrID, attr, mcStreamAttrValue *, value_out);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcStreamCopyAttributes"), mcError_t, StreamCopyAttributes,
                               mcStream_t, dst, mcStream_t, src);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcStreamGetId"), mcError_t, StreamGetId,
                               mcStream_t, hStream, unsigned long long *, streamId);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcStreamIsCapturing"), mcError_t, StreamIsCapturing,
                               mcStream_t, stream, mcStreamCaptureStatus *, pCaptureStatus);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcStreamGetCaptureInfo"), mcError_t, StreamGetCaptureInfo,
                               mcStream_t, stream, mcStreamCaptureStatus *, captureStatus_out,
                               unsigned long long *, id_out, mcGraph_t *, graph_out,
                               const mcGraphNode_t **, dependencies_out, size_t *, numDependencies_out);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcStreamCheckReuseQueue"), mcError_t, StreamCheckReuseQueue,
                               const mcStream_t *, streams, size_t, numStreams, bool *, isReuse);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcStreamCheckQueueAddtionalInfo"), mcError_t, StreamCheckQueueAddtionalInfo,
                               mcStream_t, stream, uint64_t *, info);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcStreamAttachMemAsync"), mcError_t, StreamAttachMemAsync,
                               mcStream_t, stream, void *, devPtr, size_t, length, unsigned int, flags);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcStreamAddCallback"), mcError_t, StreamAddCallback,
                               mcStream_t, stream, mcStreamCallback_t, callback, void *, userData, unsigned int, flags);

    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcDeviceConfigAsync"), mcError_t, DeviceConfigAsync,
                               enum mcDeviceConfig_t, config, void *, value, mcStream_t, stream);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcGraphUpload"), mcError_t, GraphUpload,
                               mcGraphExec_t, graphExec, mcStream_t, stream);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcGraphInstantiateWithParams"), mcError_t, GraphInstantiateWithParams,
                               mcGraphExec_t *, pGraphExec, mcGraph_t, graph,
                               mcGraphInstantiateParams *, instantiateParams);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcEventElapsedTimeWithFlags"), mcError_t, EventElapsedTimeWithFlags,
                               float *, ms, mcEvent_t, start, mcEvent_t, stop, unsigned int, flag);

    // Compiler offload registration. Resolve through the same runtime lookup as every
    // other entry point so registration and launch always target the same real library.
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("__mcRegisterFatBinary"), void **, RegisterFatBinary,
                               const void *, wrapper);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("__mcRegisterFunction"), void, RegisterFunction,
                               void **, module, const void *, host, char *, device_function,
                               const char *, name, unsigned int, limit, uint3 *, tid, uint3 *, bid,
                               dim3 *, block, dim3 *, grid, int *, warp);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("__mcUnregisterFatBinary"), void, UnregisterFatBinary,
                               void **, module);

    // Native last-error state is thread-local.
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcGetLastError"), mcError_t, GetLastError);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcPeekAtLastError"), mcError_t, PeekAtLastError);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcGetErrorString"), const char *, GetErrorString, mcError_t, error);
    DEFINE_STATIC_ADDRESS_CALL(GetSymbol("mcGetErrorName"), const char *, GetErrorName, mcError_t, error);
};

} // namespace xsched::maca
