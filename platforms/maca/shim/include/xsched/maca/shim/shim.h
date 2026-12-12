#pragma once

#include <memory>

#include "xsched/preempt/hal/hw_queue.h"
#include "xsched/preempt/xqueue/xqueue.h"
#include "xsched/maca/hal/handle.h"
#include "xsched/maca/hal/driver.h"
#include "xsched/maca/hal/maca_command.h"

namespace xsched::maca
{

// Drain managed MACA queues without preventing concurrent submissions.
mcError_t MacaSyncAllXQueues();
mcError_t MacaSyncBlockingXQueues();

// Publish an error the shim decided on itself into the calling thread's native
// last-error state, so a following mcPeekAtLastError/mcGetLastError reports what this
// call returned. Native errors already carry their own state, and NotReady is normal
// polling rather than a completed failure, so both are returned unchanged.
mcError_t MacaRecordCallerError(mcError_t result);

bool IsLegacyStream(mcStream_t stream);
bool IsManagedStream(mcStream_t stream);

// The X wrappers are defined in shim.cpp. Both macros take the stream as the
// last parameter; the leading form is for entry points that take it first.

// Managed streams submit the call through a HwCommand; other streams call the runtime.
#define MACA_SHIM_FUNC(name, cmd, ...)                                            \
mcError_t X##name(FOR_EACH_PAIR_COMMA(DECLARE_PARAM, __VA_ARGS__), mcStream_t stream) \
{                                                                                 \
    if (IsLegacyStream(stream)) {                                                 \
        mcError_t ret = MacaSyncBlockingXQueues();                                \
        if (ret != mcSuccess) return ret;                                         \
        return Driver::name(FOR_EACH_PAIR_COMMA(DECLARE_ARG, __VA_ARGS__), stream); \
    }                                                                             \
    auto xq = preempt::HwQueueManager::GetXQueue(GetHwQueueHandle(stream));       \
    if (xq == nullptr) {                                                          \
        return Driver::name(FOR_EACH_PAIR_COMMA(DECLARE_ARG, __VA_ARGS__), stream); \
    }                                                                             \
    auto hw_cmd = std::make_shared<cmd>(FOR_EACH_PAIR_COMMA(DECLARE_ARG, __VA_ARGS__)); \
    xq->Submit(hw_cmd);                                                           \
    return mcSuccess;                                                             \
}

// Managed streams reject the call; other streams call the runtime.
#define MACA_UNSUPPORTED_ASYNC(name, ...)                                         \
mcError_t X##name(FOR_EACH_PAIR_COMMA(DECLARE_PARAM, __VA_ARGS__), mcStream_t stream) \
{                                                                                 \
    if (IsManagedStream(stream)) {                                                \
        XWARN("mc" #name " is not supported on a managed MACA stream");           \
        return MacaRecordCallerError(mcErrorNotSupported);                        \
    }                                                                             \
    if (IsLegacyStream(stream)) {                                                 \
        mcError_t ret = MacaSyncBlockingXQueues();                                \
        if (ret != mcSuccess) return ret;                                         \
    }                                                                             \
    return Driver::name(FOR_EACH_PAIR_COMMA(DECLARE_ARG, __VA_ARGS__), stream);   \
}

// Same policy for entry points whose stream is the first parameter.
#define MACA_UNSUPPORTED_ASYNC_LEADING(name, stream, ...)                         \
mcError_t X##name(FOR_EACH_PAIR_COMMA(DECLARE_PARAM, __VA_ARGS__))                \
{                                                                                 \
    if (IsManagedStream(stream)) {                                                \
        XWARN("mc" #name " is not supported on a managed MACA stream");           \
        return MacaRecordCallerError(mcErrorNotSupported);                        \
    }                                                                             \
    if (IsLegacyStream(stream)) {                                                 \
        mcError_t ret = MacaSyncBlockingXQueues();                                \
        if (ret != mcSuccess) return ret;                                         \
    }                                                                             \
    return Driver::name(FOR_EACH_PAIR_COMMA(DECLARE_ARG, __VA_ARGS__));           \
}

////////////////////////////// kernel related ////////////////////////////////
mcError_t XLaunchKernel(const void *f, dim3 numBlocks, dim3 dimBlocks, void **args,
                        size_t sharedMemBytes, mcStream_t stream);
mcError_t XModuleLaunchKernel(mcFunction_t f, unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                              unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                              unsigned int sharedMemBytes, mcStream_t stream,
                              void **kernel_params, void **extra_params);
mcError_t XLaunchHostFunc(mcStream_t stream, mcHostFn_t fn, void *userData);

////////////////////////////// memory related ////////////////////////////////
mcError_t XMemcpyAsync(void *dst, const void *src, size_t count,
                       mcMemcpyKind kind, mcStream_t stream);
// Deprecated stream-based entry points are rejected on managed streams.
mcError_t XMemcpyAsync_v0(mcDeviceptr_t dst, mcDeviceptr_t src, size_t byteCount,
                          mcStream_t hStream);
mcError_t XMemcpyPeerAsync_v0(mcDeviceptr_t dstDevice, mcCtx_t dstContext,
                              mcDeviceptr_t srcDevice, mcCtx_t srcContext, size_t byteCount,
                              mcStream_t hStream);
mcError_t XStreamBatchMemOp(mcStream_t stream, unsigned int count,
                            mcStreamBatchMemOpParams *paramArray, unsigned int flags);
mcError_t XMalloc(void **ptr, size_t size);
mcError_t XFree(void *ptr);
mcError_t XFreeHost(void *ptr);
mcError_t XHostUnregister(void *ptr);
mcError_t XModuleUnload(mcModule_t module);
mcError_t XMemPoolDestroy(mcMemPool_t pool);
mcError_t XMallocAsync(void **ptr, size_t size, mcStream_t stream);
mcError_t XMallocFromPoolAsync(void **ptr, size_t size, mcMemPool_t pool, mcStream_t stream);

mcError_t XMemsetAsync(void *dst, int value, size_t size_bytes, mcStream_t stream);
mcError_t XMemsetD32Async(mcDeviceptr_t dst, unsigned int value, size_t count, mcStream_t stream);
mcError_t XFreeAsync(void *ptr, mcStream_t stream);
mcError_t XMemsetD8Async(mcDeviceptr_t dst, unsigned char value, size_t count, mcStream_t stream);
mcError_t XMemsetD16Async(mcDeviceptr_t dst, unsigned short value, size_t count, mcStream_t stream);
mcError_t XMemcpy2DAsync(void *dst, size_t dpitch, const void *src, size_t spitch,
                         size_t width, size_t height, mcMemcpyKind kind, mcStream_t stream);
mcError_t XMemcpy3DAsync(const mcMemcpy3DParms *params, mcStream_t stream);
mcError_t XMemcpyPeerAsync(void *dst, int dst_device, const void *src, int src_device,
                           size_t size, mcStream_t stream);

////////////////////////////// event related ////////////////////////////////
mcError_t XEventCreate(mcEvent_t *event);
mcError_t XEventCreateWithFlags(mcEvent_t *event, unsigned int flags);
mcError_t XEventElapsedTime(float *ms, mcEvent_t start, mcEvent_t stop);
mcError_t XEventQuery(mcEvent_t event);
mcError_t XEventRecord(mcEvent_t event, mcStream_t stream);
mcError_t XEventRecordWithFlags(mcEvent_t event, mcStream_t stream, unsigned int flags);
mcError_t XEventSynchronize(mcEvent_t event);
mcError_t XStreamWaitEvent(mcStream_t stream, mcEvent_t event, unsigned int flags);
mcError_t XEventDestroy(mcEvent_t event);

////////////////////////////// stream related ////////////////////////////////
mcError_t XStreamSynchronize(mcStream_t stream);
mcError_t XStreamQuery(mcStream_t stream);

mcError_t XStreamCreate(mcStream_t *stream);
mcError_t XStreamCreateWithFlags(mcStream_t *stream, unsigned int flags);
mcError_t XStreamCreateWithPriority(mcStream_t *stream, unsigned int flags, int priority);
mcError_t XStreamDestroy(mcStream_t stream);

////////////////////////////// device/context related ////////////////////////
mcError_t XStreamBeginCapture(mcStream_t stream, mcStreamCaptureMode mode);
mcError_t XGraphLaunch(mcGraphExec_t graph, mcStream_t stream);
mcError_t XCtxDestroy(mcCtx_t context);
mcError_t XDeviceReset();
mcError_t XGetLastError();
mcError_t XPeekAtLastError();
mcError_t XCtxSynchronize();
mcError_t XDeviceSynchronize();

////////////////////////////// rejected on managed streams ////////////////////
mcError_t XMemAllocAsync(mcDeviceptr_t *dptr, size_t bytesize, mcStream_t hStream);
mcError_t XMemAllocFromPoolAsync(mcDeviceptr_t *dptr, size_t bytesize,
                                 mcMemPool_t pool, mcStream_t hStream);
mcError_t XMemFreeAsync(mcDeviceptr_t dptr, mcStream_t hStream);
mcError_t XMemcpyParam2DAsync(const mc_Memcpy2D *pCopy, mcStream_t stream);
mcError_t XMemcpyParam3DAsync(const mc_Memcpy3D *pCopy, mcStream_t hStream);
mcError_t XMemcpyWithStream(void *dst, const void *src, size_t sizeBytes,
                            mcMemcpyKind kind, mcStream_t stream);
mcError_t XMemcpyFromSymbolAsync(void *dst, const void *symbol, size_t sizeBytes,
                                 size_t offset, mcMemcpyKind kind, mcStream_t stream);
mcError_t XMemcpyToSymbolAsync(const void *symbol, const void *src, size_t sizeBytes,
                               size_t offset, mcMemcpyKind kind, mcStream_t stream);
mcError_t XMemcpyDtoDAsync(mcDeviceptr_t dstDevice, mcDeviceptr_t srcDevice,
                           size_t ByteCount, mcStream_t hStream);
mcError_t XMemcpyDtoHAsync(void *dstHost, mcDeviceptr_t srcDevice,
                           size_t ByteCount, mcStream_t hStream);
mcError_t XMemcpyHtoDAsync(mcDeviceptr_t dstDevice, const void *srcHost,
                           size_t ByteCount, mcStream_t hStream);
mcError_t XMemset2DAsync(void *dst, size_t pitch, int value, size_t width,
                         size_t height, mcStream_t stream);
mcError_t XMemset3DAsync(struct mcPitchedPtr pitchedDevPtr, int value,
                         struct mcExtent extent, mcStream_t stream);
mcError_t XMemsetD2D8Async(mcDeviceptr_t dstDevice, size_t dstPitch, unsigned char mValue,
                           size_t mWidth, size_t mHeight, mcStream_t hStream);
mcError_t XMemsetD2D16Async(mcDeviceptr_t dstDevice, size_t dstPitch, unsigned short mValue,
                            size_t mWidth, size_t mHeight, mcStream_t hStream);
mcError_t XMemsetD2D32Async(mcDeviceptr_t dstDevice, size_t dstPitch, unsigned int mValue,
                            size_t mWidth, size_t mHeight, mcStream_t hStream);
mcError_t XExtBatchCopyFlagAndWait(mcCopyFlag_t *copyBatch, size_t cpBatchSize,
                                   mcWait_t *waitBatch, size_t waitBatchSize, mcStream_t stream);
mcError_t XExtBatchCopyFlagAndWaitV2(mcCopyFlag_t *copyBatch, size_t cpBatchSize,
                                     mcWait_t *waitBatch, size_t waitBatchSize, mcStream_t stream);
mcError_t XLaunchCooperativeKernel(const void *f, dim3 gridDim, dim3 blockDim,
                                   void **kernelParams, unsigned int sharedMemBytes,
                                   mcStream_t stream);
mcError_t XGraphUpload(mcGraphExec_t graphExec, mcStream_t stream);
mcError_t XDeviceConfigAsync(enum mcDeviceConfig_t config, void *value, mcStream_t stream);
mcError_t XMemPrefetchAsync(const void *dev_ptr, size_t count, int device, mcStream_t stream);

mcError_t XStreamWaitValue32(mcStream_t stream, void *ptr, uint32_t value, unsigned int flags);
mcError_t XStreamWaitValue64(mcStream_t stream, void *ptr, uint64_t value, unsigned int flags);
mcError_t XStreamWriteValue32(mcStream_t stream, void *ptr, uint32_t value, unsigned int flags);
mcError_t XStreamWriteValue64(mcStream_t stream, void *ptr, uint64_t value, unsigned int flags);
mcError_t XStreamBeginCaptureToGraph(mcStream_t stream, mcGraph_t graph,
                                     const mcGraphNode_t *dependencies,
                                     const mcGraphEdgeData *dependencyData,
                                     size_t numDependencies, mcStreamCaptureMode mode);
mcError_t XStreamEndCapture(mcStream_t stream, mcGraph_t *pGraph);
mcError_t XStreamUpdateCaptureDependencies(mcStream_t stream, mcGraphNode_t *dependencies,
                                           size_t numDependencies, unsigned int flags);
mcError_t XStreamSetAttribute(mcStream_t hStream, mcStreamAttrID attr,
                              const mcStreamAttrValue *value);
mcError_t XStreamAttachMemAsync(mcStream_t stream, void *devPtr, size_t length, unsigned int flags);
mcError_t XStreamAddCallback(mcStream_t stream, mcStreamCallback_t callback,
                             void *userData, unsigned int flags);

mcError_t XExtLaunchKernelGGL(void *kernel, dim3 numBlocks, dim3 dimBlocks, void **args,
                              uint32_t sharedMemBytes, mcStream_t stream,
                              mcEvent_t startEvent, mcEvent_t stopEvent, uint32_t flags);

////////////////////////////// special signatures ////////////////////////////
mcError_t XStreamCopyAttributes(mcStream_t dst, mcStream_t src);
mcError_t XLaunchKernelExC(const mcLaunchConfig_t *config, const void *func, void **args);
mcError_t XModuleLaunchKernelEx(const mcLaunchConfigExtension *config, mcFunction_t f,
                                void **kernelParams, void **extra);
mcError_t XLaunchBatchKernels(const mcLaunchParams *launchParamsList, unsigned int numKernels);
mcError_t XModuleLaunchBatchKernels(const mcModuleLaunchKernelParams *launchParamsList,
                                    unsigned int numKernels);
mcError_t XLaunchCooperativeKernelMultiDevice(mcLaunchParams *launchParamsList, int numDevices,
                                              unsigned int flags);
mcError_t XExtLaunchMultiKernelMultiDevice(mcLaunchParams *launchParamsList, int numDevices,
                                           unsigned int flags);
mcError_t XGraphInstantiateWithParams(mcGraphExec_t *pGraphExec, mcGraph_t graph,
                                      mcGraphInstantiateParams *instantiateParams);
mcError_t XEventElapsedTimeWithFlags(float *ms, mcEvent_t start, mcEvent_t stop, unsigned int flag);

} // namespace xsched::maca
