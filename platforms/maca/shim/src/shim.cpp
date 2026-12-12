#include <list>
#include <mutex>
#include <memory>
#include <vector>
#include <cstring>
#include <cstdint>
#include <exception>

#include "xsched/utils/map.h"
#include "xsched/utils/xassert.h"
#include "xsched/maca/shim/shim.h"
#include "xsched/maca/hal.h"
#include "xsched/maca/hal/handle.h"
#include "xsched/maca/hal/maca_queue.h"
#include "xsched/maca/hal/maca_command.h"
#include "xsched/preempt/xqueue/xqueue.h"

using namespace xsched::preempt;

namespace xsched::maca
{

// Latest record is the query target; waits retain their own completed generation.
// Applications must serialize re-record/destroy of one event, as with native resource teardown.
static xsched::utils::ObjectMap<mcEvent_t, std::shared_ptr<MacaEventRecordCommand>> g_events;
static std::mutex g_resource_mutex;
static std::unordered_map<mcEvent_t, std::shared_ptr<MacaEventResource>> g_resources;
static std::list<std::weak_ptr<MacaEventResource>> g_event_lifetimes;
static thread_local mcError_t g_caller_error = mcSuccess;

mcError_t MacaRecordCallerError(mcError_t result)
{
    if (result == mcSuccess || result == mcErrorNotReady) return result;
    // Drop the caller's stale native error: this failure is the newer one.
    Driver::GetLastError();
    g_caller_error = result;
    return result;
}

mcError_t XPeekAtLastError()
{
    auto native = Driver::PeekAtLastError();
    return native != mcSuccess ? native : g_caller_error;
}

mcError_t XGetLastError()
{
    auto native = Driver::GetLastError();
    auto result = native != mcSuccess ? native : g_caller_error;
    g_caller_error = mcSuccess;
    return result;
}

static std::shared_ptr<MacaEventResource> EventResource(mcEvent_t event)
{
    std::lock_guard<std::mutex> lock(g_resource_mutex);
    auto &resource = g_resources[event];
    if (!resource) {
        resource = std::make_shared<MacaEventResource>(event);
        g_event_lifetimes.remove_if([](const auto &entry) { return entry.expired(); });
        g_event_lifetimes.push_back(resource);
    }
    return resource;
}

static mcError_t SyncMacaQueues(int device, bool blocking_only)
{
    std::list<std::shared_ptr<XQueueWaitAllCommand>> waits;
    // Hold the stream state instead of the raw handle: another thread may call
    // mcStreamDestroy before the native synchronize below, and the handle has to stay
    // valid until this pass is done with it.
    std::vector<std::shared_ptr<MacaStreamState>> streams;
    XResult result = XQueueManager::ForEach([&](auto xqueue) {
        auto queue = std::dynamic_pointer_cast<MacaQueue>(xqueue->GetHwQueue());
        if (!queue || (device >= 0 && queue->GetDeviceOrdinal() != device)
            || (blocking_only && (queue->GetStreamFlags() & mcStreamNonBlocking))) {
            return kXSchedSuccess;
        }
        auto wait = xqueue->SubmitWaitAll();
        if (!wait) return kXSchedErrorUnknown;
        waits.push_back(wait);
        streams.push_back(queue->StreamState());
        return kXSchedSuccess;
    });
    if (result != kXSchedSuccess) return MacaRecordCallerError(mcErrorUnknown);
    for (auto &wait : waits) wait->Wait();
    for (auto &state : streams) {
        mcError_t ret = Driver::StreamSynchronize(state->stream);
        if (ret != mcSuccess) return ret;
    }
    return mcSuccess;
}

static mcError_t SyncCurrentDevice()
{
    int device = 0;
    mcError_t ret = Driver::GetDevice(&device);
    return ret == mcSuccess ? SyncMacaQueues(device, false) : ret;
}

mcError_t MacaSyncAllXQueues()
{
    return SyncMacaQueues(-1, false);
}

mcError_t MacaSyncBlockingXQueues()
{
    int device = 0;
    mcError_t ret = Driver::GetDevice(&device);
    if (ret != mcSuccess) return ret;

    return SyncMacaQueues(device, true);
}

bool IsLegacyStream(mcStream_t stream)
{
    return stream == nullptr || stream == mcStreamAllThreads;
}

bool IsManagedStream(mcStream_t stream)
{
    return HwQueueManager::GetXQueue(GetHwQueueHandle(stream)) != nullptr;
}

//////////////////////////////// kernel related ////////////////////////////////

mcError_t XLaunchKernel(const void *f, dim3 numBlocks, dim3 dimBlocks, void **args,
                        size_t sharedMemBytes, mcStream_t stream)
{
    // MACA's legacy stream is shared across contexts on the current device.
    if (IsLegacyStream(stream)) {
        mcError_t ret = MacaSyncBlockingXQueues();
        if (ret != mcSuccess) return ret;
        return Driver::LaunchKernel(f, numBlocks, dimBlocks, args, sharedMemBytes, stream);
    }

    auto xqueue = HwQueueManager::GetXQueue(GetHwQueueHandle(stream));
    if (xqueue == nullptr) {
        return Driver::LaunchKernel(f, numBlocks, dimBlocks, args, sharedMemBytes, stream);
    }

    // Unknown layouts retain blocking submission to protect borrowed stack arguments.
    auto kernel = std::make_shared<MacaKernelLaunchCommand>(f, numBlocks, dimBlocks,
                                                            args, sharedMemBytes);
    xqueue->Submit(kernel);
    return mcSuccess;
}

mcError_t XModuleLaunchKernel(mcFunction_t f, unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                              unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                              unsigned int sharedMemBytes, mcStream_t stream,
                              void **kernel_params, void **extra_params)
{
    if (IsLegacyStream(stream)) {
        mcError_t ret = MacaSyncBlockingXQueues();
        if (ret != mcSuccess) return ret;
        return Driver::ModuleLaunchKernel(f, gridDimX, gridDimY, gridDimZ,
                                          blockDimX, blockDimY, blockDimZ,
                                          sharedMemBytes, stream, kernel_params, extra_params);
    }

    auto xqueue = HwQueueManager::GetXQueue(GetHwQueueHandle(stream));
    if (xqueue == nullptr) {
        return Driver::ModuleLaunchKernel(f, gridDimX, gridDimY, gridDimZ,
                                          blockDimX, blockDimY, blockDimZ,
                                          sharedMemBytes, stream, kernel_params, extra_params);
    }

    auto kernel = std::make_shared<MacaModuleKernelLaunchCommand>(
        f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
        sharedMemBytes, kernel_params, extra_params);
    xqueue->Submit(kernel);
    return mcSuccess;
}

mcError_t XLaunchHostFunc(mcStream_t stream, mcHostFn_t fn, void *userData)
{
    if (IsLegacyStream(stream)) {
        mcError_t ret = MacaSyncBlockingXQueues();
        if (ret != mcSuccess) return ret;
        return Driver::LaunchHostFunc(stream, fn, userData);
    }

    auto xqueue = HwQueueManager::GetXQueue(GetHwQueueHandle(stream));
    if (xqueue == nullptr) return Driver::LaunchHostFunc(stream, fn, userData);

    auto cmd = std::make_shared<MacaHostFuncCommand>(fn, userData);
    xqueue->Submit(cmd);
    return mcSuccess;
}

//////////////////////////////// memory related ////////////////////////////////

mcError_t XMemcpyAsync(void *dst, const void *src, size_t count,
                       mcMemcpyKind kind, mcStream_t stream)
{
    if (IsLegacyStream(stream)) {
        mcError_t ret = MacaSyncBlockingXQueues();
        if (ret != mcSuccess) return ret;
    }
    auto xqueue = HwQueueManager::GetXQueue(GetHwQueueHandle(stream));
    if (!xqueue || count == 0 || !dst || !src
        || kind < mcMemcpyHostToHost || kind > mcMemcpyDefault) {
        return Driver::MemcpyAsync(dst, src, count, kind, stream);
    }

    mcPointerAttribute_t source{}, destination{};
    mcError_t ret = Driver::PointerGetAttributes(&source, src);
    if (ret != mcSuccess) return ret;
    ret = Driver::PointerGetAttributes(&destination, dst);
    if (ret != mcSuccess) return ret;
    const bool src_device = source.type == mcMemoryTypeDevice && !source.isManaged;
    const bool dst_device = destination.type == mcMemoryTypeDevice && !destination.isManaged;
    mcMemcpyKind actual = kind;
    if (kind == mcMemcpyDefault) {
        actual = src_device ? (dst_device ? mcMemcpyDeviceToDevice : mcMemcpyDeviceToHost)
                            : (dst_device ? mcMemcpyHostToDevice : mcMemcpyHostToHost);
    }
    auto fits = [count](const mcPointerAttribute_t &attr, const void *ptr) {
        auto base = reinterpret_cast<uintptr_t>(attr.rangeStartAddr);
        // Registered host memory reports its range in the device-alias address space.
        auto address = reinterpret_cast<uintptr_t>(attr.devicePointer ? attr.devicePointer : ptr);
        return base && address >= base && address - base <= attr.rangeSize
            && count <= attr.rangeSize - (address - base);
    };
    if (source.isManaged || destination.isManaged) return MacaRecordCallerError(mcErrorNotSupported);
    if ((src_device && !fits(source, src)) || (dst_device && !fits(destination, dst))) {
        return MacaRecordCallerError(mcErrorInvalidValue);
    }
    if ((actual == mcMemcpyHostToDevice && (src_device || !dst_device))
        || (actual == mcMemcpyDeviceToHost && (!src_device || dst_device))
        || (actual == mcMemcpyDeviceToDevice && (!src_device || !dst_device))
        || (actual == mcMemcpyHostToHost && (src_device || dst_device))) {
        return MacaRecordCallerError(mcErrorInvalidMemcpyDirection);
    }
    // Host-only copies have no device work to schedule, but still follow earlier stream work.
    if (actual == mcMemcpyHostToHost) {
        ret = XStreamSynchronize(stream);
        return ret == mcSuccess ? Driver::MemcpyAsync(dst, src, count, kind, stream) : ret;
    }
    const bool host_source = actual == mcMemcpyHostToDevice;
    const auto &host_attr = host_source ? source : destination;
    const void *host_ptr = host_source ? src : dst;
    const bool pageable = actual != mcMemcpyDeviceToDevice
        && host_attr.type == mcMemoryTypeUnregistered;
    if (!pageable && actual != mcMemcpyDeviceToDevice
        && (host_attr.type != mcMemoryTypeHost || !fits(host_attr, host_ptr))) {
        return MacaRecordCallerError(mcErrorInvalidValue);
    }

    std::shared_ptr<void> staging;
    if (pageable) {
        void *buffer = nullptr;
        ret = Driver::MallocHost(&buffer, count, mcMallocHostDefault);
        if (ret != mcSuccess) return ret;
        staging = std::shared_ptr<void>(buffer, [](void *p) { MACA_ASSERT(Driver::FreeHost(p)); });
        if (host_source) {
            // Earlier stream callbacks may produce the pageable input before this API call.
            ret = XStreamSynchronize(stream);
            if (ret != mcSuccess) return ret;
            std::memcpy(buffer, src, count);
        }
    }
    auto command = std::make_shared<MacaMemcpyAsyncCommand>(
        pageable && !host_source ? staging.get() : dst,
        pageable && host_source ? staging.get() : src, count, actual);
    xqueue->Submit(command);
    if (pageable) {
        // MACA documents synchronous pageable copies; never retain a borrowed host buffer.
        command->Wait();
        if (!host_source) std::memcpy(dst, staging.get(), count);
    }
    return mcSuccess;
}

// The typed 1D async variants and the WithStream alias share the validated
// mcMemcpyAsync path. mcDeviceptr_t is a void* alias, so the device-pointer
// arguments convert directly; the kind is fixed by each entry point.
mcError_t XMemcpyHtoDAsync(mcDeviceptr_t dstDevice, const void *srcHost, size_t ByteCount,
                           mcStream_t stream)
{
    return XMemcpyAsync(dstDevice, srcHost, ByteCount, mcMemcpyHostToDevice, stream);
}

mcError_t XMemcpyDtoHAsync(void *dstHost, mcDeviceptr_t srcDevice, size_t ByteCount,
                           mcStream_t stream)
{
    return XMemcpyAsync(dstHost, srcDevice, ByteCount, mcMemcpyDeviceToHost, stream);
}

mcError_t XMemcpyDtoDAsync(mcDeviceptr_t dstDevice, mcDeviceptr_t srcDevice, size_t ByteCount,
                           mcStream_t stream)
{
    return XMemcpyAsync(dstDevice, srcDevice, ByteCount, mcMemcpyDeviceToDevice, stream);
}

mcError_t XMemcpyWithStream(void *dst, const void *src, size_t sizeBytes, mcMemcpyKind kind,
                            mcStream_t stream)
{
    return XMemcpyAsync(dst, src, sizeBytes, kind, stream);
}

mcError_t XMalloc(void **ptr, size_t size)
{
    mcError_t ret = MacaSyncAllXQueues();
    if (ret != mcSuccess) return ret;
    ret = Driver::Malloc(ptr, size);
    XDEBG("XMalloc %zu bytes at %p, ret = %d", size, (ptr ? *ptr : nullptr), (int)ret);
    return ret;
}

mcError_t XFree(void *ptr)
{
    if (ptr == nullptr) return Driver::Free(ptr);
    mcError_t ret = MacaSyncAllXQueues();
    if (ret != mcSuccess) return ret;
    ret = Driver::Free(ptr);
    XDEBG("XFree %p, ret = %d", ptr, (int)ret);
    return ret;
}

mcError_t XFreeHost(void *ptr)
{
    if (ptr == nullptr) return Driver::FreeHost(ptr);
    mcError_t ret = SyncMacaQueues(-1, false);
    if (ret != mcSuccess) return ret;
    return Driver::FreeHost(ptr);
}

mcError_t XHostUnregister(void *ptr)
{
    if (!ptr) return Driver::HostUnregister(ptr);
    mcError_t ret = SyncMacaQueues(-1, false);
    return ret == mcSuccess ? Driver::HostUnregister(ptr) : ret;
}

mcError_t XModuleUnload(mcModule_t module)
{
    if (!module) return Driver::ModuleUnload(module);
    // Packed launches can return before the function handle reaches the native runtime.
    mcError_t ret = SyncMacaQueues(-1, false);
    return ret == mcSuccess ? Driver::ModuleUnload(module) : ret;
}

mcError_t XMemPoolDestroy(mcMemPool_t pool)
{
    if (!pool) return Driver::MemPoolDestroy(pool);
    mcError_t ret = SyncMacaQueues(-1, false);
    return ret == mcSuccess ? Driver::MemPoolDestroy(pool) : ret;
}

// Managed streams submit these through a HwCommand; other streams call the runtime.
MACA_SHIM_FUNC(MemsetAsync, MacaMemsetAsyncCommand,
               void *, dst, int, value, size_t, size_bytes);
MACA_SHIM_FUNC(MemsetD32Async, MacaMemsetD32AsyncCommand,
               mcDeviceptr_t, dst, unsigned int, value, size_t, count);
MACA_SHIM_FUNC(FreeAsync, MacaFreeAsyncCommand, void *, ptr);

// Managed streams reject these; other streams call the runtime.
// Deprecated stream-based entry points: the ABI no longer matches the queued commands, so a
// managed stream fails explicitly instead of letting the call bypass the XQueue.
MACA_UNSUPPORTED_ASYNC(MemcpyAsync_v0, mcDeviceptr_t, dst, mcDeviceptr_t, src, size_t, byteCount);
MACA_UNSUPPORTED_ASYNC(MemcpyPeerAsync_v0, mcDeviceptr_t, dstDevice, mcCtx_t, dstContext,
                       mcDeviceptr_t, srcDevice, mcCtx_t, srcContext, size_t, byteCount);
MACA_UNSUPPORTED_ASYNC_LEADING(StreamBatchMemOp, stream, mcStream_t, stream, unsigned int, count,
                               mcStreamBatchMemOpParams *, paramArray, unsigned int, flags);

MACA_UNSUPPORTED_ASYNC(MemsetD8Async, mcDeviceptr_t, dst, unsigned char, value, size_t, count);
MACA_UNSUPPORTED_ASYNC(MemsetD16Async, mcDeviceptr_t, dst, unsigned short, value, size_t, count);
MACA_UNSUPPORTED_ASYNC(Memcpy2DAsync, void *, dst, size_t, dpitch, const void *, src,
                       size_t, spitch, size_t, width, size_t, height, mcMemcpyKind, kind);
MACA_UNSUPPORTED_ASYNC(Memcpy3DAsync, const mcMemcpy3DParms *, params);
MACA_UNSUPPORTED_ASYNC(MemcpyPeerAsync, void *, dst, int, dst_device, const void *, src,
                       int, src_device, size_t, size);

mcError_t XMallocAsync(void **ptr, size_t size, mcStream_t stream)
{
    if (ptr == nullptr) return Driver::MallocAsync(ptr, size, stream);
    auto xqueue = HwQueueManager::GetXQueue(GetHwQueueHandle(stream));
    if (xqueue) {
        auto command = std::make_shared<MacaMallocAsyncCommand>(ptr, size, nullptr, false);
        xqueue->Submit(command);
        return MacaRecordCallerError(command->Result());
    }
    if (IsLegacyStream(stream)) {
        mcError_t ret = MacaSyncBlockingXQueues();
        if (ret != mcSuccess) return ret;
    }
    return Driver::MallocAsync(ptr, size, stream);
}

mcError_t XMallocFromPoolAsync(void **ptr, size_t size, mcMemPool_t pool, mcStream_t stream)
{
    if (ptr == nullptr) return Driver::MallocFromPoolAsync(ptr, size, pool, stream);
    auto xqueue = HwQueueManager::GetXQueue(GetHwQueueHandle(stream));
    if (xqueue) {
        auto command = std::make_shared<MacaMallocAsyncCommand>(ptr, size, pool, true);
        xqueue->Submit(command);
        return MacaRecordCallerError(command->Result());
    }
    if (IsLegacyStream(stream)) {
        mcError_t ret = MacaSyncBlockingXQueues();
        if (ret != mcSuccess) return ret;
    }
    return Driver::MallocFromPoolAsync(ptr, size, pool, stream);
}

//////////////////////////////// event related ////////////////////////////////

mcError_t XEventCreate(mcEvent_t *event)
{
    mcError_t ret = Driver::EventCreate(event);
    if (ret == mcSuccess) EventResource(*event);
    return ret;
}

mcError_t XEventCreateWithFlags(mcEvent_t *event, unsigned int flags)
{
    mcError_t ret = Driver::EventCreateWithFlags(event, flags);
    if (ret == mcSuccess) {
        auto resource = std::make_shared<MacaEventResource>(*event, flags);
        std::lock_guard<std::mutex> lock(g_resource_mutex);
        g_resources[*event] = resource;
        g_event_lifetimes.remove_if([](const auto &entry) { return entry.expired(); });
        g_event_lifetimes.push_back(resource);
    }
    return ret;
}

// A record that is still queued has no native timestamp yet.
static bool ElapsedTimePending(float *ms, mcEvent_t start, mcEvent_t stop)
{
    if (!ms || !start || !stop) return false;
    auto first = g_events.Get(start, nullptr), last = g_events.Get(stop, nullptr);
    if (!first || !last || (first->GetResource()->flags & mcEventDisableTiming)
        || (last->GetResource()->flags & mcEventDisableTiming)) return false;
    for (auto record : {first, last}) {
        if (record->GetXQueueHandle() != 0
            && record->GetState() < kCommandStateInFlight) return true;
    }
    return false;
}

mcError_t XEventElapsedTime(float *ms, mcEvent_t start, mcEvent_t stop)
{
    if (ElapsedTimePending(ms, start, stop)) return mcErrorNotReady;
    return Driver::EventElapsedTime(ms, start, stop);
}

mcError_t XEventQuery(mcEvent_t event)
{
    if (event == nullptr) return Driver::EventQuery(event);
    auto xevent = g_events.Get(event, nullptr);
    if (xevent == nullptr) return Driver::EventQuery(event);

    return xevent->Query();
}

mcError_t XEventRecord(mcEvent_t event, mcStream_t stream)
{
    if (event == nullptr) return Driver::EventRecord(event, stream);

    auto previous = g_events.Get(event, nullptr);
    if (previous) {
        mcError_t ret = previous->Seal();
        if (ret != mcSuccess) return ret;
    }
    // A native record is only known to succeed after it returns, so an event that
    // was unknown until now must not be registered before that. A queued record is
    // accepted by the XQueue, and the resource is needed when it is constructed.
    std::shared_ptr<MacaEventRecordCommand> command;
    mcError_t result;

    if (IsLegacyStream(stream)) {
        mcError_t ret = MacaSyncBlockingXQueues();
        if (ret != mcSuccess) return ret;
        result = Driver::EventRecord(event, stream);
    } else {
        auto xq = HwQueueManager::GetXQueue(GetHwQueueHandle(stream));
        if (xq == nullptr) {
            result = Driver::EventRecord(event, stream);
        } else {
            command = std::make_shared<MacaEventRecordCommand>(EventResource(event));
            xq->Submit(command);
            result = mcSuccess;
        }
    }

    if (result != mcSuccess) return result;
    if (!command) {
        // The native record already succeeded, so a failed allocation must be reported
        // instead of escaping as an exception through the C entry point.
        try {
            command = std::make_shared<MacaEventRecordCommand>(EventResource(event));
        } catch (const std::exception &) {
            return MacaRecordCallerError(mcErrorMemoryAllocation);
        }
    }
    g_events.Add(event, command);
    return result;
}

mcError_t XEventRecordWithFlags(mcEvent_t event, mcStream_t stream, unsigned int flags)
{
    if (event == nullptr || (flags & ~mcEventRecordExternal)) {
        return Driver::EventRecordWithFlags(event, stream, flags);
    }

    auto previous = g_events.Get(event, nullptr);
    if (previous) {
        mcError_t ret = previous->Seal();
        if (ret != mcSuccess) return ret;
    }
    // See XEventRecord: register a previously unknown event only after a successful
    // native record; a queued record is constructed before it is submitted.
    std::shared_ptr<MacaEventRecordCommand> command;
    mcError_t result;

    if (IsLegacyStream(stream)) {
        mcError_t ret = MacaSyncBlockingXQueues();
        if (ret != mcSuccess) return ret;
        result = Driver::EventRecordWithFlags(event, stream, flags);
    } else {
        auto xq = HwQueueManager::GetXQueue(GetHwQueueHandle(stream));
        if (xq == nullptr) {
            result = Driver::EventRecordWithFlags(event, stream, flags);
        } else {
            command = std::make_shared<MacaEventRecordWithFlagsCommand>(EventResource(event), flags);
            xq->Submit(command);
            result = mcSuccess;
        }
    }

    if (result != mcSuccess) return result;
    if (!command) {
        // See XEventRecord: report the allocation failure instead of throwing.
        try {
            command = std::make_shared<MacaEventRecordWithFlagsCommand>(EventResource(event), flags);
        } catch (const std::exception &) {
            return MacaRecordCallerError(mcErrorMemoryAllocation);
        }
    }
    g_events.Add(event, command);
    return result;
}

mcError_t XEventSynchronize(mcEvent_t event)
{
    if (event == nullptr) return Driver::EventSynchronize(event);
    auto xevent = g_events.Get(event, nullptr);
    if (xevent == nullptr || xevent->GetXQueueHandle() == 0) {
        return Driver::EventSynchronize(event);
    }
    xevent->Wait();
    return mcSuccess;
}

mcError_t XStreamWaitEvent(mcStream_t stream, mcEvent_t event, unsigned int flags)
{
    if (event == nullptr) return Driver::StreamWaitEvent(stream, event, flags);
    if (flags & ~mcEventWaitExternal) return Driver::StreamWaitEvent(stream, event, flags);
    auto xevent = g_events.Get(event, nullptr);

    if (IsLegacyStream(stream)) {
        mcError_t ret = MacaSyncBlockingXQueues();
        if (ret != mcSuccess) return ret;
    }
    auto xqueue = HwQueueManager::GetXQueue(GetHwQueueHandle(stream));
    if (xqueue == nullptr) {
        if (xevent != nullptr && xevent->GetXQueueHandle() != 0) xevent->Wait();
        return Driver::StreamWaitEvent(stream, event, flags);
    }

    // External waits belong to the native capture protocol, not a CPU dependency.
    if (flags != mcEventWaitDefault) {
        xqueue->WaitAll();
        if (xevent != nullptr && xevent->GetXQueueHandle() != 0) xevent->Wait();
        return Driver::StreamWaitEvent(stream, event, flags);
    }
    if (xevent == nullptr || xevent->GetXQueueHandle() == 0) {
        // An untracked/native event may be destroyed as soon as this call returns.
        // Complete the dependency now rather than retaining a borrowed native handle.
        mcError_t ret = Driver::EventSynchronize(event);
        if (ret != mcSuccess) return ret;
        xevent = nullptr;
    }
    auto command = std::make_shared<MacaEventWaitCommand>(xevent, flags);
    xqueue->Submit(command);
    return mcSuccess;
}

mcError_t XEventDestroy(mcEvent_t event)
{
    if (event == nullptr) return Driver::EventDestroy(event);
    // Defer native destruction while queued work still holds the event resource.
    // See MacaEventRecordCommand::~MacaEventRecordCommand
    auto xevent = g_events.DoThenDel(event, nullptr, [](auto xevent) { xevent->DestroyEvent(); });
    std::shared_ptr<MacaEventResource> resource;
    {
        std::lock_guard<std::mutex> lock(g_resource_mutex);
        auto it = g_resources.find(event);
        if (it != g_resources.end()) {
            resource = it->second;
            g_resources.erase(it);
        }
    }
    if (resource) {
        resource->destroy = true;
        return mcSuccess;
    }
    return xevent ? mcSuccess : Driver::EventDestroy(event);
}

//////////////////////////////// stream related ////////////////////////////////

mcError_t XStreamSynchronize(mcStream_t stream)
{
    if (IsLegacyStream(stream)) {
        mcError_t ret = MacaSyncBlockingXQueues();
        if (ret != mcSuccess) return ret;
    }
    auto xq = HwQueueManager::GetXQueue(GetHwQueueHandle(stream));
    if (xq != nullptr) xq->WaitAll();
    // Some native operations bypass the software queue.
    return Driver::StreamSynchronize(stream);
}

mcError_t XStreamQuery(mcStream_t stream)
{
    if (IsLegacyStream(stream)) {
        int device = 0;
        mcError_t ret = Driver::GetDevice(&device);
        if (ret != mcSuccess) return ret;
        bool pending = false;
        XQueueManager::ForEach([&](auto xqueue) {
            auto queue = std::dynamic_pointer_cast<MacaQueue>(xqueue->GetHwQueue());
            if (queue != nullptr && queue->GetDeviceOrdinal() == device
                && !(queue->GetStreamFlags() & mcStreamNonBlocking)
                && xqueue->Query() != kQueueStateIdle) pending = true;
            return kXSchedSuccess;
        });
        if (pending) return mcErrorNotReady;
    }
    auto xq = HwQueueManager::GetXQueue(GetHwQueueHandle(stream));
    if (xq != nullptr && xq->Query() == kQueueStateReady) return mcErrorNotReady;
    return Driver::StreamQuery(stream);
}

mcError_t XStreamCreate(mcStream_t *stream)
{
    mcError_t res = Driver::StreamCreate(stream);
    if (res != mcSuccess) return res;
    XQueueManager::AutoCreate([&](HwQueueHandle *hwq) { return MacaQueueCreate(hwq, *stream); });
    XDEBG("XStreamCreate(stream = %p)", *stream);
    return res;
}

mcError_t XStreamCreateWithFlags(mcStream_t *stream, unsigned int flags)
{
    mcError_t res = Driver::StreamCreateWithFlags(stream, flags);
    if (res != mcSuccess) return res;
    XQueueManager::AutoCreate([&](HwQueueHandle *hwq) { return MacaQueueCreate(hwq, *stream); });
    XDEBG("XStreamCreateWithFlags(stream = %p, flags = 0x%x)", *stream, flags);
    return res;
}

mcError_t XStreamCreateWithPriority(mcStream_t *stream, unsigned int flags, int priority)
{
    mcError_t res = Driver::StreamCreateWithPriority(stream, flags, priority);
    if (res != mcSuccess) return res;
    XQueueManager::AutoCreate([&](HwQueueHandle *hwq) { return MacaQueueCreate(hwq, *stream); });
    XDEBG("XStreamCreateWithPriority(stream = %p, flags = 0x%x, priority = %d)",
          *stream, flags, priority);
    return res;
}

mcError_t XStreamDestroy(mcStream_t stream)
{
    XDEBG("XStreamDestroy(stream = %p)", stream);
    auto handle = GetHwQueueHandle(stream);
    auto queue = std::dynamic_pointer_cast<MacaQueue>(HwQueueManager::Get(handle));
    // A stream that XSched never managed keeps the native behavior.
    if (!queue) return Driver::StreamDestroy(stream);

    // Only the first destroy request hands the handle off; a repeated one is a no-op
    // while the queued work is still being retired.
    if (queue->StreamState()->closing.exchange(true)) return mcSuccess;

    // mcStreamDestroy returns before the queued work finishes, as the native API
    // documents, so the teardown waits on the retirement thread instead of here.
    try {
        if (MacaRetireStream(queue)) return mcSuccess;
    } catch (const std::exception &) {
        // Fall through to the synchronous teardown.
    }

    // Synchronous teardown: detach the queue and let the last stream-state holder
    // destroy the native stream once the launch worker has been joined.
    auto xqueue = queue->GetXQueue();
    if (xqueue && XQueueManager::Del(xqueue->GetHandle()) != kXSchedSuccess) {
        return MacaRecordCallerError(mcErrorUnknown);
    }
    xqueue.reset();
    if (HwQueueManager::Del(handle) != kXSchedSuccess) return MacaRecordCallerError(mcErrorUnknown);
    return mcSuccess;
}

mcError_t XStreamBeginCapture(mcStream_t stream, mcStreamCaptureMode mode)
{
    if (HwQueueManager::GetXQueue(GetHwQueueHandle(stream))) {
        XWARN("MACA stream capture is not supported on a managed stream");
        return MacaRecordCallerError(mcErrorNotSupported);
    }
    return Driver::StreamBeginCapture(stream, mode);
}

mcError_t XGraphLaunch(mcGraphExec_t graph, mcStream_t stream)
{
    if (HwQueueManager::GetXQueue(GetHwQueueHandle(stream))) {
        XWARN("MACA graph launch is not supported on a managed stream");
        return MacaRecordCallerError(mcErrorNotSupported);
    }
    if (IsLegacyStream(stream)) {
        mcError_t ret = MacaSyncBlockingXQueues();
        if (ret != mcSuccess) return ret;
    }
    return Driver::GraphLaunch(graph, stream);
}

static mcError_t DetachMacaQueues(mcCtx_t context, int device)
{
    std::vector<std::shared_ptr<MacaQueue>> queues;
    for (auto queue : MacaQueue::All()) {
        if (device >= 0 ? queue->GetDeviceOrdinal() != device : queue->GetContext() != context) continue;
        queues.push_back(queue);
    }
    // Resume every producer before draining consumers with cross-queue dependencies.
    for (auto queue : queues) {
        // The context or device owns the native streams from here on, so the shared
        // state must not destroy them again when the queue object goes away.
        queue->StreamState()->retired = true;
        // A stream already handed to the retirement thread is detached there.
        if (queue->StreamState()->closing) continue;
        auto xqueue = queue->GetXQueue();
        if (xqueue) xqueue->Resume(kQueueResumeFlagNone);
    }
    // A stream destroyed shortly before this call may still be queued for retirement.
    // Finish that teardown while the native context is still valid; its state is
    // already marked retired, so no separate native destroy follows.
    MacaRetireDrain();
    for (auto queue : queues) {
        if (queue->StreamState()->closing) continue;
        auto xqueue = queue->GetXQueue();
        if (xqueue && XQueueManager::Del(xqueue->GetHandle()) != kXSchedSuccess) {
            return MacaRecordCallerError(mcErrorUnknown);
        }
        xqueue.reset();
        if (HwQueueManager::Del(queue->GetHandle()) != kXSchedSuccess) {
            return MacaRecordCallerError(mcErrorUnknown);
        }
    }
    return mcSuccess;
}

static void RetireEvents(mcCtx_t context, int device)
{
    std::vector<mcEvent_t> events;
    {
        std::lock_guard<std::mutex> lock(g_resource_mutex);
        for (auto it = g_event_lifetimes.begin(); it != g_event_lifetimes.end();) {
            auto resource = it->lock();
            if (!resource) { it = g_event_lifetimes.erase(it); continue; }
            if (device >= 0 ? resource->device == device : resource->context == context) {
                resource->retired = true;
                events.push_back(resource->event);
                it = g_event_lifetimes.erase(it);
            } else {
                ++it;
            }
        }
        for (auto event : events) g_resources.erase(event);
    }
    for (auto event : events) g_events.Del(event, nullptr);
    EventPool::Retire(context, device);
}

mcError_t XCtxDestroy(mcCtx_t context)
{
    if (!context) return Driver::CtxDestroy(context);
    // As with the native API, the caller must stop concurrent use before destruction.
    mcError_t ret = DetachMacaQueues(context, -1);
    if (ret != mcSuccess) return ret;
    ret = Driver::CtxDestroy(context);
    if (ret == mcSuccess) RetireEvents(context, -1);
    return ret;
}

mcError_t XDeviceReset()
{
    int device = 0;
    mcError_t ret = Driver::GetDevice(&device);
    if (ret != mcSuccess) return ret;
    ret = DetachMacaQueues(nullptr, device);
    if (ret != mcSuccess) return ret;
    ret = Driver::DeviceReset();
    if (ret == mcSuccess) RetireEvents(nullptr, device);
    return ret;
}

//////////////////////////////// device/context related ////////////////////////

mcError_t XCtxSynchronize()
{
    // MACA 3.7.2 synchronizes streams across contexts on the current device.
    mcError_t ret = SyncCurrentDevice();
    if (ret != mcSuccess) return ret;
    return Driver::CtxSynchronize();
}

mcError_t XDeviceSynchronize()
{
    mcError_t ret = SyncCurrentDevice();
    if (ret != mcSuccess) return ret;
    return Driver::DeviceSynchronize();
}

////////////////////// beyond the first minimal implementation //////////////////
// These entry points have no MacaCommand yet. A managed stream must fail
// explicitly instead of submitting work that would bypass the software queue;
// legacy and unmanaged streams keep the native behaviour, so applications
// built on top of the supported set still see actionable errors rather than
// silently reordered work.

MACA_UNSUPPORTED_ASYNC(MemAllocAsync, mcDeviceptr_t *, dptr, size_t, bytesize);
MACA_UNSUPPORTED_ASYNC(MemAllocFromPoolAsync, mcDeviceptr_t *, dptr, size_t, bytesize,
                       mcMemPool_t, pool);
MACA_UNSUPPORTED_ASYNC(MemFreeAsync, mcDeviceptr_t, dptr);
MACA_UNSUPPORTED_ASYNC(MemcpyParam2DAsync, const mc_Memcpy2D *, pCopy);
MACA_UNSUPPORTED_ASYNC(MemcpyParam3DAsync, const mc_Memcpy3D *, pCopy);
MACA_UNSUPPORTED_ASYNC(MemcpyFromSymbolAsync, void *, dst, const void *, symbol, size_t, sizeBytes,
                       size_t, offset, mcMemcpyKind, kind);
MACA_UNSUPPORTED_ASYNC(MemcpyToSymbolAsync, const void *, symbol, const void *, src,
                       size_t, sizeBytes, size_t, offset, mcMemcpyKind, kind);
MACA_UNSUPPORTED_ASYNC(Memset2DAsync, void *, dst, size_t, pitch, int, value,
                       size_t, width, size_t, height);
MACA_UNSUPPORTED_ASYNC(Memset3DAsync, struct mcPitchedPtr, pitchedDevPtr, int, value,
                       struct mcExtent, extent);
MACA_UNSUPPORTED_ASYNC(MemsetD2D8Async, mcDeviceptr_t, dstDevice, size_t, dstPitch,
                       unsigned char, mValue, size_t, mWidth, size_t, mHeight);
MACA_UNSUPPORTED_ASYNC(MemsetD2D16Async, mcDeviceptr_t, dstDevice, size_t, dstPitch,
                       unsigned short, mValue, size_t, mWidth, size_t, mHeight);
MACA_UNSUPPORTED_ASYNC(MemsetD2D32Async, mcDeviceptr_t, dstDevice, size_t, dstPitch,
                       unsigned int, mValue, size_t, mWidth, size_t, mHeight);
MACA_UNSUPPORTED_ASYNC(ExtBatchCopyFlagAndWait, mcCopyFlag_t *, copyBatch, size_t, cpBatchSize,
                       mcWait_t *, waitBatch, size_t, waitBatchSize);
MACA_UNSUPPORTED_ASYNC(ExtBatchCopyFlagAndWaitV2, mcCopyFlag_t *, copyBatch, size_t, cpBatchSize,
                       mcWait_t *, waitBatch, size_t, waitBatchSize);
MACA_UNSUPPORTED_ASYNC(LaunchCooperativeKernel, const void *, f, dim3, gridDim, dim3, blockDim,
                       void **, kernelParams, unsigned int, sharedMemBytes);
MACA_UNSUPPORTED_ASYNC(GraphUpload, mcGraphExec_t, graphExec);
MACA_UNSUPPORTED_ASYNC(DeviceConfigAsync, enum mcDeviceConfig_t, config, void *, value);
MACA_UNSUPPORTED_ASYNC(MemPrefetchAsync, const void *, dev_ptr, size_t, count, int, device);

MACA_UNSUPPORTED_ASYNC_LEADING(StreamWaitValue32, stream, mcStream_t, stream,
                               void *, ptr, uint32_t, value, unsigned int, flags);
MACA_UNSUPPORTED_ASYNC_LEADING(StreamWaitValue64, stream, mcStream_t, stream,
                               void *, ptr, uint64_t, value, unsigned int, flags);
MACA_UNSUPPORTED_ASYNC_LEADING(StreamWriteValue32, stream, mcStream_t, stream,
                               void *, ptr, uint32_t, value, unsigned int, flags);
MACA_UNSUPPORTED_ASYNC_LEADING(StreamWriteValue64, stream, mcStream_t, stream,
                               void *, ptr, uint64_t, value, unsigned int, flags);
MACA_UNSUPPORTED_ASYNC_LEADING(StreamBeginCaptureToGraph, stream, mcStream_t, stream,
                               mcGraph_t, graph, const mcGraphNode_t *, dependencies,
                               const mcGraphEdgeData *, dependencyData,
                               size_t, numDependencies, mcStreamCaptureMode, mode);
MACA_UNSUPPORTED_ASYNC_LEADING(StreamEndCapture, stream, mcStream_t, stream,
                               mcGraph_t *, pGraph);
MACA_UNSUPPORTED_ASYNC_LEADING(StreamUpdateCaptureDependencies, stream, mcStream_t, stream,
                               mcGraphNode_t *, dependencies, size_t, numDependencies,
                               unsigned int, flags);
MACA_UNSUPPORTED_ASYNC_LEADING(StreamSetAttribute, stream, mcStream_t, stream,
                               mcStreamAttrID, attr, const mcStreamAttrValue *, value);
MACA_UNSUPPORTED_ASYNC_LEADING(StreamAttachMemAsync, stream, mcStream_t, stream,
                               void *, devPtr, size_t, length, unsigned int, flags);
MACA_UNSUPPORTED_ASYNC_LEADING(StreamAddCallback, stream, mcStream_t, stream,
                               mcStreamCallback_t, callback, void *, userData, unsigned int, flags);

// The stream is neither first nor last here.
mcError_t XExtLaunchKernelGGL(void *kernel, dim3 numBlocks, dim3 dimBlocks, void **args,
                              uint32_t sharedMemBytes, mcStream_t stream,
                              mcEvent_t startEvent, mcEvent_t stopEvent, uint32_t flags)
{
    if (IsManagedStream(stream)) {
        XWARN("mcExtLaunchKernelGGL is not supported on a managed MACA stream");
        return MacaRecordCallerError(mcErrorNotSupported);
    }
    if (IsLegacyStream(stream)) {
        mcError_t ret = MacaSyncBlockingXQueues();
        if (ret != mcSuccess) return ret;
    }
    return Driver::ExtLaunchKernelGGL(kernel, numBlocks, dimBlocks, args, sharedMemBytes,
                                      stream, startEvent, stopEvent, flags);
}

////////////////////// special signatures ///////////////////////////////////
// Part of the same set: APIs outside the first minimal implementation whose
// signature is not a single streamed call (two streams, configuration
// structures, batches, conditional upload, or event timing). Each one decides
// admission individually, and every rejection is explicit.

static mcError_t AdmitStream(mcStream_t stream)
{
    if (IsManagedStream(stream)) return MacaRecordCallerError(mcErrorNotSupported);
    return IsLegacyStream(stream) ? MacaSyncBlockingXQueues() : mcSuccess;
}

// Inspect the whole list before the native call so a batch never runs halfway.
template<class Params, class Count>
static mcError_t AdmitBatch(const Params *list, Count count, mcStream_t Params::*field,
                            bool multi_device = false)
{
    if (!list || count <= 0) return mcSuccess;  // Leave invalid arguments to the runtime.
    bool legacy = false;
    for (Count i = 0; i < count; ++i) {
        mcStream_t stream = list[i].*field;
        if (IsManagedStream(stream)) return MacaRecordCallerError(mcErrorNotSupported);
        legacy |= IsLegacyStream(stream);
    }
    if (!legacy) return mcSuccess;
    // A legacy handle carries no device identity, so a multi-device launch cannot
    // be drained safely on the current device.
    return multi_device ? MacaRecordCallerError(mcErrorNotSupported) : MacaSyncBlockingXQueues();
}

mcError_t XStreamCopyAttributes(mcStream_t dst, mcStream_t src)
{
    if (IsManagedStream(dst) || IsManagedStream(src)) return MacaRecordCallerError(mcErrorNotSupported);
    return Driver::StreamCopyAttributes(dst, src);
}

mcError_t XLaunchKernelExC(const mcLaunchConfig_t *config, const void *func, void **args)
{
    mcError_t ret = config ? AdmitStream(config->stream) : mcSuccess;
    return ret == mcSuccess ? Driver::LaunchKernelExC(config, func, args) : ret;
}

mcError_t XModuleLaunchKernelEx(const mcLaunchConfigExtension *config, mcFunction_t f,
                                void **kernelParams, void **extra)
{
    mcError_t ret = config ? AdmitStream(config->hStream) : mcSuccess;
    return ret == mcSuccess ? Driver::ModuleLaunchKernelEx(config, f, kernelParams, extra) : ret;
}

mcError_t XLaunchBatchKernels(const mcLaunchParams *launchParamsList, unsigned int numKernels)
{
    mcError_t ret = AdmitBatch(launchParamsList, numKernels, &mcLaunchParams::stream);
    return ret == mcSuccess ? Driver::LaunchBatchKernels(launchParamsList, numKernels) : ret;
}

mcError_t XModuleLaunchBatchKernels(const mcModuleLaunchKernelParams *launchParamsList,
                                    unsigned int numKernels)
{
    mcError_t ret = AdmitBatch(launchParamsList, numKernels,
                               &mcModuleLaunchKernelParams::hStream);
    return ret == mcSuccess
        ? Driver::ModuleLaunchBatchKernels(launchParamsList, numKernels) : ret;
}

mcError_t XLaunchCooperativeKernelMultiDevice(mcLaunchParams *launchParamsList, int numDevices,
                                              unsigned int flags)
{
    mcError_t ret = AdmitBatch(launchParamsList, numDevices, &mcLaunchParams::stream, true);
    return ret == mcSuccess
        ? Driver::LaunchCooperativeKernelMultiDevice(launchParamsList, numDevices, flags) : ret;
}

mcError_t XExtLaunchMultiKernelMultiDevice(mcLaunchParams *launchParamsList, int numDevices,
                                           unsigned int flags)
{
    mcError_t ret = AdmitBatch(launchParamsList, numDevices, &mcLaunchParams::stream, true);
    return ret == mcSuccess
        ? Driver::ExtLaunchMultiKernelMultiDevice(launchParamsList, numDevices, flags) : ret;
}

mcError_t XGraphInstantiateWithParams(mcGraphExec_t *pGraphExec, mcGraph_t graph,
                                      mcGraphInstantiateParams *instantiateParams)
{
    // The upload stream is only meaningful when the upload flag is set.
    if (instantiateParams && (instantiateParams->flags & mcGraphInstantiateFlagUpload)) {
        mcError_t ret = AdmitStream(instantiateParams->uploadStream);
        if (ret != mcSuccess) return ret;
    }
    return Driver::GraphInstantiateWithParams(pGraphExec, graph, instantiateParams);
}

mcError_t XEventElapsedTimeWithFlags(float *ms, mcEvent_t start, mcEvent_t stop, unsigned int flag)
{
    if ((flag == mcEventElapsedTimeDefault || flag == mcEventElapsedTimeInterDevice)
        && ElapsedTimePending(ms, start, stop)) return mcErrorNotReady;
    return Driver::EventElapsedTimeWithFlags(ms, start, stop, flag);
}

} // namespace xsched::maca
