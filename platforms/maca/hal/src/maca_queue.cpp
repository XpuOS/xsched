
#include <cstdio>
#include <condition_variable>
#include <deque>
#include <thread>

#include "xsched/utils/pci.h"
#include "xsched/utils/log.h"
#include "xsched/utils/xassert.h"
#include "xsched/protocol/device.h"
#include "xsched/preempt/hal/hw_queue.h"
#include "xsched/preempt/xqueue/xqueue.h"
#include "xsched/maca/hal.h"
#include "xsched/maca/hal/handle.h"
#include "xsched/maca/hal/driver.h"
#include "xsched/maca/hal/maca_queue.h"
#include "xsched/maca/hal/maca_command.h"

using namespace xsched::maca;
using namespace xsched::preempt;
using namespace xsched::protocol;

// The native stream is destroyed exactly once, by whichever holder releases the shared
// state last: the retirement thread, a concurrent drain, or queue teardown.
MacaStreamState::~MacaStreamState()
{
    if (retired) return;
    mcError_t ret = Driver::StreamDestroy(stream);
    if (ret != mcSuccess) {
        XWARN("mcStreamDestroy(%p) failed: %d", stream, (int)ret);
    }
}

// Background teardown of managed streams. mcStreamDestroy must return before the
// queued work finishes, so the waiting happens here instead of the application thread.
namespace
{
struct RetireEntry
{
    std::shared_ptr<xsched::preempt::HwQueue> hwq;
};

struct RetireRegistry
{
    std::mutex mutex;
    std::condition_variable cv;
    std::condition_variable idle;
    std::deque<RetireEntry> pending;
    size_t outstanding = 0;
    bool started = false;
};

// Intentionally leaked: the detached worker may still run while the process exits.
RetireRegistry &RetireQueue()
{
    static auto *registry = new RetireRegistry;
    return *registry;
}

void RetireWorker()
{
    auto &registry = RetireQueue();
    std::unique_lock<std::mutex> lock(registry.mutex);
    while (true) {
        registry.cv.wait(lock, [&registry] { return !registry.pending.empty(); });
        auto entry = std::move(registry.pending.front());
        registry.pending.pop_front();
        lock.unlock();

        // Blocking here is the point: the application must not wait for its own
        // stream, but the queue has to be drained before the handle goes away.
        auto xqueue = entry.hwq->GetXQueue();
        if (xqueue) {
            XResult res = XQueueManager::Del(xqueue->GetHandle());
            if (res != kXSchedSuccess && res != kXSchedErrorNotFound) {
                XWARN("retiring an XQueue failed: %d", (int)res);
            }
        }
        xqueue.reset();
        XResult res = HwQueueManager::Del(entry.hwq->GetHandle());
        if (res != kXSchedSuccess && res != kXSchedErrorNotFound) {
            XWARN("retiring an HwQueue failed: %d", (int)res);
        }
        // Dropping the last HwQueue reference releases MacaStreamState, which performs
        // the single native destroy after the launch worker has been joined.
        entry.hwq.reset();

        lock.lock();
        if (--registry.outstanding == 0) registry.idle.notify_all();
    }
}
} // namespace

namespace xsched::maca
{
bool MacaRetireStream(std::shared_ptr<preempt::HwQueue> hwq)
{
    if (!hwq) return false;
    auto &registry = RetireQueue();
    std::lock_guard<std::mutex> lock(registry.mutex);
    try {
        registry.pending.push_back(RetireEntry{std::move(hwq)});
    } catch (const std::exception &) {
        return false;
    }
    ++registry.outstanding;
    if (!registry.started) {
        registry.started = true;
        std::thread(RetireWorker).detach();
    }
    registry.cv.notify_one();
    return true;
}

void MacaRetireDrain()
{
    auto &registry = RetireQueue();
    std::unique_lock<std::mutex> lock(registry.mutex);
    registry.idle.wait(lock, [&registry] { return registry.outstanding == 0; });
}
} // namespace xsched::maca

std::vector<std::shared_ptr<MacaQueue>> MacaQueue::All()
{
    std::lock_guard<std::mutex> lock(registry_mutex_);
    std::vector<std::shared_ptr<MacaQueue>> result;
    for (auto it = queues_.begin(); it != queues_.end();) {
        if (auto queue = it->lock()) {
            result.push_back(queue);
            ++it;
        } else {
            it = queues_.erase(it);
        }
    }
    return result;
}

void MacaQueue::Track(std::shared_ptr<MacaQueue> queue)
{
    std::lock_guard<std::mutex> lock(registry_mutex_);
    queues_.push_back(queue);
}

MacaQueue::MacaQueue(mcStream_t stream)
    : stream_(std::make_shared<MacaStreamState>(stream))
{
    XASSERT(stream_->stream != nullptr, "MacaQueue does not support the default stream");

    // Query ownership from the stream rather than from the caller's current context.
    MACA_ASSERT(Driver::StreamGetCtx(stream_->stream, &context_));

    {
        mcDevice_t dev = 0;
        MACA_ASSERT(Driver::StreamGetDevice(stream_->stream, &dev));
        device_ordinal_ = dev;
    }

    // Use the PCI address as a stable cross-process device ID.
    {
        char pci_bus_id[32] = {};
        MACA_ASSERT(Driver::DeviceGetPCIBusId(pci_bus_id, (int)sizeof(pci_bus_id),
                                              (int)device_ordinal_));
        unsigned int domain = 0, bus = 0, dev = 0, func = 0;
        if (std::sscanf(pci_bus_id, "%x:%x:%x.%x", &domain, &bus, &dev, &func) == 4) {
            device_ = MakeDevice(kDeviceTypeGPU, MakePciId(domain, bus, dev, func));
        } else {
            XWARN("failed to parse PCI bus id '%s', fallback to ordinal-based device id",
                  pci_bus_id);
            device_ = MakeDevice(kDeviceTypeGPU, (XDeviceId)device_ordinal_);
        }
        XDEBG("MacaQueue(%p): stream = %p, device = %d (%s), pci id = 0x%x",
              this, stream_->stream, (int)device_ordinal_, pci_bus_id, (unsigned)device_);
    }

    // Legacy-stream synchronization excludes non-blocking streams.
    MACA_ASSERT(Driver::StreamGetFlags(stream_->stream, &stream_flags_));

    // Complete any native work already queued before registering the stream.
    MACA_ASSERT(Driver::StreamSynchronize(stream_->stream));
}

void MacaQueue::Synchronize()
{
    MACA_ASSERT(Driver::StreamSynchronize(stream_->stream));
}

void MacaQueue::OnXQueueCreate()
{
    // Set the device before binding the context on the dedicated worker thread.
    MACA_ASSERT(Driver::SetDevice((int)device_ordinal_));
    MACA_ASSERT(Driver::CtxSetCurrent(context_));
    XDEBG("MacaQueue(%p): worker thread bound to device %d, ctx %p",
          this, (int)device_ordinal_, context_);
}

void MacaQueue::Launch(std::shared_ptr<preempt::HwCommand> hw_cmd)
{
    auto cmd = std::dynamic_pointer_cast<MacaCommand>(hw_cmd);
    XASSERT(cmd != nullptr, "hw_cmd is not a MacaCommand");
    mcError_t ret = cmd->LaunchWrapper(stream_->stream);
    if (UNLIKELY(ret != mcSuccess)) {
        // The core has no failed-command state or submission-error return channel.
        // Keep managed submission failures fatal rather than reporting false success.
        XERRO("MacaQueue::Launch failed: ret = %d (%s)", (int)ret,
              Driver::GetErrorString(ret));
    }
}

EXPORT_C_FUNC XResult MacaQueueCreate(HwQueueHandle *hwq, mcStream_t stream)
{
    if (hwq == nullptr) {
        XWARN("MacaQueueCreate failed: hwq is nullptr");
        return kXSchedErrorInvalidValue;
    }
    if (stream == nullptr || stream == mcStreamAllThreads || stream == mcStreamPerThread) {
        // Default stream has more complicated semantics
        XWARN("MacaQueueCreate failed: does not support the default stream");
        return kXSchedErrorNotSupported;
    }

    HwQueueHandle hwq_h = GetHwQueueHandle(stream);
    auto res = HwQueueManager::Add(hwq_h, [&]() {
        auto queue = std::make_shared<MacaQueue>(stream);
        MacaQueue::Track(queue);
        return queue;
    });
    if (res == kXSchedSuccess) *hwq = hwq_h;
    return res;
}
