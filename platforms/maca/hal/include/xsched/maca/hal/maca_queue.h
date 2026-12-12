#pragma once


#include <memory>
#include <atomic>

#include "xsched/types.h"
#include "xsched/preempt/hal/hw_queue.h"
#include "xsched/maca/hal/maca.h"
#include "xsched/maca/hal/handle.h"
#include "xsched/maca/hal/maca_command.h"

namespace xsched::maca
{

// Shared owner of one managed native stream. The native handle can outlive the
// MacaQueue that describes it: a drain pass or a queued worker launch may still be
// using it after mcStreamDestroy returns. Keeping the handle in shared state lets the
// last user trigger the single native destroy.
struct MacaStreamState
{
    explicit MacaStreamState(mcStream_t s): stream(s) {}
    ~MacaStreamState();
    MacaStreamState(const MacaStreamState &) = delete;
    MacaStreamState &operator=(const MacaStreamState &) = delete;

    const mcStream_t stream;
    std::atomic<bool> closing{false};   // mcStreamDestroy already handed it off
    std::atomic<bool> retired{false};   // context/device teardown owns the handle
};

// Hands a managed stream to the retirement thread so that the caller of
// mcStreamDestroy returns before the queued work finishes, as the native API
// documents. Returns false when the stream cannot be retired, in which case the
// caller tears it down synchronously.
bool MacaRetireStream(std::shared_ptr<preempt::HwQueue> hwq);

// Waits until every stream handed to MacaRetireStream has been torn down, so a
// following native context or device destroy cannot race a late retirement.
void MacaRetireDrain();

class MacaQueue : public preempt::HwQueue
{
public:
    MacaQueue(mcStream_t stream);
    virtual ~MacaQueue() = default;

    // Called under the worker lock; do not wait for other queues here.
    virtual void Launch(std::shared_ptr<preempt::HwCommand> hw_cmd) override;

    virtual void Synchronize() override;

    // Bind the worker to the stream's device and context.
    virtual void OnXQueueCreate() override;

    static std::vector<std::shared_ptr<MacaQueue>> All();
    static void Track(std::shared_ptr<MacaQueue> queue);
    std::shared_ptr<MacaStreamState> StreamState() const { return stream_; }
    mcCtx_t               GetContext() const        { return context_; }
    mcDevice_t            GetDeviceOrdinal() const  { return device_ordinal_; }
    unsigned int          GetStreamFlags() const    { return stream_flags_; }
    virtual XDevice       GetDevice()       override { return device_; }
    virtual HwQueueHandle GetHandle()       override { return GetHwQueueHandle(stream_->stream); }
    virtual bool          SupportDynamicLevel()  override { return false; }
    virtual XPreemptLevel GetMaxSupportedLevel() override { return kPreemptLevelBlock; }

private:
    inline static std::mutex registry_mutex_;
    inline static std::vector<std::weak_ptr<MacaQueue>> queues_;
    std::shared_ptr<MacaStreamState> stream_;
    unsigned int  stream_flags_ = 0;
    XDevice       device_;
    mcCtx_t       context_ = nullptr;
    mcDevice_t    device_ordinal_ = 0;
};

} // namespace xsched::maca
