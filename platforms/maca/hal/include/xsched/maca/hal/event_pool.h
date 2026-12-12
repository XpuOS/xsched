#pragma once

#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "xsched/maca/hal/driver.h"
#include "xsched/maca/hal/maca_assert.h"

namespace xsched::maca
{

class EventPool
{
public:
    static std::shared_ptr<EventPool> Current()
    {
        mcCtx_t context = nullptr;
        int device = 0;
        MACA_ASSERT(Driver::CtxGetCurrent(&context));
        MACA_ASSERT(Driver::GetDevice(&device));
        std::lock_guard<std::mutex> lock(registry_mutex_);
        auto &pool = pools_[context];
        if (!pool) pool = std::shared_ptr<EventPool>(new EventPool(context, device));
        return pool;
    }

    static void Retire(mcCtx_t context, int device = -1)
    {
        std::lock_guard<std::mutex> lock(registry_mutex_);
        for (auto it = pools_.begin(); it != pools_.end();) {
            auto pool = it->second;
            if ((device >= 0 && pool->device_ == device) || (device < 0 && it->first == context)) {
                std::lock_guard<std::mutex> pool_lock(pool->mutex_);
                // Context destruction owns all native events, including checked-out ones.
                pool->retired_ = true;
                pool->events_.clear();
                it = pools_.erase(it);
            } else {
                ++it;
            }
        }
    }

    mcEvent_t Pop()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        XASSERT(!retired_, "cannot allocate an event from a retired MACA context");
        if (!events_.empty()) {
            auto event = events_.back();
            events_.pop_back();
            return event;
        }
        mcEvent_t event = nullptr;
        // Use the same internal event flags as CUDA and HIP.
        constexpr unsigned int flags = mcEventDisableTiming | mcEventBlockingSync;
        MACA_ASSERT(Driver::EventCreateWithFlags(&event, flags));
        return event;
    }

    void Push(mcEvent_t event)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!retired_) events_.push_back(event);
    }

private:
    EventPool(mcCtx_t context, int device): context_(context), device_(device) {}
    const mcCtx_t context_;
    const int device_;
    bool retired_ = false;
    std::mutex mutex_;
    std::vector<mcEvent_t> events_;
    inline static std::mutex registry_mutex_;
    inline static std::unordered_map<mcCtx_t, std::shared_ptr<EventPool>> pools_;
};

} // namespace xsched::maca
