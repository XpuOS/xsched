#include <cstring>

#include "xsched/utils/log.h"
#include "xsched/utils/xassert.h"
#include "xsched/maca/hal/maca_command.h"
#include "xsched/maca/hal/kernel_param.h"

using namespace xsched::maca;

MacaCommand::~MacaCommand()
{
    // Return the completion event to the pool after the command has finished.
    if (following_event_ == nullptr) return;
    event_pool_->Push(following_event_);
}

void MacaCommand::Synchronize()
{
    XASSERT(following_event_ != nullptr,
            "following_event_ is nullptr, is Synchronizable() called?");
    MACA_ASSERT(Driver::EventSynchronize(following_event_));
}

bool MacaCommand::Synchronizable()
{
    return following_event_ != nullptr;
}

bool MacaCommand::EnableSynchronization()
{
    if (following_event_ != nullptr) return true;
    event_pool_ = EventPool::Current();
    following_event_ = event_pool_->Pop();
    return following_event_ != nullptr;
}

mcError_t MacaCommand::LaunchWrapper(mcStream_t stream)
{
    mcError_t ret = Launch(stream);
    if (UNLIKELY(ret != mcSuccess)) return ret;

    // A completion event also covers all earlier work on the stream.
    if (following_event_ != nullptr) ret = Driver::EventRecord(following_event_, stream);
    return ret;
}

MacaKernelLaunchCommand::MacaKernelLaunchCommand(const void *func, dim3 num_blocks,
    dim3 block_dim, void **args, size_t shared_mem_bytes)
    : func_(func), num_blocks_(num_blocks), block_dim_(block_dim), args_(args),
      shared_mem_bytes_(shared_mem_bytes)
{
    auto layout = GetKernelParamLayout(func);
    if (!layout || (!args && !layout->sizes.empty()) || !num_blocks.x || !num_blocks.y
        || !num_blocks.z || !block_dim.x || !block_dim.y || !block_dim.z) {
        SetProps(preempt::kCommandPropertyBlockingSubmit);
        return;
    }
    for (size_t i = 0; i < layout->sizes.size(); ++i) {
        if (!args[i]) { SetProps(preempt::kCommandPropertyBlockingSubmit); return; }
    }
    size_t total = layout->sizes.empty() ? 0 : layout->offsets.back() + layout->sizes.back();
    param_data_.resize(total + layout->alignment);
    uintptr_t base = reinterpret_cast<uintptr_t>(param_data_.data());
    base = (base + layout->alignment - 1) & ~(uintptr_t(layout->alignment) - 1);
    param_ptrs_.reserve(layout->sizes.size());
    for (size_t i = 0; i < layout->sizes.size(); ++i) {
        param_ptrs_.push_back(reinterpret_cast<void *>(base + layout->offsets[i]));
        std::memcpy(param_ptrs_.back(), args[i], layout->sizes[i]);
    }
    args_ = param_ptrs_.empty() ? nullptr : param_ptrs_.data();
}

mcError_t MacaKernelLaunchCommand::Launch(mcStream_t stream)
{
    XDEBG("MacaKernelLaunchCommand(%p): func = %p, args = %p, stream = %p",
          this, func_, args_, stream);
    // Unknown layouts borrow caller storage until blocking submission returns.
    return Driver::LaunchKernel(func_, num_blocks_, block_dim_, args_,
                                shared_mem_bytes_, stream);
}

MacaModuleKernelLaunchCommand::MacaModuleKernelLaunchCommand(
    mcFunction_t function, unsigned int gdx, unsigned int gdy, unsigned int gdz,
    unsigned int bdx, unsigned int bdy, unsigned int bdz, unsigned int shared_mem_bytes,
    void **kernel_params, void **extra)
    : function_(function), gdx_(gdx), gdy_(gdy), gdz_(gdz), bdx_(bdx), bdy_(bdy), bdz_(bdz),
      shared_mem_bytes_(shared_mem_bytes), kernel_params_(kernel_params), extra_(extra)
{
    // Only the SDK's canonical packed descriptor has an explicit, reliable byte count.
    if (!kernel_params && extra && extra[0] == MC_LAUNCH_PARAM_BUFFER_POINTER
        && extra[2] == MC_LAUNCH_PARAM_BUFFER_SIZE && extra[3]
        && extra[4] == MC_LAUNCH_PARAM_END) {
        packed_size_ = *static_cast<const size_t *>(extra[3]);
        if (extra[1] || packed_size_ == 0) {
            packed_args_.resize(packed_size_ ? packed_size_ : 1);
            if (packed_size_) std::memcpy(packed_args_.data(), extra[1], packed_size_);
            owned_extra_[0] = MC_LAUNCH_PARAM_BUFFER_POINTER;
            owned_extra_[1] = packed_args_.data();
            owned_extra_[2] = MC_LAUNCH_PARAM_BUFFER_SIZE;
            owned_extra_[3] = &packed_size_;
            owned_extra_[4] = MC_LAUNCH_PARAM_END;
            extra_ = owned_extra_;
            return;
        }
    }
    SetProps(preempt::kCommandPropertyBlockingSubmit);
}

mcError_t MacaModuleKernelLaunchCommand::Launch(mcStream_t stream)
{
    XDEBG("MacaModuleKernelLaunchCommand(%p): function = %p, stream = %p",
          this, function_, stream);
    return Driver::ModuleLaunchKernel(function_, gdx_, gdy_, gdz_, bdx_, bdy_, bdz_,
                                      shared_mem_bytes_, stream, kernel_params_, extra_);
}

MacaEventResource::MacaEventResource(mcEvent_t handle, unsigned int creation_flags)
    : event(handle), flags(creation_flags)
{
    MACA_ASSERT(Driver::CtxGetCurrent(&context));
    MACA_ASSERT(Driver::GetDevice(&device));
}

MacaEventResource::~MacaEventResource()
{
    if (destroy && !retired) MACA_ASSERT(Driver::EventDestroy(event));
}

MacaEventRecordCommand::MacaEventRecordCommand(mcEvent_t event)
    : MacaEventRecordCommand(std::make_shared<MacaEventResource>(event)) {}

MacaEventRecordCommand::MacaEventRecordCommand(std::shared_ptr<MacaEventResource> resource)
    : event_(resource->event), resource_(resource)
{
    XASSERT(event_ != nullptr, "maca event should not be nullptr");
}

void MacaEventRecordCommand::Synchronize()
{
    std::lock_guard<std::mutex> lock(completion_mutex_);
    if (sealed_) return;
    MACA_ASSERT(Driver::EventSynchronize(event_));
    sealed_ = true;
}

mcError_t MacaEventRecordCommand::Query()
{
    if (sealed_) return mcSuccess;
    if (GetXQueueHandle() != 0 && GetState() < preempt::kCommandStateInFlight) return mcErrorNotReady;
    return Driver::EventQuery(event_);
}

mcError_t MacaEventRecordCommand::Seal()
{
    if (sealed_) return mcSuccess;
    if (GetXQueueHandle() != 0 && GetState() < preempt::kCommandStateInFlight) return mcErrorNotReady;
    mcError_t ret = Driver::EventQuery(event_);
    if (ret == mcSuccess) {
        std::lock_guard<std::mutex> lock(completion_mutex_);
        sealed_ = true;
    }
    return ret;
}

void MacaEventWaitCommand::BeforeLaunch()
{
    // Wait for the recorded generation outside the worker lock.
    if (event_record_command_) event_record_command_->Wait();
}

mcError_t MacaEventWaitCommand::Launch(mcStream_t stream)
{
    if (!event_) return mcSuccess; // BeforeLaunch has already satisfied the dependency.
    XDEBG("MacaEventWaitCommand(%p): stream = %p, event = %p, flags = %u",
          this, stream, event_, flags_);
    return Driver::StreamWaitEvent(stream, event_, flags_);
}
