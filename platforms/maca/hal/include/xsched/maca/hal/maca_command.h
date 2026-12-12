#pragma once

#include <memory>
#include <atomic>
#include <mutex>
#include <cstddef>

#include "xsched/preempt/hal/hw_command.h"
#include "xsched/maca/hal/maca.h"
#include "xsched/maca/hal/driver.h"
#include "xsched/maca/hal/event_pool.h"
#include "xsched/maca/hal/maca_assert.h"

namespace xsched::maca
{

// Store command arguments by value; append the native stream at launch.
#define MACA_COMMAND(name, base, func, ...)                                    \
    class name : public base                                                   \
    {                                                                          \
    public:                                                                    \
        name(FOR_EACH_PAIR_COMMA(DECLARE_PARAM, __VA_ARGS__))                  \
            : base(), FOR_EACH_PAIR_COMMA(DECLARE_COPY_PRIVATE_ARG, __VA_ARGS__) {} \
        virtual ~name() = default;                                             \
    private:                                                                   \
        FOR_EACH_PAIR_SEMICOLON(DECLARE_PRIVATE_PARAM, __VA_ARGS__)            \
        virtual mcError_t Launch(mcStream_t stream) override                   \
        { return func(FOR_EACH_PAIR_COMMA(DECLARE_PRIVATE_ARG, __VA_ARGS__), stream); } \
    };

class MacaCommand : public preempt::HwCommand
{
public:
    MacaCommand(): HwCommand(preempt::kCommandPropertyNone) {}
    MacaCommand(preempt::XCommandProperties props): HwCommand(props) {}
    virtual ~MacaCommand();

    virtual void Synchronize() override;

    virtual bool Synchronizable() override;

    virtual bool EnableSynchronization() override;

    // Submit the native operation and record its completion event if enabled.
    mcError_t LaunchWrapper(mcStream_t stream);

private:
    virtual mcError_t Launch(mcStream_t stream) = 0;

    mcEvent_t following_event_ = nullptr;
    std::shared_ptr<EventPool> event_pool_;
};

// Without a verified layout, blocking submission keeps borrowed arguments alive.
class MacaKernelLaunchCommand final : public MacaCommand
{
public:
    MacaKernelLaunchCommand(const void *func, dim3 num_blocks, dim3 block_dim,
                            void **args, size_t shared_mem_bytes);
    virtual ~MacaKernelLaunchCommand() = default;

private:
    virtual mcError_t Launch(mcStream_t stream) override;
    const void * const func_;
    const dim3 num_blocks_;
    const dim3 block_dim_;
    void **args_;
    const size_t shared_mem_bytes_;
    std::vector<unsigned char> param_data_;
    std::vector<void *> param_ptrs_;
};

// Canonical packed module arguments can be copied; other layouts block on submission.
class MacaModuleKernelLaunchCommand final : public MacaCommand
{
public:
    MacaModuleKernelLaunchCommand(mcFunction_t function,
                                  unsigned int gdx, unsigned int gdy, unsigned int gdz,
                                  unsigned int bdx, unsigned int bdy, unsigned int bdz,
                                  unsigned int shared_mem_bytes,
                                  void **kernel_params, void **extra);
    virtual ~MacaModuleKernelLaunchCommand() = default;

private:
    virtual mcError_t Launch(mcStream_t stream) override;
    mcFunction_t const function_;
    const unsigned int gdx_, gdy_, gdz_;
    const unsigned int bdx_, bdy_, bdz_;
    const unsigned int shared_mem_bytes_;
    void ** const kernel_params_;
    void **extra_;
    std::vector<unsigned char> packed_args_;
    size_t packed_size_ = 0;
    void *owned_extra_[5] = {};
};

// The shim stages pageable host buffers outside the worker lock.
class MacaMemoryCommand : public MacaCommand
{
public:
    MacaMemoryCommand(): MacaCommand() {}
    virtual ~MacaMemoryCommand() = default;
};

class MacaMemcpyAsyncCommand final : public MacaMemoryCommand
{
public:
    MacaMemcpyAsyncCommand(void *dst, const void *src, size_t count, mcMemcpyKind kind)
        : dst_(dst), src_(src), count_(count), kind_(kind) {}
private:
    mcError_t Launch(mcStream_t stream) override
    { return Driver::MemcpyAsync(dst_, src_, count_, kind_, stream); }
    void *const dst_;
    const void *const src_;
    const size_t count_;
    const mcMemcpyKind kind_;
};

class MacaMallocAsyncCommand final : public MacaCommand
{
public:
    MacaMallocAsyncCommand(void **ptr, size_t size, mcMemPool_t pool, bool from_pool)
        : MacaCommand(preempt::kCommandPropertyBlockingSubmit), ptr_(ptr), size_(size),
          pool_(pool), from_pool_(from_pool) {}
    mcError_t Result() const { return result_; }
private:
    mcError_t Launch(mcStream_t stream) override
    {
        // Blocking submit keeps the output pointer alive until the native call returns.
        result_ = from_pool_ ? Driver::MallocFromPoolAsync(ptr_, size_, pool_, stream)
                            : Driver::MallocAsync(ptr_, size_, stream);
        // Allocation errors remain caller-visible; other command failures stay fatal.
        return mcSuccess;
    }
    void **const ptr_;
    const size_t size_;
    const mcMemPool_t pool_;
    const bool from_pool_;
    mcError_t result_ = mcSuccess;
};

MACA_COMMAND(MacaMemsetAsyncCommand, MacaMemoryCommand, Driver::MemsetAsync,
             void *, dst, int, value, size_t, size_bytes);
MACA_COMMAND(MacaMemsetD32AsyncCommand, MacaMemoryCommand, Driver::MemsetD32Async,
             mcDeviceptr_t, dst, unsigned int, value, size_t, count);
MACA_COMMAND(MacaFreeAsyncCommand, MacaMemoryCommand, Driver::FreeAsync, void *, ptr);

struct MacaEventResource
{
    MacaEventResource(mcEvent_t handle, unsigned int creation_flags = 0);
    ~MacaEventResource();
    const mcEvent_t event;
    const unsigned int flags;
    mcCtx_t context = nullptr;
    int device = 0;
    std::atomic<bool> destroy{false};
    std::atomic<bool> retired{false};
};

class MacaEventRecordCommand : public MacaCommand
{
public:
    MacaEventRecordCommand(mcEvent_t event);
    MacaEventRecordCommand(std::shared_ptr<MacaEventResource> resource);
    virtual ~MacaEventRecordCommand() = default;

    virtual void Synchronize() override;
    mcError_t Seal();
    mcError_t Query();
    std::shared_ptr<MacaEventResource> GetResource() const { return resource_; }
    virtual bool Synchronizable() override { return true; }
    virtual bool EnableSynchronization() override { return true; }

    void DestroyEvent() { resource_->destroy = true; }

protected:
    mcEvent_t event_;

private:
    virtual mcError_t Launch(mcStream_t stream) override
    {
        return Driver::EventRecord(event_, stream);
    }
    const std::shared_ptr<MacaEventResource> resource_;
    std::mutex completion_mutex_;
    std::atomic<bool> sealed_{false};
};

class MacaEventRecordWithFlagsCommand : public MacaEventRecordCommand
{
public:
    MacaEventRecordWithFlagsCommand(mcEvent_t event, unsigned int flags)
        : MacaEventRecordCommand(event), flags_(flags) {}
    MacaEventRecordWithFlagsCommand(std::shared_ptr<MacaEventResource> resource, unsigned int flags)
        : MacaEventRecordCommand(resource), flags_(flags) {}
    virtual ~MacaEventRecordWithFlagsCommand() = default;

private:
    virtual mcError_t Launch(mcStream_t stream) override
    {
        return Driver::EventRecordWithFlags(event_, stream, flags_);
    }
    const unsigned int flags_;
};

class MacaEventWaitCommand : public MacaCommand
{
public:
    MacaEventWaitCommand(mcEvent_t event, unsigned int flags)
        : event_(event), event_record_command_(nullptr), flags_(flags) {}
    MacaEventWaitCommand(std::shared_ptr<MacaEventRecordCommand> event_cmd, unsigned int flags)
        : event_(nullptr), event_record_command_(event_cmd), flags_(flags) {}
    virtual ~MacaEventWaitCommand() = default;

    virtual void BeforeLaunch() override;

private:
    virtual mcError_t Launch(mcStream_t stream) override;
    const mcEvent_t event_;
    const std::shared_ptr<MacaEventRecordCommand> event_record_command_;
    const unsigned int flags_;
};

class MacaHostFuncCommand final : public MacaCommand
{
public:
    MacaHostFuncCommand(mcHostFn_t fn, void *user_data): fn_(fn), user_data_(user_data) {}
    virtual ~MacaHostFuncCommand() = default;

private:
    virtual mcError_t Launch(mcStream_t stream) override
    { return Driver::LaunchHostFunc(stream, fn_, user_data_); }
    const mcHostFn_t fn_;
    void * const user_data_;
};

} // namespace xsched::maca
