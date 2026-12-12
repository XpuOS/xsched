#include "xsched/maca/hal/kernel_param.h"
#include "xsched/maca/shim/shim.h"
#include "xsched/utils/symbol.h"

using namespace xsched::maca;

extern "C" {
EXPORT_C_FUNC void **__mcRegisterFatBinary(const void *wrapper)
{
    void **module = Driver::RegisterFatBinary(wrapper);
    RegisterKernelParamImage(module, wrapper);
    return module;
}

EXPORT_C_FUNC void __mcRegisterFunction(void **module, const void *host, char *device_function,
    const char *name, unsigned int limit, uint3 *tid, uint3 *bid, dim3 *block, dim3 *grid, int *warp)
{
    Driver::RegisterFunction(module, host, device_function, name, limit, tid, bid, block, grid, warp);
    RegisterKernelParamFunction(module, host, name);
}

EXPORT_C_FUNC void __mcUnregisterFatBinary(void **module)
{
    // Pinned registrations can still be referenced by queued commands; do not drain under loader locks.
    if (!UnregisterKernelParamImage(module)) Driver::UnregisterFatBinary(module);
}
}
