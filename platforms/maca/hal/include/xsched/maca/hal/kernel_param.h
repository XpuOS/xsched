#pragma once

#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace xsched::maca
{

struct KernelParamLayout
{
    std::vector<size_t> sizes;
    std::vector<size_t> offsets;
    size_t alignment = 1;
    bool operator==(const KernelParamLayout &) const = default;
};
using KernelParamLayouts = std::unordered_map<std::string, KernelParamLayout>;

// Unknown or inconsistent images must keep the borrowed-parameter blocking path.
bool ParseKernelParamBundle(std::span<const unsigned char> data, KernelParamLayouts &layouts,
                            bool extended = false);
void RegisterKernelParamImage(void **module, const void *wrapper);
void RegisterKernelParamFunction(void **module, const void *function, const char *name);
// True means a process-lifetime pin still owns this native registration.
bool UnregisterKernelParamImage(void **module);
std::shared_ptr<const KernelParamLayout> GetKernelParamLayout(const void *function);

} // namespace xsched::maca
