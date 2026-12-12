#include "xsched/maca/hal/kernel_param.h"
#include "xsched/maca/hal/kernel_param_decode.h"
#include "xsched/utils/log.h"

#include <dlfcn.h>

#include <algorithm>
#include <cstring>
#include <elf.h>
#include <link.h>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace xsched::maca
{
namespace
{
constexpr size_t kMaxImage = 256 * 1024 * 1024;
constexpr size_t kMaxParams = 256;
constexpr size_t kMaxParamBytes = 65536;

struct Invalid : std::runtime_error { Invalid(): std::runtime_error("unsupported MACA metadata") {} };

struct Bytes
{
    std::span<const unsigned char> data;
    size_t pos = 0;
    std::span<const unsigned char> Take(size_t n)
    {
        if (n > data.size() - pos) throw Invalid();
        auto result = data.subspan(pos, n);
        pos += n;
        return result;
    }
    uint64_t Big(size_t n)
    {
        uint64_t value = 0;
        for (auto byte : Take(n)) value = (value << 8) | byte;
        return value;
    }
    template<class T> T Pod()
    {
        T value;
        auto bytes = Take(sizeof(T));
        std::memcpy(&value, bytes.data(), sizeof(T));
        return value;
    }
};

struct Value
{
    enum Kind { Other, Number, String, Array, Map } kind = Other;
    uint64_t number = 0;
    std::string text;
    std::vector<Value> array;
    std::unordered_map<std::string, std::unique_ptr<Value>> map;
    const Value &At(const char *key) const
    {
        auto it = map.find(key);
        if (kind != Map || it == map.end()) throw Invalid();
        return *it->second;
    }
    uint64_t Num() const { if (kind != Number) throw Invalid(); return number; }
    const std::string &Str() const { if (kind != String) throw Invalid(); return text; }
};

Value Unpack(Bytes &bytes, size_t &budget, unsigned depth = 0)
{
    if (!budget || depth > 16) throw Invalid();
    --budget;
    auto tag = bytes.Big(1);
    Value v;
    size_t count = 0;
    if (tag <= 0x7f) { v.kind = Value::Number; v.number = tag; return v; }
    if (tag >= 0xa0 && tag <= 0xbf) { v.kind = Value::String; count = tag & 31; }
    else if (tag >= 0x90 && tag <= 0x9f) { v.kind = Value::Array; count = tag & 15; }
    else if (tag >= 0x80 && tag <= 0x8f) { v.kind = Value::Map; count = tag & 15; }
    else if (tag >= 0xcc && tag <= 0xcf) {
        v.kind = Value::Number; v.number = bytes.Big(size_t(1) << (tag - 0xcc)); return v;
    } else if (tag >= 0xd0 && tag <= 0xd3) {
        size_t n = size_t(1) << (tag - 0xd0);
        v.number = bytes.Big(n);
        if (!(v.number & (uint64_t(1) << (n * 8 - 1)))) v.kind = Value::Number;
        return v;
    } else if (tag == 0xd9 || tag == 0xda || tag == 0xdb) {
        v.kind = Value::String; count = bytes.Big(size_t(1) << (tag - 0xd9));
    } else if (tag == 0xdc || tag == 0xdd) {
        v.kind = Value::Array; count = bytes.Big(tag == 0xdc ? 2 : 4);
    } else if (tag == 0xde || tag == 0xdf) {
        v.kind = Value::Map; count = bytes.Big(tag == 0xde ? 2 : 4);
    } else if (tag == 0xca || tag == 0xcb) {
        bytes.Take(tag == 0xca ? 4 : 8); return v;
    } else if (tag >= 0xc4 && tag <= 0xc6) {
        bytes.Take(bytes.Big(size_t(1) << (tag - 0xc4))); return v;
    } else if (tag == 0xc0 || tag == 0xc2 || tag == 0xc3 || tag >= 0xe0) return v;
    else throw Invalid();
    if (v.kind == Value::String) {
        auto text = bytes.Take(count);
        v.text.assign(reinterpret_cast<const char *>(text.data()), text.size());
    } else {
        if (count > budget) throw Invalid();
        for (size_t i = 0; i < count; ++i) {
            if (v.kind == Value::Array) v.array.push_back(Unpack(bytes, budget, depth + 1));
            else {
                auto key = Unpack(bytes, budget, depth + 1).Str();
                auto item = Unpack(bytes, budget, depth + 1);
                if (!v.map.emplace(key, std::make_unique<Value>(std::move(item))).second) throw Invalid();
            }
        }
    }
    return v;
}

KernelParamLayouts Metadata(std::span<const unsigned char> data)
{
    Bytes bytes{data};
    size_t budget = 1000000;
    auto root = Unpack(bytes, budget);
    if (bytes.pos != data.size()) throw Invalid();
    const auto &version = root.At("macahca.version");
    if (version.kind != Value::Array || version.array.size() != 2
        || version.array[0].Num() != 1 || version.array[1].Num() != 0) throw Invalid();
    const auto &kernels = root.At("macahca.kernels");
    if (kernels.kind != Value::Array) throw Invalid();
    KernelParamLayouts result;
    for (const auto &kernel : kernels.array) {
        KernelParamLayout layout;
        const auto &args = kernel.At(".args");
        size_t total = kernel.At(".kernarg_size_bytes").Num();
        layout.alignment = kernel.At(".kernarg_align_bytes").Num();
        if (args.kind != Value::Array || total > kMaxParamBytes || !layout.alignment
            || layout.alignment > 4096 || (layout.alignment & (layout.alignment - 1))) throw Invalid();
        size_t end = 0;
        bool hidden = false;
        for (const auto &arg : args.array) {
            const auto &kind = arg.At(".arg_param_pass").Str();
            size_t size = arg.At(".arg_size_bytes").Num();
            size_t offset = arg.At(".arg_offset_bytes").Num();
            if (kind == "hidden_global_offset_x" || kind == "hidden_global_offset_y"
                || kind == "hidden_global_offset_z" || kind == "hidden_none"
                || kind == "hidden_multigrid_sync_arg" || kind == "hidden_gridsync"
                || kind == "hidden_device_runtime_info_addr") {
                if (size != 8) throw Invalid();
                hidden = true;
                continue;
            }
            if (!size || offset < end || offset > total || size > total - offset) throw Invalid();
            end = offset + size;
            if (hidden || (kind != "global_buffer" && kind != "by_value")
                || (kind == "global_buffer" && size != sizeof(void *))
                || layout.sizes.size() >= kMaxParams) throw Invalid();
            layout.sizes.push_back(size);
            layout.offsets.push_back(offset);
        }
        if (!result.emplace(kernel.At(".name").Str(), std::move(layout)).second) throw Invalid();
    }
    return result;
}

KernelParamLayouts Image(std::span<const unsigned char> data)
{
    Bytes bytes{data};
    auto elf = bytes.Pod<Elf64_Ehdr>();
    if (std::memcmp(elf.e_ident, ELFMAG, SELFMAG) || elf.e_ident[EI_CLASS] != ELFCLASS64
        || elf.e_ident[EI_DATA] != ELFDATA2LSB || elf.e_machine != 253
        || elf.e_ident[EI_ABIVERSION] != 1 || elf.e_shentsize != sizeof(Elf64_Shdr)
        || !elf.e_shnum || elf.e_shoff > data.size()) throw Invalid();
    bytes.pos = elf.e_shoff;
    auto table = bytes.Take(size_t(elf.e_shnum) * sizeof(Elf64_Shdr));
    Bytes sections{table};
    KernelParamLayouts result;
    bool found = false;
    for (unsigned i = 0; i < elf.e_shnum; ++i) {
        auto section = sections.Pod<Elf64_Shdr>();
        if (section.sh_type != SHT_NOTE) continue;
        if (section.sh_offset > data.size() || section.sh_size > data.size() - section.sh_offset) throw Invalid();
        Bytes notes{data.subspan(section.sh_offset, section.sh_size)};
        while (notes.pos < notes.data.size()) {
            auto note = notes.Pod<Elf64_Nhdr>();
            auto name = notes.Take(note.n_namesz);
            notes.Take((4 - note.n_namesz % 4) % 4);
            auto desc = notes.Take(note.n_descsz);
            notes.Take((4 - note.n_descsz % 4) % 4);
            if (name.size() == 6 && std::memcmp(name.data(), "MetaX\0", 6) == 0 && note.n_type == 48) {
                auto current = Metadata(desc);
                for (auto &[key, value] : current) {
                    if (!result.emplace(key, std::move(value)).second) throw Invalid();
                }
                found = true;
            }
        }
    }
    if (!found) throw Invalid();
    return result;
}

size_t Readable(const void *ptr, bool main_only = false)
{
    struct Range { uintptr_t address; size_t size; bool main_only; }
        range{reinterpret_cast<uintptr_t>(ptr), 0, main_only};
    dl_iterate_phdr([](dl_phdr_info *info, size_t, void *opaque) {
        auto &r = *static_cast<Range *>(opaque);
        if (r.main_only && info->dlpi_name && info->dlpi_name[0]) return 0;
        for (unsigned i = 0; i < info->dlpi_phnum; ++i) {
            const auto &ph = info->dlpi_phdr[i];
            uintptr_t begin = info->dlpi_addr + ph.p_vaddr;
            if (ph.p_type == PT_LOAD && (ph.p_flags & PF_R) && r.address >= begin
                && r.address - begin < ph.p_memsz) {
                r.size = std::min<size_t>(ph.p_memsz - (r.address - begin), kMaxImage);
                return 1;
            }
        }
        return 0;
    }, &range);
    return range.size;
}

struct ExecutableRange { uintptr_t begin, end; };

std::vector<ExecutableRange> ExecutableRanges(const link_map *owner)
{
    struct Search {
        const link_map *owner;
        std::vector<ExecutableRange> ranges;
        bool valid = false;
    } search{owner, {}, false};
    dl_iterate_phdr([](dl_phdr_info *info, size_t, void *opaque) {
        auto &s = *static_cast<Search *>(opaque);
        if (info->dlpi_addr != s.owner->l_addr) return 0;
        try {
            constexpr auto max = std::numeric_limits<uintptr_t>::max();
            for (unsigned i = 0; i < info->dlpi_phnum; ++i) {
                const auto &ph = info->dlpi_phdr[i];
                if (ph.p_type != PT_LOAD || !(ph.p_flags & PF_X) || !ph.p_memsz) continue;
                if (ph.p_vaddr > max - info->dlpi_addr) return 1;
                const uintptr_t begin = info->dlpi_addr + ph.p_vaddr;
                if (ph.p_memsz > max - begin) return 1;
                s.ranges.push_back({begin, begin + ph.p_memsz});
            }
            s.valid = !s.ranges.empty();
        } catch (...) {
            s.valid = false;
        }
        return 1;
    }, &search);
    if (!search.valid) search.ranges.clear();
    return std::move(search.ranges);
}

struct Registry
{
    std::mutex mutex;
    struct RegisteredImage {
        KernelParamLayouts layouts;
        std::vector<ExecutableRange> executable;
        void *pin = nullptr;
        bool retired = false;
    };
    std::unordered_map<void **, RegisteredImage> images;
    struct Function { void **module; std::shared_ptr<const KernelParamLayout> layout; };
    std::unordered_map<const void *, Function> functions;
};
Registry &State()
{
    // Compiler unregister callbacks may run after ordinary static destructors.
    static auto *state = new Registry;
    return *state;
}
// A failed registration leaves only this fat-binary bundle without snapshot layouts.
void WarnSnapshotFallback(bool main_image, const char *image, const char *reason)
{
    XWARN("MACA argument snapshot unavailable for a fat-binary bundle: %s", reason);
    XWARN("  owning object: %s", main_image ? "the main executable" : (image ? image : "<unknown DSO>"));
    XWARN("  managed mcLaunchKernel calls for this bundle borrow arguments and wait for dispatch.");
    XWARN("  other bundles in the same object are unaffected.");
}

bool KnownTarget(std::string_view target, bool extended)
{
    constexpr std::string_view prefix = "maca-mxc-metax-macahca--";
    if (!target.starts_with(prefix)) return false;
    auto arch = target.substr(prefix.size());
    return arch == "xcore1000" || (extended && (arch == "xcore1089"
        || arch == "xcore1500" || arch == "xcore1501" || arch == "xcore1600"));
}
} // namespace

bool ParseKernelParamBundle(std::span<const unsigned char> data, KernelParamLayouts &layouts,
                            bool extended)
{
    layouts.clear();
    try {
        std::vector<unsigned char> decoded;
        if (data.size() >= 4 && std::memcmp(data.data(), "CCOB", 4) == 0) {
            if (!extended || !DecodeKernelParamImage(data, decoded)) return false;
            data = decoded;
        }
        Bytes bytes{data};
        constexpr std::string_view magic = "__CLANG_OFFLOAD_BUNDLE__";
        auto prefix = bytes.Take(magic.size());
        if (std::memcmp(prefix.data(), magic.data(), magic.size())) return false;
        size_t count = bytes.Pod<uint64_t>();
        if (!count || count > 64) return false;
        // Read every descriptor and validate bounds, targets and ranges before
        // any expensive image parse, so a malformed bundle is rejected without decoding it.
        std::vector<std::pair<size_t, size_t>> images;
        std::vector<std::pair<size_t, size_t>> ranges;
        for (size_t i = 0; i < count; ++i) {
            size_t offset = bytes.Pod<uint64_t>(), size = bytes.Pod<uint64_t>();
            size_t length = bytes.Pod<uint64_t>();
            auto id = bytes.Take(length);
            std::string_view target(reinterpret_cast<const char *>(id.data()), id.size());
            if (offset > data.size() || size > data.size() - offset) throw Invalid();
            if (size) ranges.emplace_back(offset, offset + size);
            if (target == "host-x86_64-unknown-linux-gnu" && size == 0) continue;
            if (target.ends_with("-bc")) {
                if (!KnownTarget(target.substr(0, target.size() - 3), extended)) throw Invalid();
                continue;
            }
            if (!KnownTarget(target, extended) || !size) throw Invalid();
            images.emplace_back(offset, size);
        }
        std::sort(ranges.begin(), ranges.end());
        size_t end = bytes.pos;
        for (auto [begin, limit] : ranges) {
            if (begin < end) throw Invalid();
            end = limit;
        }
        if (images.empty()) throw Invalid();
        // Parse the device images; their layouts must agree.
        bool found = false;
        for (auto [offset, size] : images) {
            auto current = Image(data.subspan(offset, size));
            if (found && current != layouts) throw Invalid();
            layouts = std::move(current);
            found = true;
        }
        return true;
    } catch (const std::exception &) {
        layouts.clear();
        return false;
    }
}

void RegisterKernelParamImage(void **module, const void *wrapper)
{
    if (!module) return;

    const bool main_image = Readable(wrapper, true) >= 24;
    Dl_info owner{};
    const char *image = nullptr;
    if (!main_image && dladdr(wrapper, &owner) != 0 && owner.dli_fname && owner.dli_fname[0]) {
        image = owner.dli_fname;
    }

    if (Readable(wrapper) < 24) {
        WarnSnapshotFallback(main_image, image, "the registration wrapper is unreadable");
        return;
    }

    struct Wrapper { uint32_t magic, version; const unsigned char *data; const void *unused; } value;
    std::memcpy(&value, wrapper, sizeof(value));
    if (value.magic != 0x4d414341 || value.version != 1 || value.unused) {
        WarnSnapshotFallback(main_image, image, "the registration wrapper is not supported");
        return;
    }

    if (!main_image) {
        Dl_info image_owner{};
        if (!image || dladdr(value.data, &image_owner) == 0
            || image_owner.dli_fbase != owner.dli_fbase) {
            WarnSnapshotFallback(main_image, image, "the kernel image is not owned by this module");
            return;
        }
    }

    const size_t size = Readable(value.data, main_image);
    if (size == 0) {
        WarnSnapshotFallback(main_image, image, "the kernel image is unreadable");
        return;
    }

    KernelParamLayouts layouts;
    if (!ParseKernelParamBundle({value.data, size}, layouts, !main_image)) {
        WarnSnapshotFallback(main_image, image,
                             "the offload bundle or its argument container is not supported");
        return;
    }

    void *pin = nullptr;
    std::vector<ExecutableRange> executable;
    if (!main_image) {
        // Snapshot layouts are keyed by host stub addresses, so a DSO that is snapshotted is
        // retained together with its native registrations until the process exits.
        // Never dlclose here or wait for workers under a loader/unregister callback.
        pin = dlopen(owner.dli_fname, RTLD_LAZY | RTLD_NOLOAD | RTLD_NODELETE);
        link_map *map = nullptr;
        if (!pin || dlinfo(pin, RTLD_DI_LINKMAP, &map) != 0 || !map
            || reinterpret_cast<void *>(map->l_addr) != owner.dli_fbase) {
            WarnSnapshotFallback(main_image, image, "the DSO could not be pinned");
            return;
        }
        // Pinned mappings cannot unload; executable ranges preserve ownership without
        // scanning the DSO symbol table for every registered host function.
        executable = ExecutableRanges(map);
        static const bool warned = [] {
            XWARN("MACA pinned DSO parameter snapshots retain libraries and native registrations "
                  "until process exit");
            return true;
        }();
        (void)warned;
    }

    auto &state = State();
    std::lock_guard lock(state.mutex);
    // A retired pinned registration must never be rebound to another generation.
    if (state.images.contains(module)) return;
    state.images.emplace(module, Registry::RegisteredImage{std::move(layouts),
        std::move(executable), pin, false});
}

void RegisterKernelParamFunction(void **module, const void *function, const char *name)
{
    if (!name) return;
    // Loader inspection stays outside the registry lock, as in RegisterKernelParamImage.
    // A main-image host stub must live in the main executable; one interposed into an
    // unloadable DSO must not receive a snapshot layout.
    const bool in_main = Readable(function, true) > 0;
    auto &state = State();
    std::lock_guard lock(state.mutex);
    state.functions.erase(function);
    auto image = state.images.find(module);
    if (image == state.images.end() || image->second.retired) return;
    if (image->second.pin) {
        const auto address = reinterpret_cast<uintptr_t>(function);
        const auto &ranges = image->second.executable;
        if (!std::any_of(ranges.begin(), ranges.end(), [address](const auto &range) {
            return address >= range.begin && address < range.end;
        })) return;
    } else if (!in_main) {
        return;
    }
    auto layout = image->second.layouts.find(name);
    if (layout == image->second.layouts.end()) return;
    state.functions.emplace(function, Registry::Function{module,
        std::make_shared<KernelParamLayout>(layout->second)});
}

bool UnregisterKernelParamImage(void **module)
{
    auto &state = State();
    std::lock_guard lock(state.mutex);
    std::erase_if(state.functions, [module](const auto &entry) { return entry.second.module == module; });
    auto image = state.images.find(module);
    if (image != state.images.end() && image->second.pin) {
        image->second.retired = true;
        return true;
    }
    state.images.erase(module);
    return false;
}

std::shared_ptr<const KernelParamLayout> GetKernelParamLayout(const void *function)
{
    auto &state = State();
    std::lock_guard lock(state.mutex);
    auto it = state.functions.find(function);
    return it == state.functions.end() ? nullptr : it->second.layout;
}
} // namespace xsched::maca
