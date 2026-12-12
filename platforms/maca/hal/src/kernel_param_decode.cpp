#include "xsched/maca/hal/kernel_param_decode.h"

#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>

namespace xsched::maca
{
namespace
{
constexpr size_t kHeaderBytes = 32;
constexpr uint64_t kMaxImageBytes = 256ULL * 1024 * 1024;

// Decode explicitly: CCOB integers are little-endian and may be unaligned.
uint64_t Little(const unsigned char *bytes, size_t count)
{
    uint64_t value = 0;
    for (size_t i = 0; i < count; ++i) value |= uint64_t(bytes[i]) << (8 * i);
    return value;
}

// CCOB uses MD5 as a format checksum, not authentication. Keep it local: loading
// a process-wide libcrypto here can preempt the application's OpenSSL dependency.
uint64_t ImageChecksum(std::span<const unsigned char> bytes)
{
    constexpr uint32_t constants[64] = {
        0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee,
        0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
        0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be,
        0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
        0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa,
        0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
        0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed,
        0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
        0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c,
        0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
        0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05,
        0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
        0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039,
        0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
        0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1,
        0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391,
    };
    constexpr unsigned shifts[4][4] = {
        {7, 12, 17, 22}, {5, 9, 14, 20}, {4, 11, 16, 23}, {6, 10, 15, 21},
    };
    std::array<uint32_t, 4> state{0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476};
    auto block = [&](const unsigned char *data) {
        uint32_t words[16];
        for (unsigned i = 0; i < 16; ++i) words[i] = static_cast<uint32_t>(Little(data + 4 * i, 4));
        auto [a, b, c, d] = state;
        for (unsigned i = 0; i < 64; ++i) {
            uint32_t value;
            unsigned index;
            if (i < 16) { value = (b & c) | (~b & d); index = i; }
            else if (i < 32) { value = (d & b) | (~d & c); index = (5 * i + 1) % 16; }
            else if (i < 48) { value = b ^ c ^ d; index = (3 * i + 5) % 16; }
            else { value = c ^ (b | ~d); index = (7 * i) % 16; }
            const uint32_t next = b + std::rotl(a + value + constants[i] + words[index],
                                               shifts[i / 16][i % 4]);
            a = d;
            d = c;
            c = b;
            b = next;
        }
        state[0] += a;
        state[1] += b;
        state[2] += c;
        state[3] += d;
    };
    const uint64_t bits = static_cast<uint64_t>(bytes.size()) * 8;
    while (bytes.size() >= 64) {
        block(bytes.data());
        bytes = bytes.subspan(64);
    }
    std::array<unsigned char, 128> tail{};
    if (!bytes.empty()) std::memcpy(tail.data(), bytes.data(), bytes.size());
    tail[bytes.size()] = 0x80;
    const size_t padded = bytes.size() < 56 ? 64 : 128;
    for (unsigned i = 0; i < 8; ++i) tail[padded - 8 + i] = static_cast<unsigned char>(bits >> (8 * i));
    block(tail.data());
    if (padded == 128) block(tail.data() + 64);
    return uint64_t(state[0]) | (uint64_t(state[1]) << 32);
}

struct DecoderApis
{
    using FrameContentSize = unsigned long long (*)(const void *, size_t);
    using FrameCompressedSize = size_t (*)(const void *, size_t);
    using Decompress = size_t (*)(void *, size_t, const void *, size_t);
    using IsError = unsigned (*)(size_t);

    void *zstd;
    FrameContentSize frame_content_size;
    FrameCompressedSize frame_compressed_size;
    Decompress decompress;
    IsError is_error;

    bool Available() const
    {
        return frame_content_size && frame_compressed_size && decompress && is_error;
    }
};

const DecoderApis *Apis()
{
    // Constant-initialized, trivially destructible storage. Never wait on another
    // initializer: it may be waiting for the loader lock held by this caller.
    // Concurrent/reentrant first use safely falls back instead of introducing a
    // static-initialization-guard / loader-lock inversion.
    static DecoderApis apis{};
    static std::atomic<unsigned> state{0}; // 0: new, 1: loading, 2: ready, 3: unavailable
    unsigned status = state.load(std::memory_order_acquire);
    if (status == 2) return &apis;
    if (status != 0) return nullptr;
    unsigned expected = 0;
    if (!state.compare_exchange_strong(expected, 1, std::memory_order_acq_rel)) return nullptr;

    // Handles intentionally remain open for process lifetime, even on partial
    // failure. No dlclose or library cleanup may run from unregister callbacks.
    apis.zstd = dlopen("libzstd.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (apis.zstd) {
        apis.frame_content_size = reinterpret_cast<DecoderApis::FrameContentSize>(
            dlsym(apis.zstd, "ZSTD_getFrameContentSize"));
        apis.frame_compressed_size = reinterpret_cast<DecoderApis::FrameCompressedSize>(
            dlsym(apis.zstd, "ZSTD_findFrameCompressedSize"));
        apis.decompress = reinterpret_cast<DecoderApis::Decompress>(
            dlsym(apis.zstd, "ZSTD_decompress"));
        apis.is_error = reinterpret_cast<DecoderApis::IsError>(
            dlsym(apis.zstd, "ZSTD_isError"));
    }
    const bool available = apis.Available();
    state.store(available ? 2U : 3U, std::memory_order_release);
    return available ? &apis : nullptr;
}
} // namespace

bool DecodeKernelParamImage(std::span<const unsigned char> input,
                            std::vector<unsigned char> &output)
{
    output.clear();
    try {
        if (input.size() < kHeaderBytes || std::memcmp(input.data(), "CCOB", 4) != 0
            || Little(input.data() + 4, 2) != 3 || Little(input.data() + 6, 2) != 1) return false;

        // MACA 3.7.2 v3: total container bytes (including this header), decoded
        // bytes, then the low 64 bits of the MD5 digest, all little-endian.
        const uint64_t encoded_size = Little(input.data() + 8, 8);
        const uint64_t decoded_size = Little(input.data() + 16, 8);
        const uint64_t checksum = Little(input.data() + 24, 8);
        if (encoded_size <= kHeaderBytes || encoded_size > kMaxImageBytes
            || encoded_size > input.size() || !decoded_size || decoded_size > kMaxImageBytes) return false;

        const auto payload = input.subspan(kHeaderBytes, size_t(encoded_size) - kHeaderBytes);
        // Require an ordinary Zstandard frame, not a skippable frame.
        if (payload.size() < 4 || Little(payload.data(), 4) != 0xfd2fb528U) return false;
        const auto *apis = Apis();
        if (!apis) return false;
        const size_t frame_size = apis->frame_compressed_size(payload.data(), payload.size());
        if (apis->is_error(frame_size) || frame_size != payload.size()) return false;
        // UNKNOWN/ERROR are unsigned sentinel values above the capped size and
        // therefore cannot compare equal. Reject frames without a declared size.
        if (apis->frame_content_size(payload.data(), payload.size()) != decoded_size) return false;

        // One-shot decompression uses the bounded output as its history; unlike
        // streaming, it needs no separate attacker-sized window allocation.
        std::vector<unsigned char> decoded(static_cast<size_t>(decoded_size));
        const size_t actual = apis->decompress(decoded.data(), decoded.size(),
                                               payload.data(), payload.size());
        if (apis->is_error(actual) || actual != decoded.size()) return false;

        if (ImageChecksum(decoded) != checksum) return false;

        output.swap(decoded);
        return true;
    } catch (...) {
        // Allocation failure or any optional-decoder exception is not a launch
        // error: no layout is published and the caller keeps BlockingSubmit.
        output.clear();
        return false;
    }
}
} // namespace xsched::maca
