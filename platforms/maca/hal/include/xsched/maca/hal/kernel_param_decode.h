#pragma once

#include <span>
#include <vector>

namespace xsched::maca
{

// Decode only the verified MACA 3.7.2 CCOB v3 / Zstandard representation.
// Input may extend past the header-declared container into its readable mapping;
// only that container is consumed. On success, output contains exactly the
// decoded bytes. Unsupported/malformed input or unavailable optional libraries
// returns false and leaves output empty. Input must not alias output storage.
// First use may enter the dynamic loader; do not hold registry/worker locks.
bool DecodeKernelParamImage(std::span<const unsigned char> input,
                            std::vector<unsigned char> &output);

} // namespace xsched::maca
