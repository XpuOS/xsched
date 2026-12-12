#pragma once

#include "xsched/types.h"
#include "xsched/maca/hal/maca.h"

namespace xsched::maca
{

inline HwQueueHandle GetHwQueueHandle(mcStream_t stream)
{
    return (HwQueueHandle)stream;
}

} // namespace xsched::maca
