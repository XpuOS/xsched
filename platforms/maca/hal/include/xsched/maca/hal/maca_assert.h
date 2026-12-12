#pragma once

#include "xsched/utils/log.h"
#include "xsched/utils/common.h"
#include "xsched/maca/hal/driver.h"

// Log the runtime error and terminate the process.
#define MACA_ASSERT(cmd)                                                      \
    do {                                                                      \
        mcError_t result_ = (cmd);                                            \
        if (UNLIKELY(result_ != mcSuccess)) {                                 \
            const char *str_ = xsched::maca::Driver::GetErrorString(result_); \
            XERRO("MACA error %d: %s", (int)result_, str_);                   \
        }                                                                     \
    } while (0);
