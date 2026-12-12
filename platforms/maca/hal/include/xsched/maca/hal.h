#pragma once

#include "xsched/types.h"

typedef struct MCstream_st *mcStream_t;

#ifdef __cplusplus
extern "C" {
#endif

/// Register an application-created, non-default stream as an XSched hardware queue.
XResult MacaQueueCreate(HwQueueHandle *hwq, mcStream_t stream);

#ifdef __cplusplus
}
#endif
