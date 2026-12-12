// This software contains source code provided by Metax Integrated Circuits (Shanghai) Co., Ltd.
// Source: MXMACA SDK 3.7.2.0 (consolidated from mcr/mc_runtime_api.h, mcr/mc_runtime_types.h,
// mcr/maca.h, mcc/mcc_global.h, mcc/mcc_entry.h, common/__clang_maca_base_type.h, and uint3
// from common/__clang_maca_vector_types.h).
// Excluded non-scheduling SDK modules: remaining vector types, texture/surface/channel
// wrappers, profiler APIs, mc_typedef.h PFN aliases, C++ template overloads, device-only
// macros, and Doxygen comments. Core runtime types, enums, flags, and C APIs preserve exact
// SDK ABI layout. See THIRD_PARTY_NOTICES.md.

#ifndef __INCLUDE_MC_RUNTIME_API_H__
#define __INCLUDE_MC_RUNTIME_API_H__

#define MACART_VERSION 3000

#include <stddef.h>
#include <stdint.h>
#ifndef __cplusplus
#include <stdbool.h>
#endif

// --- Minimal host uint3/dim3 types (from common/__clang_maca_{vector,base}_type*.h) ---
#ifndef __CLANG_MACA_VECTOR_TYPES_H
#ifndef uint3
struct __attribute__((aligned(4))) uint3 {
    unsigned int x;
    unsigned int y;
    unsigned int z;
};
typedef struct uint3 uint3;
#endif
#endif

#ifndef __CLANG_MACA_BASE_TYPE_H
#define __CLANG_MACA_BASE_TYPE_H
typedef struct dim3 {
    uint32_t x;
    uint32_t y;
    uint32_t z;
#if defined(__cplusplus)
#if __cplusplus >= 201103L
    constexpr dim3(unsigned int vx = 1, unsigned int vy = 1, unsigned int vz = 1) : x(vx), y(vy), z(vz) {}
    constexpr dim3(uint3 v) : x(v.x), y(v.y), z(v.z) {}
    constexpr operator uint3(void) const { return uint3{x, y, z}; }
#else
    dim3(unsigned int vx = 1, unsigned int vy = 1, unsigned int vz = 1) : x(vx), y(vy), z(vz) {}
    dim3(uint3 v) : x(v.x), y(v.y), z(v.z) {}
    operator uint3(void) const { uint3 t; t.x = x; t.y = y; t.z = z; return t; }
#endif
#endif
} dim3;
#endif

// --- Driver base handles and memory types (from mcr/maca.h) ---
#ifndef __MACA_H__
#define __MACA_H__

typedef unsigned long long MCdeviceptr;
typedef int mcDevice_t;
typedef mcDevice_t MCdevice;
typedef struct MCctx_st *MCcontext;
typedef struct MCmod_st *MCmodule;
typedef struct MCfunc_st *MCfunction, *MCKernel;
typedef struct MCarray_st *MCarray;
typedef struct MCevent_st *MCevent;
typedef struct MCstream_st *MCstream;
typedef struct imcGraph *MCgraph;
typedef struct GraphNode *MCgraphNode;
typedef struct GraphExec *MCgraphExec;
typedef struct MCmemPoolHandle_st *MCmemoryPool;
typedef struct MCuserObject_st *MCuserObject;
typedef struct MClibrary_st *MCLibrary;

#ifndef MC_UUID_HAS_BEEN_DEFINED
#define MC_UUID_HAS_BEEN_DEFINED
typedef struct MCuuid_st {
    char bytes[16];
} MCuuid;
#endif

typedef int MCdevice_attribute;

typedef int MCaccessProperty;

typedef struct MCaccessPolicyWindow_st MCaccessPolicyWindow;

typedef enum mcMemoryType_enum {
    mcMemoryTypeUnregistered,
    mcMemoryTypeHost,
    mcMemoryTypeDevice,
    mcMemoryTypeManaged,
    mcMemoryTypeArray,
    mcMemoryTypeUnified
} mcMemoryType;
typedef mcMemoryType MCmemorytype;

typedef struct MACA_MEMCPY2D_st {
    size_t srcXInBytes;
    size_t srcY;
    MCmemorytype srcMemoryType;
    const void *srcHost;
    MCdeviceptr srcDevice;
    MCarray srcArray;
    size_t srcPitch;
    size_t dstXInBytes;
    size_t dstY;
    MCmemorytype dstMemoryType;
    void *dstHost;
    MCdeviceptr dstDevice;
    MCarray dstArray;
    size_t dstPitch;
    size_t WidthInBytes;
    size_t Height;
} MACA_MEMCPY2D;

typedef struct MACA_MEMCPY3D_st {
    size_t srcXInBytes;
    size_t srcY;
    size_t srcZ;
    size_t srcLOD;
    MCmemorytype srcMemoryType;
    const void *srcHost;
    MCdeviceptr srcDevice;
    MCarray srcArray;
    void *reserved0;
    size_t srcPitch;
    size_t srcHeight;
    size_t dstXInBytes;
    size_t dstY;
    size_t dstZ;
    size_t dstLOD;
    MCmemorytype dstMemoryType;
    void *dstHost;
    MCdeviceptr dstDevice;
    MCarray dstArray;
    void *reserved1;
    size_t dstPitch;
    size_t dstHeight;
    size_t WidthInBytes;
    size_t Height;
    size_t Depth;
} MACA_MEMCPY3D;

#endif

// --- Compiler/runtime shared handles (from mcc/mcc_global.h) ---
#ifndef _MCC_GLOBAL_H_
#define _MCC_GLOBAL_H_

typedef void *mcDeviceptr_t;
typedef struct imcrtcProgram_t *mcrtcProgram_t;
typedef struct imcLinkState_t *mcLinkState_t;
typedef struct imccProgram_t *mccProgram_t;
typedef struct imcImage_t *mcImageInfo_t;

typedef struct MCmod_st *mcModule_t;
typedef struct MCfunc_st *mcFunction_t, *mcKernel_t;
typedef struct MCstream_st *mcStream_t;
typedef struct MClibrary_st *mcLibrary_t;
#endif

// --- Core MACA runtime types, enums, and flags (from mcr/mc_runtime_types.h) ---
#ifndef __MC_RUNTIME_TYPES_H__
#define __MC_RUNTIME_TYPES_H__


#ifndef MC_CB
#define MC_CB
#endif

#define MC_DYNAMIC_SHARED(type, var) extern __shared__ type var[];

#define mcCpuDeviceId     ((int)-1)
#define mcInvalidDeviceId ((int)-2)

#define mcEventDefault 0x0
#define mcEventBlockingSync                                                                        \
    0x1
#define mcEventDisableTiming                                                                       \
    0x2
#define mcEventInterprocess 0x4
#define mcEventReleaseToDevice                                                                     \
    0x40000000

#define mcEventReleaseToSystem                                                                     \
    0x80000000

#define mcEventRecordDefault  0x00
#define mcEventRecordExternal 0x01

#define mcEventElapsedTimeDefault     0x00
#define mcEventElapsedTimeInterDevice 0x01

#define mcStreamWaitValueGte 0x0
#define mcStreamWaitValueEq  0x1
#define mcStreamWaitValueAnd 0x2
#define mcStreamWaitValueNor 0x3

#define mcEventWaitDefault  0x00
#define mcEventWaitExternal 0x01

#define mcDeviceMallocDefault        0x0
#define mcDeviceMallocFinegrained    0x1
#define mcMallocSignalMemory         0x2
#define mcDeviceMallocWriteCoherence 0x3
#define mcDeviceMallocMapPcieDefault 0x4
#define mcDeviceMallocMapPcieCoherence  0x5
#define mcDeviceMallocFixedMemDefault   0x6
#define mcDeviceMallocFixedMemCoherence 0x7

#define mcDeviceScheduleAuto 0x0
#define mcDeviceScheduleSpin                                                                       \
    0x1

#define mcDeviceScheduleYield                                                                      \
    0x2

#define mcDeviceScheduleBlockingSync 0x4
#define mcDeviceScheduleMask         0x7
#define mcDeviceMapHost              0x8
#define mcDeviceLmemResizeToMax      0x10
#define mcDeviceFlagsMask            0x1f

#define mcIpcMemLazyEnablePeerAccess 0
#define mcIpcMemEnablePciePeerAccess 0x1

#define MC_TRSA_OVERRIDE_FORMAT        0x01
#define MC_TRSF_READ_AS_INTEGER        0x01
#define MC_TRSF_NORMALIZED_COORDINATES 0x02
#define MC_TRSF_SRGB                   0x10

#define mcMallocHostDefault  0x0
#define mcMallocHostPortable 0x1
#define mcMallocHostMapped                                                                         \
    0x2

#define mcMallocHostWriteCombined 0x4
#define mcMallocHostNumaUser                                                                       \
    0x20000000

#define mcMallocHostCoherent                                                                       \
    0x40000000

#define mcMallocHostNonCoherent                                                                    \
    0x80000000

#define mcCooperativeLaunchMultiDeviceNoPreSync  0x01
#define mcCooperativeLaunchMultiDeviceNoPostSync 0x02

#define MC_LAUNCH_PARAM_END            ((void *)0x00)
#define MC_LAUNCH_PARAM_BUFFER_POINTER ((void *)0x01)
#define MC_LAUNCH_PARAM_BUFFER_SIZE    ((void *)0x02)

#define mcArrayDefault          0x00
#define mcArrayLayered          0x01
#define mcArraySurfaceLoadStore 0x02
#define mcArrayCubemap          0x04
#define mcArrayTextureGather    0x08
#define mcArrayColorAttachment  0x20
#define mcArraySparse           0x40
#define mcArrayDeferredMapping  0x80

#define mcHostRegisterDefault  0x0
#define mcHostRegisterPortable 0x1
#define mcHostRegisterMapped                                                                       \
    0x2

#define mcHostRegisterIoMemory         0x4
#define mcHostRegisterReadOnly         0x8
#define mcExtHostRegisterCoarseGrained 0x8

#define mcMemAttachGlobal 0x01
#define mcMemAttachHost   0x02
#define mcMemAttachSingle                                                                          \
    0x04
#define mcMemAttachUncache   0x05
#define mcMemWriteCoherence   0x06
#define mcMemMapPcieUncache   0x07
#define mcMemMapPcieCached    0x08
#define mcMemFixedUncache   0x09
#define mcMemFixedCached    0x0a
#define mcPeerAccessDefault 0x00

#define mcStreamDefault                                                                            \
    0x00
#define mcStreamNonBlocking 0x01

#define mcOccupancyDefault                0x00
#define mcOccupancyDisableCachingOverride 0x01

#define MC_IPC_HANDLE_SIZE 80

#define MC_COMPUTE_PGM_RSRC1_32BIT_OFFSET 12
#define MC_COMPUTE_PGM_RSRC2_32BIT_OFFSET 13

#define MC_PARALLEL_COPY_ARRAY_SIZE 4

typedef MCuuid mcUuid_t;

typedef enum _mcError_t {
    mcSuccess                             = 0,
    mcErrorInvalidValue                   = 1,
    mcErrorMemoryAllocation               = 2,
    mcErrorInitializationError            = 3,
    mcErrorDeinitialized                  = 4,
    mcErrorProfilerDisabled               = 5,
    mcErrorProfilerNotInitialized         = 6,
    mcErrorProfilerAlreadyStarted         = 7,
    mcErrorProfilerAlreadyStopped         = 8,
    mcErrorInvalidConfiguration           = 9,
    mcErrorInvalidPitchValue              = 12,
    mcErrorInvalidSymbol                  = 13,
    mcErrorInvalidHostPointer             = 16,
    mcErrorInvalidDevicePointer           = 17,
    mcErrorInvalidTexture                 = 18,
    mcErrorInvalidTextureBinding          = 19,
    mcErrorInvalidChannelDescriptor       = 20,
    mcErrorInvalidMemcpyDirection         = 21,
    mcErrorAddressOfConstant              = 22,
    mcErrorTextureFetchFailed             = 23,
    mcErrorTextureNotBound                = 24,
    mcErrorSynchronizationError           = 25,
    mcErrorInvalidFilterSetting           = 26,
    mcErrorInvalidNormSetting             = 27,
    mcErrorMixedDeviceExecution           = 28,
    mcErrorNotYetImplemented              = 31,
    mcErrorMemoryValueTooLarge            = 32,
    mcErrorStubLibrary                    = 34,
    mcErrorInsufficientDriver             = 35,
    mcErrorCallRequiresNewerDriver        = 36,
    mcErrorInvalidSurface                 = 37,
    mcErrorDuplicateVariableName          = 43,
    mcErrorDuplicateTextureName           = 44,
    mcErrorDuplicateSurfaceName           = 45,
    mcErrorDevicesUnavailable             = 46,
    mcErrorIncompatibleDriverContext      = 49,
    mcErrorMissingConfiguration           = 52,
    mcErrorPriorLaunchFailure             = 53,
    mcErrorLaunchMaxDepthExceeded         = 65,
    mcErrorLaunchFileScopedTex            = 66,
    mcErrorLaunchFileScopedSurf           = 67,
    mcErrorSyncDepthExceeded              = 68,
    mcErrorLaunchPendingCountExceeded     = 69,
    mcErrorInvalidDeviceFunction          = 98,
    mcErrorNoDevice                       = 100,
    mcErrorInvalidDevice                  = 101,
    mcErrorDeviceNotLicensed              = 102,
    mcErrorSoftwareValidityNotEstablished = 103,
    mcErrorStartupFailure                 = 127,
    mcErrorInvalidKernelImage             = 200,
    mcErrorDeviceUninitialized            = 201,
    mcErrorContextAlreadyCurrent          = 202,
    mcErrorMapBufferObjectFailed          = 205,
    mcErrorUnmapBufferObjectFailed        = 206,
    mcErrorArrayIsMapped                  = 207,
    mcErrorAlreadyMapped                  = 208,
    mcErrorNoKernelImageForDevice         = 209,
    mcErrorAlreadyAcquired                = 210,
    mcErrorNotMapped                      = 211,
    mcErrorNotMappedAsArray               = 212,
    mcErrorNotMappedAsPointer             = 213,
    mcErrorECCUncorrectable               = 214,
    mcErrorUnsupportedLimit               = 215,
    mcErrorDeviceAlreadyInUse             = 216,
    mcErrorPeerAccessUnsupported          = 217,
    mcErrorInvalidKernelFile              = 218,
    mcErrorInvalidGraphicsContext         = 219,
    mcErrorMxlinkUncorrectable            = 220,
    mcErrorJitCompilerNotFound            = 221,
    mcErrorUnsupportedKernelVersion       = 222,
    mcErrorJitCompilationDisabled         = 223,
    mcErrorUnsupportedExecAffinity        = 224,
    mcErrorInvalidSource                  = 300,
    mcErrorFileNotFound                   = 301,
    mcErrorSharedObjectSymbolNotFound     = 302,
    mcErrorSharedObjectInitFailed         = 303,
    mcErrorOperatingSystem                = 304,
    mcErrorInvalidResourceHandle          = 400,
    mcErrorIllegalState                   = 401,
    mcErrorSymbolNotFound                 = 500,
    mcErrorNotReady                       = 600,
    mcErrorIllegalAddress                 = 700,
    mcErrorLaunchOutOfResources           = 701,
    mcErrorLaunchTimeout                  = 702,
    mcErrorLaunchIncompatibleTexturing    = 703,
    mcErrorPeerAccessAlreadyEnabled       = 704,
    mcErrorPeerAccessNotEnabled           = 705,
    mcErrorSetOnActiveProcess             = 708,
    mcErrorContextIsDestroyed             = 709,
    mcErrorAssert                         = 710,
    mcErrorTooManyPeers                   = 711,
    mcErrorHostMemoryAlreadyRegistered    = 712,
    mcErrorHostMemoryNotRegistered        = 713,
    mcErrorHardwareStackError             = 714,
    mcErrorIllegalInstruction             = 715,
    mcErrorMisalignedAddress              = 716,
    mcErrorInvalidAddressSpace            = 717,
    mcErrorInvalidPc                      = 718,
    mcErrorLaunchFailure                  = 719,
    mcErrorCooperativeLaunchTooLarge      = 720,
    mcErrorNotPermitted                   = 800,
    mcErrorNotSupported                   = 801,
    mcErrorSystemNotReady                 = 802,
    mcErrorSystemDriverMismatch           = 803,
    mcErrorCompatNotSupportedOnDevice     = 804,
    mcErrorMpsConnectionFailed            = 805,
    mcErrorMpsRpcFailure                  = 806,
    mcErrorMpsServerNotReady              = 807,
    mcErrorMpsMaxClientsReached           = 808,
    mcErrorMpsMaxConnectionsReached       = 809,
    mcErrorStreamCaptureUnsupported       = 900,
    mcErrorStreamCaptureInvalidated       = 901,
    mcErrorStreamCaptureMerge             = 902,
    mcErrorStreamCaptureUnmatched         = 903,
    mcErrorStreamCaptureUnjoined          = 904,
    mcErrorStreamCaptureIsolation         = 905,
    mcErrorStreamCaptureImplicit          = 906,
    mcErrorCapturedEvent                  = 907,
    mcErrorStreamCaptureWrongThread       = 908,
    mcErrorTimeout                        = 909,
    mcErrorGraphExecUpdateFailure         = 910,
    mcErrorExternalDevice                 = 911,
    mcErrorGraphExecUpdateCommandDisMatch = 912,
    mcErrorGraphExecUpdateNodeTypeChanged = 913,
    mcErrorUnknown                        = 999,
    mcErrorDuplicateLoadModule            = 1003,
    mcErrorModuleNotFound                 = 1004,
    mcErrorDuplicateDevice                = 1005,
    mcErrorDumpBCfile                     = 1008,
    mcErrorRecompile                      = 1009,
    mcErrorApplyRelocation                = 1010,
    mcErrorFileSaveFailed                 = 1011,
    mcErrorNoBitcodeForGPU                = 1012,
    mcErrorInvalidKernel                  = 2000,
    mcErrorDeviceNotFound                 = 2001,
    mcErrorGetDeviceImageBase             = 2002,
    mcErrorApiFailureBase                 = 10000,
    mcErrorDockerDriverUnload             = 10001,
    mcErrorDriverWarmReset                = 10002,
    mcErrorDriverMismatch                 = 10003,
    mcErrorInvalidParameter = 10004,
    mcErrorInvalidHandle    = 10005,
    mcErrorInvalidUnit      = 10006,
    mcErrorNoMemory         = 10007,
    mcErrorBufferTooSmall   = 10008,
    mcErrorNotAddNbg        = 10009,
    mcErrorNotImplemented   = 10010,
    mcErrorUnavailable      = 10011,
    mcErrorOutOfResources = 10012,
    mcErrorKernelIoChannelNotOpened = 10013,
    mcErrorKernelCommunication      = 10014,
    mcErrorKernelAlreadyOpened      = 10015,
    mcErrormacaMMUUnvailable = 10016,
    mcErrorWaitFailure              = 10017,
    mcErrorWaitTimeout              = 10018,
    mcErrorInternal                 = 10019,
    mcErrorCommitFailure            = 10020,
    mcErrorMemoryAlreadyRegistered  = 10021,
    mcErrorMemoryNotRegistered      = 10022,
    mcErrorMemoryAlignment          = 10023,
    mcErrorInitialized              = 10024,
    mcErrorInvalidContext           = 10025,
    mcErrorContextAlreadyInUse      = 10026,
    mcErrorNotFound                 = 10027,
    mcErrorContextIsDestroy         = 10028,
    mcErrorNeedMoreInput            = 10029,
    mcErrorDriverFunctionLevelReset = 10030,
    mcErrorBusy                     = 10031,
    mcErrorKernelExecTimeout        = 10032,
    mcErrorKernelRegOutOfRange      = 10033,
    mcErrorBadMemory                = 10034,
    mcErrorNoHbmMemory              = 10035,
    mcErrorMax,
} mcError_t;

typedef enum mcChannelFormatKind_enum {
    mcChannelFormatKindSigned                       = 0,
    mcChannelFormatKindUnsigned                     = 1,
    mcChannelFormatKindFloat                        = 2,
    mcChannelFormatKindNone                         = 3,
    mcChannelFormatKindNV12                         = 4,
    mcChannelFormatKindUnsignedNormalized8X1        = 5,
    mcChannelFormatKindUnsignedNormalized8X2        = 6,
    mcChannelFormatKindUnsignedNormalized8X4        = 7,
    mcChannelFormatKindUnsignedNormalized16X1       = 8,
    mcChannelFormatKindUnsignedNormalized16X2       = 9,
    mcChannelFormatKindUnsignedNormalized16X4       = 10,
    mcChannelFormatKindSignedNormalized8X1          = 11,
    mcChannelFormatKindSignedNormalized8X2          = 12,
    mcChannelFormatKindSignedNormalized8X4          = 13,
    mcChannelFormatKindSignedNormalized16X1         = 14,
    mcChannelFormatKindSignedNormalized16X2         = 15,
    mcChannelFormatKindSignedNormalized16X4         = 16,
    mcChannelFormatKindUnsignedBlockCompressed1     = 17,
    mcChannelFormatKindUnsignedBlockCompressed1SRGB = 18,
    mcChannelFormatKindUnsignedBlockCompressed2     = 19,
    mcChannelFormatKindUnsignedBlockCompressed2SRGB = 20,
    mcChannelFormatKindUnsignedBlockCompressed3     = 21,
    mcChannelFormatKindUnsignedBlockCompressed3SRGB = 22,
    mcChannelFormatKindUnsignedBlockCompressed4     = 23,
    mcChannelFormatKindSignedBlockCompressed4       = 24,
    mcChannelFormatKindUnsignedBlockCompressed5     = 25,
    mcChannelFormatKindSignedBlockCompressed5       = 26,
    mcChannelFormatKindUnsignedBlockCompressed6H    = 27,
    mcChannelFormatKindSignedBlockCompressed6H      = 28,
    mcChannelFormatKindUnsignedBlockCompressed7     = 29,
    mcChannelFormatKindUnsignedBlockCompressed7SRGB = 30,
} mcChannelFormatKind;

typedef struct mcChannelFormatDesc_enum {
    int x;
    int y;
    int z;
    int w;
    mcChannelFormatKind f;
} mcChannelFormatDesc;

typedef enum mcArrayFormat_enum {
    MC_AD_FORMAT_INVALID_TYPE   = 0x00,
    MC_AD_FORMAT_UNSIGNED_INT8  = 0x01,
    MC_AD_FORMAT_UNSIGNED_INT16 = 0x02,
    MC_AD_FORMAT_UNSIGNED_INT32 = 0x03,
    MC_AD_FORMAT_SIGNED_INT8    = 0x08,
    MC_AD_FORMAT_SIGNED_INT16   = 0x09,
    MC_AD_FORMAT_SIGNED_INT32   = 0x0a,
    MC_AD_FORMAT_HALF           = 0x10,
    MC_AD_FORMAT_FLOAT          = 0x20,
    MC_AD_FORMAT_NV12           = 0xb0,
    MC_AD_FORMAT_UNORM_INT8X1   = 0xc0,
    MC_AD_FORMAT_UNORM_INT8X2   = 0xc1,
    MC_AD_FORMAT_UNORM_INT8X4   = 0xc2,
    MC_AD_FORMAT_UNORM_INT16X1  = 0xc3,
    MC_AD_FORMAT_UNORM_INT16X2  = 0xc4,
    MC_AD_FORMAT_UNORM_INT16X4  = 0xc5,
    MC_AD_FORMAT_SNORM_INT8X1   = 0xc6,
    MC_AD_FORMAT_SNORM_INT8X2   = 0xc7,
    MC_AD_FORMAT_SNORM_INT8X4   = 0xc8,
    MC_AD_FORMAT_SNORM_INT16X1  = 0xc9,
    MC_AD_FORMAT_SNORM_INT16X2  = 0xca,
    MC_AD_FORMAT_SNORM_INT16X4  = 0xcb,
    MC_AD_FORMAT_BC1_UNORM      = 0x91,
    MC_AD_FORMAT_BC1_UNORM_SRGB = 0x92,
    MC_AD_FORMAT_BC2_UNORM = 0x93,
    MC_AD_FORMAT_BC2_UNORM_SRGB = 0x94,
    MC_AD_FORMAT_BC3_UNORM = 0x95,
    MC_AD_FORMAT_BC3_UNORM_SRGB = 0x96,
    MC_AD_FORMAT_BC4_UNORM = 0x97,
    MC_AD_FORMAT_BC4_SNORM = 0x98,
    MC_AD_FORMAT_BC5_UNORM = 0x99,
    MC_AD_FORMAT_BC5_SNORM = 0x9a,
    MC_AD_FORMAT_BC6H_UF16 = 0x9b,
    MC_AD_FORMAT_BC6H_SF16 = 0x9c,
    MC_AD_FORMAT_BC7_UNORM = 0x9d,
    MC_AD_FORMAT_BC7_UNORM_SRGB = 0x9e
} mcArray_Format;

typedef struct _mcArray {
    void *data;
    mcChannelFormatDesc desc;
    unsigned int type;
    unsigned int width;
    unsigned int height;
    unsigned int depth;
    mcArray_Format Format;
    unsigned int NumChannels;
    bool isDrv;
    unsigned int textureType;
} mcArray;

typedef mcArray *mcArray_t;
typedef const struct _mcArray *mcArray_const_t;
typedef mcArray_t mcarray;

#define mcArraySparsePropertiesSingleMipTail 0x1

typedef struct mcArraySparseProperties_st {
    struct {
        unsigned int width;
        unsigned int height;
        unsigned int depth;
    } tileExtent;
    unsigned int miptailFirstLevel;
    unsigned long long miptailSize;
    unsigned int flags;
    unsigned int reserved[4];
} mcArraySparseProperties;

typedef struct mcArrayMemoryRequirements_st {
    size_t size;
    size_t alignment;
    unsigned int reserved[4];
} mcArrayMemoryRequirements;

typedef struct _mcImage {
    void* data;
} mcImage;

typedef mcImage mcImage_t;

typedef struct _mc_Memcpy2D {
    size_t srcXInBytes;
    size_t srcY;
    mcMemoryType srcMemoryType;
    const void *srcHost;
    mcDeviceptr_t srcDevice;
    mcArray *srcArray;
    size_t srcPitch;
    size_t dstXInBytes;
    size_t dstY;
    mcMemoryType dstMemoryType;
    void *dstHost;
    mcDeviceptr_t dstDevice;
    mcArray *dstArray;
    size_t dstPitch;
    size_t WidthInBytes;
    size_t Height;
} mc_Memcpy2D;

typedef struct _mc_Memcpy3D {
    size_t srcXInBytes;
    size_t srcY;
    size_t srcZ;
    size_t srcLOD;
    mcMemoryType srcMemoryType;
    const void *srcHost;
    mcDeviceptr_t srcDevice;
    mcArray_t srcArray;
    void *reserved0;
    size_t srcPitch;
    size_t srcHeight;
    size_t dstXInBytes;
    size_t dstY;
    size_t dstZ;
    size_t dstLOD;
    mcMemoryType dstMemoryType;
    void *dstHost;
    mcDeviceptr_t dstDevice;
    mcArray_t dstArray;
    void *reserved1;
    size_t dstPitch;
    size_t dstHeight;
    size_t WidthInBytes;
    size_t Height;
    size_t Depth;
} mc_Memcpy3D;

typedef struct _mcPointerAttribute_t {
    mcMemoryType type;
    mcMemoryType memoryType;
    int device;
    void *devicePointer;
    void *hostPointer;
    bool isManaged;
    bool isMapped;
    unsigned allocationFlags;
    void *rangeStartAddr;
    size_t rangeSize;
    unsigned long bufferID;
} mcPointerAttribute_t;

typedef enum _mcPointerAttributeType_t {
    mcPointerAttributeMemoryType,
    mcPointerAttributeDevice,
    mcPointerAttributeDevicePointer,
    mcPointerAttributeHostPointer,
    mcPointerAttributeSyncMemops,
    mcPointerAttributeIsManaged,
    mcPointerAttributeAllocationFlags,
    mcPointerAttributeRangeStartAddr,
    mcPointerAttributeRangeSize,
    mcPointerAttributeBufferID,
    mcPointerAttributeMapped,
    mcPointerAttributeContext,
    mcPointerAttributeUnknow
} mcPointerAttributeType_t;

enum mcDeviceAttribute_t {
    mcDeviceAttributeMaxThreadsPerBlock = 1,
    mcDeviceAttributeMaxBlockDimX,
    mcDeviceAttributeMaxBlockDimY,
    mcDeviceAttributeMaxBlockDimZ,
    mcDeviceAttributeMaxGridDimX,
    mcDeviceAttributeMaxGridDimY,
    mcDeviceAttributeMaxGridDimZ,
    mcDeviceAttributeMaxSharedMemoryPerBlock,
    mcDeviceAttributeTotalConstantMemory,
    mcDeviceAttributeWarpSize,
    mcDeviceAttributeMaxPitch,
    mcDeviceAttributeMaxRegistersPerBlock,
    mcDeviceAttributeClockRate,
    mcDeviceAttributeTextureAlignment,
    mcDeviceAttributeGpuOverlap,
    mcDeviceAttributeMultiProcessorCount,
    mcDeviceAttributeKernelExecTimeout,
    mcDeviceAttributeIntegrated,
    mcDeviceAttributeCanMapHostMemory,
    mcDeviceAttributeComputeMode,
    mcDeviceAttributeMaxTexture1DWidth,
    mcDeviceAttributeMaxTexture2DWidth,
    mcDeviceAttributeMaxTexture2DHeight,
    mcDeviceAttributeMaxTexture3DWidth,
    mcDeviceAttributeMaxTexture3DHeight,
    mcDeviceAttributeMaxTexture3DDepth,
    mcDeviceAttributeMaxTexture2DLayeredWidth,
    mcDeviceAttributeMaxTexture2DLayeredHeight,
    mcDeviceAttributeMaxTexture2DLayeredLayers,
    mcDeviceAttributeSurfaceAligement,
    mcDeviceAttributeConcurrentKernels,
    mcDeviceAttributeEccEnabled,
    mcDeviceAttributePciBusId,
    mcDeviceAttributePciDeviceId,
    mcDeviceAttributeTccDriver,
    mcDeviceAttributeMemoryClockRate,
    mcDeviceAttributeMemoryBusWidth,
    mcDeviceAttributeL2CacheSize,
    mcDeviceAttributeMaxThreadsPerMultiProcessor,
    mcDeviceAttributeAsyncEngineCount,
    mcDeviceAttributeUnifiedAddressing,
    mcDeviceAttributeMaxTexture1DLayeredWidth,
    mcDeviceAttributeMaxTexture1DLayeredLayers,
    mcDeviceAttributeResvered44,
    mcDeviceAttributeMaxTexture2DGatherWidth,
    mcDeviceAttributeMaxTexture2DGatherHeight,
    mcDeviceAttributeMaxTexture3DWidthAlt,
    mcDeviceAttributeMaxTexture3DHeightAlt,
    mcDeviceAttributeMaxTexture3DDepthAlt,
    mcDeviceAttributePciDomainId,
    mcDeviceAttributeTexturePitchAlignment,
    mcDeviceAttributeMaxTextureCubemapWidth,
    mcDeviceAttributeMaxTextureCubemapLayeredWidth,
    mcDeviceAttributeMaxTextureCubemapLayeredLayers,
    mcDeviceAttributeMaxSurface1DWidth,
    mcDeviceAttributeMaxSurface2DWidth,
    mcDeviceAttributeMaxSurface2DHeight,
    mcDeviceAttributeMaxSurface3DWidth,
    mcDeviceAttributeMaxSurface3DHeight,
    mcDeviceAttributeMaxSurface3DDepth,
    mcDeviceAttributeMaxSurface1DLayeredWidth,
    mcDeviceAttributeMaxSurface1DLayeredLayers,
    mcDeviceAttributeMaxSurface2DLayeredWidth,
    mcDeviceAttributeMaxSurface2DLayeredHeight,
    mcDeviceAttributeMaxSurface2DLayeredLayers,
    mcDeviceAttributeMaxSurfaceCubemapWidth,
    mcDeviceAttributeMaxSurfaceCubemapLayeredWidth,
    mcDeviceAttributeMaxSurfaceCubemapLayeredLayers,
    mcDeviceAttributeTexture1DLinearWidth,
    mcDeviceAttributeTexture2DLinearWidth,
    mcDeviceAttributeTexture2DLinearHeight,
    mcDeviceAttributeTexture2DLinearPitch,
    mcDeviceAttributeMaxTexture2DMipmappedWidth,
    mcDeviceAttributeMaxTexture2DMipmappedHeight,
    mcDeviceAttributeComputeCapabilityMajor,
    mcDeviceAttributeComputeCapabilityMinor,
    mcDeviceAttrMaxTexture1DMipmappedWidth,
    mcDeviceAttributeStreamPrioritiesSupported,
    mcDeviceAttributeGlobalL1CacheSupported,
    mcDeviceAttributeLocalL1CacheSupported,
    mcDeviceAttributeMaxSharedMemoryPerMultiprocessor,
    mcDeviceAttributeMaxRegistersPerMultiprocessor,
    mcDeviceAttributeManagedMemory,
    mcDeviceAttributeIsMultiGpuBoard,
    mcDeviceAttributeMultiGpuBoardGroupID,
    mcDeviceAttributeHostNativeAtomicSupported,
    mcDeviceAttributeSingleToDoublePrecisionPerfRatio,
    mcDeviceAttributePageableMemoryAccess,
    mcDeviceAttributeConcurrentManagedAccess,
    mcDeviceAttributeComputePreemptionSupported,
    mcDeviceAttributeCanUseHostPointerForRegisteredMem,
    mcDeviceAttributeReserved92,
    mcDeviceAttributeReserved93,
    mcDeviceAttributeReserved94,
    mcDeviceAttributeCooperativeLaunch,
    mcDeviceAttributeCooperativeMultiDeviceLaunch,
    mcDeviceAttributeMaxSharedMemoryPerBlockOptin,
    mcDeviceAttributeCanFlushRemoteWrites,
    mcDeviceAttributeHostRegisterSupported,
    mcDeviceAttributePageableMemoryAccessUsesHostPageTables,
    mcDeviceAttributeDirectManagedMemAccessFromHost,
    mcDeviceAttributeReserved102,
    mcDeviceAttributeReserved103,
    mcDeviceAttributeReserved104,
    mcDeviceAttributeReserved105,
    mcDevAttrMaxBlocksPerMultiprocessor,
    mcDeviceAttributeReserved107,
    mcDeviceAttributeMaxPersistingL2CacheSize,
    mcDeviceAttributeMaxAccessPolicyWindowSize,
    mcDeviceAttributeGpuDirectRdmaWithMacaVmmSupported,
    mcDeviceAttributeReservedSharedMemoryPerBlock,
    mcDeviceAttributeSparseMacaArraySupported,
    mcDeviceAttributeHostRegisterReadOnlySupported,
    mcDeviceAttributeTimelineSemaphoreInteropSupported,
    mcDeviceAttributeMemoryPoolsSupported,
    mcDeviceAttributeGPUDirectRDMASupported,
    mcDeviceAttributeGPUDirectRDMAFlushWritesOptions,
    mcDeviceAttributeGPUDirectRDMAWritesOrdering,
    mcDeviceAttributeMemoryPoolSupportedHandleTypes,
    mcDeviceAttributeClusterLaunch,
    mcDeviceAttributeDeferredMappingMacaArraySupported,
    mcDeviceAttributeReserved122,
    mcDeviceAttributeReserved123,
    mcDeviceAttributeReserved124,
    mcDeviceAttributeIpcEventSupport,
    mcDeviceAttributeMemSyncDomainCount,
    mcDeviceAttributeReserved127,
    mcDeviceAttributeReserved128,
    mcDeviceAttributeReserved129,
    mcDeviceAttributeNumaConfig,
    mcDeviceAttributeNumaId,
    mcDeviceAttributeReserved132,
    mcDeviceAttributeMpsEnabled,
    mcDeviceAttributeHostNumaId,
    mcDeviceAttributeWaveSize,
    mcDeviceAttributeHdpMemFlushCntl,
    mcDeviceAttributeHdpRegFlushCntl,
    mcDeviceAttributeCooperativeMultiDeviceUnmatchedFunc,
    mcDeviceAttributeCooperativeMultiDeviceUnmatchedGridDim,
    mcDeviceAttributeCooperativeMultiDeviceUnmatchedBlockDim,
    mcDeviceAttributeCooperativeMultiDeviceUnmatchedSharedMem,
    mcDeviceAttributeAsicRevision,
    mcDeviceAttributeVirtualMemoryManagementSupported,
    mcDeviceAttributeHandleTypePosixFileDescriptorSupported,
    mcDeviceAttributeHandleTypeWin32HandleSupported,
    mcDeviceAttributeHandleTypeFabricSupported,
    mcDeviceAttributeGenericCompressionSupported,
    mcDeviceAttributeCanUseStreamWaitValue,
    mcDeviceAttributeCanUseStreamMemOps,
    mcDeviceAttributeCanUseStreamWaitWaitValueNor,
    mcDeviceAttributeLocalSocketId,
    mcDeviceAttributeSocketId,
    mcDeviceAttributePeerSocketId,
    mcDeviceAttributeMulticastSupported,
    mcDeviceAttributeUnknow,
    mcDeviceAttributeMax
};

enum mcExtDeviceAttribute_t {
    mcExtDeviceAttributeMxcdGpuId = 1,
    mcExtDeviceAttributeLocalUuid,
    mcExtDeviceAttributeRemoteUuid0,
    mcExtDeviceAttributeRemoteUuid1,
    mcExtDeviceAttributeTopologyId,
    mcExtDeviceAttributeIsaMajorVersion,
    mcExtDeviceAttributeIsaMinorVersion,
    mcExtDeviceAttributeUnknow,
    mcExtDeviceAttributeMax
};

typedef enum mcFlushGPUDirectRDMAWritesOptions {
    mcFlushGPUDirectRDMAWritesOptionHost = 1 << 0,
    mcFlushGPUDirectRDMAWritesOptionMemOps = 1 << 1
} mcDrvFlushGPUDirectRDMAWritesOptions;

typedef enum mcGPUDirectRDMAWritesOrdering_enum {
    mcGPUDirectRDMAWritesOrderingNone = 0,
    mcGPUDirectRDMAWritesOrderingOwner = 100,
    mcGPUDirectRDMAWritesOrderingAllDevices = 200
} mcGPUDirectRDMAWritesOrdering;

enum mcFlushGPUDirectRDMAWritesScope {
    mcFlushGPUDirectRDMAWritesToOwner =
        100,
    mcFlushGPUDirectRDMAWritesToAllDevices =
        200
};

enum mcFlushGPUDirectRDMAWritesTarget {
    mcFlushGPUDirectRDMAWritesTargetCurrentDevice
};

typedef enum _mcMemcpyKind {
    mcMemcpyHostToHost     = 0,
    mcMemcpyHostToDevice   = 1,
    mcMemcpyDeviceToHost   = 2,
    mcMemcpyDeviceToDevice = 3,
    mcMemcpyDefault =
        4
} mcMemcpyKind;

typedef enum _mcParallelCopyEngine {
    ParallelCopyEngine0     = 0,
    ParallelCopyEngine1   = 1,
    ParallelCopyEngine2   = 2,
    ParallelCopyEngine3   = 3,
    ParallelCopyEngine4    = 4,
    ParallelCopyEngineDefault =
        5
} mcParallelCopyEngine;

typedef enum mcMemoryAdvise_enum {
    mcMemAdviseSetReadMostly = 1,
    mcMemAdviseUnsetReadMostly      = 2,
    mcMemAdviseSetPreferredLocation = 3,
    mcMemAdviseUnsetPreferredLocation = 4,
    mcMemAdviseSetAccessedBy          = 5,
    mcMemAdviseUnsetAccessedBy = 6,
    mcMemAdviseSetCoarseGrain = 100,
    mcMemAdviseUnsetCoarseGrain = 101,
    mcMemAdviseUnknow           = 201
} mcMemoryAdvise_t;

typedef struct {
    uint64_t *flag;
    uint64_t value;
} mcExtFlag_t;

typedef enum _mcParallelCopyFlagType {
    ParallelCopyFlagType32     = 0,
    ParallelCopyFlagType64     = 1
} mcParallelCopyFlagType;

typedef struct {
    void *dst;
    const void *src;
    mcParallelCopyEngine engine;
    size_t count;
    union {
        mcExtFlag_t waits[MC_PARALLEL_COPY_ARRAY_SIZE];
        mcExtFlag_t *waitList;
    };
    size_t waitNum;
    union {
        mcExtFlag_t writes[MC_PARALLEL_COPY_ARRAY_SIZE];
        mcExtFlag_t *writeList;
    };
    size_t writeNum;
} mcCopyFlag_t;

typedef struct {
    mcExtFlag_t wait;
    mcExtFlag_t write;
} mcWait_t;

typedef struct {
    bool isVmmMem;
    void *mapBase;
    size_t mapSize;
    void *reserveBase;
    size_t reserveSize;
} mcExtPointerAttribute_t;

typedef struct {
    size_t size;
    uint32_t handle[12];
} mcExtVmmSharableHandle_t;

typedef struct {
    unsigned hasGlobalInt32Atomics : 1;
    unsigned hasGlobalFloatAtomicExch : 1;
    unsigned hasSharedInt32Atomics : 1;
    unsigned hasSharedFloatAtomicExch : 1;
    unsigned hasFloatAtomicAdd : 1;
    unsigned hasGlobalInt64Atomics : 1;
    unsigned hasSharedInt64Atomics : 1;
    unsigned hasDoubles : 1;
    unsigned hasWarpVote : 1;
    unsigned hasWarpBallot : 1;
    unsigned hasWarpShuffle : 1;
    unsigned hasFunnelShift : 1;
    unsigned hasThreadFenceSystem : 1;
    unsigned hasSyncThreadsExt : 1;
    unsigned hasSurfaceFuncs : 1;
    unsigned has3dGrid : 1;
    unsigned hasDynamicParallelism : 1;
} mcDeviceArch_t;

typedef struct _mcDeviceProp_t {
    char name[256];
    mcUuid_t uuid;
    char luid[8];
    unsigned int luidDeviceNodeMask;
    size_t totalGlobalMem;
    size_t sharedMemPerBlock;
    int regsPerBlock;
    int warpSize;
    int waveSize;
    size_t memPitch;
    int maxThreadsPerBlock;
    int maxThreadsDim[3];
    int maxGridSize[3];
    int clockRate;
    size_t totalConstMem;
    int major;
    int minor;
    size_t textureAlignment;
    size_t texturePitchAlignment;
    int deviceOverlap;
    int multiProcessorCount;
    int kernelExecTimeoutEnabled;
    int integrated;
    int canMapHostMemory;
    int computeMode;
    int maxTexture1D;
    int maxTexture1DMipmap;
    int maxTexture1DLinear;
    int maxTexture2D[2];
    int maxTexture2DMipmap[2];
    int maxTexture2DLinear[3];
    int maxTexture2DGather[2];
    int maxTexture3D[3];
    int maxTexture3DAlt[3];
    int maxTextureCubemap;
    int maxTexture1DLayered[2];
    int maxTexture2DLayered[3];
    int maxTextureCubemapLayered[2];
    int maxSurface1D;
    int maxSurface2D[2];
    int maxSurface3D[3];
    int maxSurface1DLayered[2];
    int maxSurface2DLayered[3];
    int maxSurfaceCubemap;
    int maxSurfaceCubemapLayered[2];
    size_t surfaceAlignment;
    int concurrentKernels;
    int ECCEnabled;
    int pciBusID;
    int pciDeviceID;
    int pciDomainID;
    int tccDriver;
    int asyncEngineCount;
    int unifiedAddressing;
    int memoryClockRate;
    int memoryBusWidth;
    int l2CacheSize;
    int persistingL2CacheMaxSize;
    int maxThreadsPerMultiProcessor;
    int streamPrioritiesSupported;
    int globalL1CacheSupported;
    int localL1CacheSupported;
    size_t sharedMemPerMultiprocessor;
    int regsPerMultiprocessor;
    int managedMemory;
    int isMultiGpuBoard;
    int multiGpuBoardGroupID;
    int hostNativeAtomicSupported;
    int singleToDoublePrecisionPerfRatio;
    int pageableMemoryAccess;
    int concurrentManagedAccess;
    int computePreemptionSupported;
    int canUseHostPointerForRegisteredMem;
    int cooperativeLaunch;
    int cooperativeMultiDeviceLaunch;
    size_t sharedMemPerBlockOptin;
    int pageableMemoryAccessUsesHostPageTables;
    int directManagedMemAccessFromHost;
    int maxBlocksPerMultiProcessor;
    int accessPolicyMaxWindowSize;
    size_t reservedSharedMemPerBlock;
    int step;
    size_t stackMemPerThread;
    int l2CacheLineSize;
    int clockInstructionRate;
    mcDeviceArch_t arch;
    size_t maxSharedMemoryPerMultiProcessor;
    unsigned int *hdpMemFlushCntl;
    unsigned int *hdpRegFlushCntl;
    int cooperativeMultiDeviceUnmatchedFunc;
    int cooperativeMultiDeviceUnmatchedGridDim;
    int cooperativeMultiDeviceUnmatchedBlockDim;
    int cooperativeMultiDeviceUnmatchedSharedMem;
    int isLargeBar;
    int asicRevision;
    char mxArchName[64];
    bool mqlBarrierValue;
    bool virtualMemoryManagement;
    bool gpuDirectRdmaWithMacaVmmSupported;
    uint32_t localSocketId;
} mcDeviceProp_t;

#define mcDevicePropDontCare                                                                       \
    {                                                                                              \
        {'\0'},                                         \
            {{0}},                                      \
            {'\0'},                                     \
            0,                                          \
            0,                                          \
            0,                                          \
            0,                                          \
            0,                                          \
            0,                                          \
            0,                                          \
            0,                                          \
            {0, 0, 0},                                  \
            {0, 0, 0},                                  \
            0,                                          \
            0,                                          \
            -1,                                         \
            -1,                                         \
            0,                                          \
            0,                                          \
            -1,                                         \
            0,                                          \
            0,                                          \
            0,                                          \
            0,                                          \
            0,                                          \
            0,                                          \
            0,                                          \
            0,                                          \
            {0, 0},                                     \
            {0, 0},                                     \
            {0, 0, 0},                                  \
            {0, 0},                                     \
            {0, 0, 0},                                  \
            {0, 0, 0},                                  \
            0,                                          \
            {0, 0},                                     \
            {0, 0, 0},                                  \
            {0, 0},                                  \
            0,                                          \
            {0, 0},                                     \
            {0, 0, 0},                                  \
            {0, 0},                                     \
            {0, 0, 0},                                  \
            0,                                          \
            {0, 0},                                  \
            0,                                          \
            0,                                          \
            0,                                          \
            0,                                          \
            0,                                          \
            0,                                          \
            0,                                          \
            0,                                          \
            0,                                          \
            0,                                          \
            0,                                          \
            0,                                          \
            0,                                        \
            0,                                       \
            0,                                         \
            0,                                          \
            0,                                          \
            0,                                       \
            0,                                          \
            0,                                          \
            0,                                          \
            0,                                          \
            0,                                         \
            0,                                  \
            0,                                          \
            0,                                          \
            0,                                        \
            0,                                 \
            0,                                                 \
            0,                                      \
            0,                                            \
            0,                            \
            0,                                    \
            0,                                         \
            0,                                         \
    }

enum mcSharedCarveout {
    mcSharedmemCarveoutDefault = -1,
    mcSharedmemCarveoutMaxShared = 100,
    mcSharedmemCarveoutMaxL1 = 0
};

enum mcProfilerBlockType {
    MC_PROFILER_INVALID = 0,
    MC_PROFILER_CE,
    MC_PROFILER_RM,
    MC_PROFILER_ISU,
    MC_PROFILER_SL1,
    MC_PROFILER_VLS,
    MC_PROFILER_VL1,
    MC_PROFILER_L2C,
    MC_PROFILER_L2A,
    MC_PROFILER_L2X,
    MC_PROFILER_MAX
};

typedef enum {
    BLOCK_INFO_TYPE,
    DPC_AP_MASK_TYPE,
    DEVICE_IS_VF
} mcDeviceInfoType_t;

typedef struct _mcProfilerConfigFileProp {
    const char *fp;
} mcProfilerConfigFileProp;

typedef struct _mcProfilerConfigProp {
    uint8_t dpcId;
    uint8_t blockId;
    uint8_t duration;
    uint32_t *eventId;
    uint32_t eventCount;
    uint32_t domain;
    enum mcProfilerBlockType blockType;
} mcProfilerConfigProp;

typedef struct _mcProfilerControlProp {
    enum mcProfilerBlockType blockType;
} mcProfilerControlProp;

typedef struct _mcProfilerGetProp {
    uint8_t dpcId;
    uint8_t blockId;
    const uint32_t *eventId;
    uint32_t eventCount;
    uint32_t domain;
    uint64_t *counter;
    enum mcProfilerBlockType blockType;
} mcProfilerGetProp;

typedef struct _mcReplyProp {
    uint32_t repalyIndex;
    bool beforeOrAfter;
} mcReplyProp;
typedef enum {
    Replay_INVALID,
    ApplicationReplay,
    KernelReplay,
    UserReplay,
    Replay_COUNT,
} ProfilingReplayMode;

typedef struct _mcProfilingReplayParams {
    ProfilingReplayMode replayMode;
    int replayTimes;
    int curTime;
} mcProfilingReplayParams;

typedef struct _mcProfilerConditon {
    uint32_t counts;
    bool isInclude;
    bool profileFromStart;
    bool isPerKernel;
    uint8_t num;
    const char **kernelnames;
    bool isMultiDeviceMode;
} mcProfilerConditon;

enum eventCollectionMode { COLLECTION_MODE_CONTINUOUS, COLLECTION_MODE_KERNEL };

typedef struct _mcProfilerEventModeProp {
    enum mcProfilerBlockType blockType;
    enum eventCollectionMode eventMode;
} mcProfilerEventModeProp;

typedef struct _mcProfilerReplayModeProp {
    MCcontext context;
    bool replayMode;
} mcProfilerReplayModeProp;

enum mcComputeMode {
    mcComputeModeDefault          = 0,
    mcComputeModeExclusive        = 1,
    mcComputeModeProhibited       = 2,
    mcComputeModeExclusiveProcess = 3
};

enum mcDeviceP2PAttr {
    mcDevP2PAttrPerformanceRank =
        1,
    mcDevP2PAttrAccessSupported,
    mcDevP2PAttrNativeAtomicSupported,
    mcDevP2PAttrMcArrayAccessSupported
};

typedef struct mcIpcEventHandle_st {
    char reserved[MC_IPC_HANDLE_SIZE];
} mcIpcEventHandle_t;

typedef struct mcMemFabricHandle_st {
    char reserved[MC_IPC_HANDLE_SIZE];
} mcMemFabricHandle_t;

typedef struct mcIpcMemHandle_st {
    union {
        char reserved[MC_IPC_HANDLE_SIZE];
        struct {
            uint32_t listNums;
            uint32_t scatterListAddrLo;
            uint32_t scatterListAddrHi;
            uint32_t listMemSize;
            uint32_t reserved0[8];
            uint32_t hostId;
            uint32_t index;
            char reserved1[MC_IPC_HANDLE_SIZE - 64];
            uint64_t pcieBarAddr;
        } crossHandle;
    };
} mcIpcMemHandle_t;

typedef struct mcIpcScatterInfo_st {
    uint64_t pa;
    uint64_t size;
} mcIpcScatterInfo_t;

#define MC_IPC_CROSS_BUFFER_SIZE 64
typedef struct mcIpcCrossMemHandle_st {
    mcIpcMemHandle_t ipc;
    mcIpcScatterInfo_t buffer[MC_IPC_CROSS_BUFFER_SIZE];
} mcIpcCrossMemHandle_t;

typedef enum _mcMemRangeCoherencyMode {
    mcMemRangeCoherencyModeFineGrain = 0,
    mcMemRangeCoherencyModeCoarseGrain = 1,
    mcMemRangeCoherencyModeIndeterminate = 2
} mcMemRangeCoherencyMode;

typedef enum mcOutputMode {
    mcKeyValuePair = 0x00,
    mcCSV          = 0x01
} mcOutputMode_t;

typedef enum mcMemRangeAttribute_enum {
    mcMemRangeAttributeReadMostly = 1,
    mcMemRangeAttributePreferredLocation = 2,
    mcMemRangeAttributeAccessedBy        = 3,
    mcMemRangeAttributeLastPrefetchLocation =
        4,
    mcMemRangeAttributeCoherencyMode = 100,
    mcMemRangeAttributeUnknow = 200
} mcMemRangeAttribute_t;

struct mcExtent {
    size_t width;
    size_t height;
    size_t depth;
};

typedef struct _mcPos {
    size_t x;
    size_t y;
    size_t z;
} mcPos;

struct mcPitchedPtr {
    void *ptr;
    size_t pitch;
    size_t xsize;
    size_t ysize;
};

struct mcMemcpy3DParms {
    mcArray_t srcArray;
    mcPos srcPos;
    struct mcPitchedPtr srcPtr;
    mcArray_t dstArray;
    mcPos dstPos;
    struct mcPitchedPtr dstPtr;
    struct mcExtent extent;
    mcMemcpyKind kind;
};

typedef struct mcMemcpy3DPeerParms_enum {
    mcArray_t srcArray;
    mcPos srcPos;
    struct mcPitchedPtr srcPtr;
    int srcDevice;
    mcArray_t dstArray;
    mcPos dstPos;
    struct mcPitchedPtr dstPtr;
    int dstDevice;
    struct mcExtent extent;
} mcMemcpy3DPeerParms;

typedef struct mcArray3DDescriptor_st {
    size_t Width;
    size_t Height;
    size_t Depth;
    mcArray_Format Format;
    unsigned int NumChannels;
    unsigned int Flags;
} mcArray3DDescriptor;

static inline struct mcExtent make_mcExtent(size_t w, size_t h, size_t d)
{
    struct mcExtent e;
    e.width  = w;
    e.height = h;
    e.depth  = d;
    return e;
}
static inline struct mcPitchedPtr make_mcPitchedPtr(void *d, size_t p, size_t xsz, size_t ysz)
{
    struct mcPitchedPtr s;
    s.ptr   = d;
    s.pitch = p;
    s.xsize = xsz;
    s.ysize = ysz;
    return s;
}

typedef struct _mcMcclMemoryAwareParms {
    uintptr_t base;
} mcMemoryAwareParms;

typedef void (*mcMemoryAware_t)(mcMemoryAwareParms *parms);
typedef void (*mcStreamCallback_t)(mcStream_t stream, mcError_t status, void *userData);
typedef void (*mcHostCallback_t)(void *userData);

#define mcExtAnyOrderLaunch 0x01

#define mcStreamAllThreads ((mcStream_t)0x01)

#define mcStreamPerThread ((mcStream_t)0x02)

typedef struct mcLaunchParams_t {
    void *func;
    dim3 gridDim;
    dim3 blockDim;
    void **args;
    size_t sharedMem;
    mcStream_t stream;
} mcLaunchParams;

typedef struct mcModuleLaunchKernelParams_t{
    mcFunction_t f;
    unsigned int gridDimX;
    unsigned int gridDimY;
    unsigned int gridDimZ;
    unsigned int blockDimX;
    unsigned int blockDimY;
    unsigned int blockDimZ;
    unsigned int sharedMemBytes;
    mcStream_t hStream;
    void **kernelParams;
    void **extra;
} mcModuleLaunchKernelParams;

typedef enum mcModuleLoadingMode_enum {
    MC_MODULE_EAGER_LOADING = 0x1,
    MC_MODULE_LAZY_LOADING  = 0x2,
} mcModuleLoadingMode;

struct mcFuncAttributes {
    int binaryVersion;
    int cacheModeCA;
    size_t constSizeBytes;
    size_t localSizeBytes;
    int maxDynamicSharedSizeBytes;
    int maxThreadsPerBlock;
    int numRegs;
    int preferredShmemCarveout;
    int ptxVersion;
    size_t sharedSizeBytes;
};

typedef enum mcFuncAttribute_enum {
    mcFuncAttributeMaxDynamicSharedMemorySize    = 8,
    mcFuncAttributePreferredSharedMemoryCarveout = 9,
    mcFuncAttributeMax
} mcFuncAttribute;

typedef enum _mcJitOption {
    mcJitOptionMaxRegisters = 0,
    mcJitOptionThreadsPerBlock,
    mcJitOptionWallTime,
    mcJitOptionInfoLogBuffer,
    mcJitOptionInfoLogBufferSizeBytes,
    mcJitOptionErrorLogBuffer,
    mcJitOptionErrorLogBufferSizeBytes,
    mcJitOptionOptimizationLevel,
    mcJitOptionTargetFromContext,
    mcJitOptionTarget,
    mcJitOptionFallbackStrategy,
    mcJitOptionGenerateDebugInfo,
    mcJitOptionLogVerbose,
    mcJitOptionGenerateLineInfo,
    mcJitOptionCacheMode,
    mcJitOptionAp3xOpt,
    mcJitOptionFastCompile,
    mcJitOptionGlobalSymbolNames,
    mcJitOptionGlobalSymbolAddresses,
    mcJitOptionGlobalSymbolCount,
    mcJitOptionLto,
    mcJitOptionFtz,
    mcJitOptionPrecDiv,
    mcJitOptionPrecSqrt,
    mcJitOptionFma,
    mcJitOptionReferencedKernelNames,
    mcJitOptionReferencedKernelCount,
    mcJitOptionReferencedVariableNames,
    mcJitOptionReferencedVariableCount,
    mcJitOptionOptimizeUnusedDeviceVariables,
    mcJitPostitionIndependentCode,
    mcJitMinCtaPerSm,
    mcJitMaxThreadsPerBlock,
    mcJitOverrideDirectiveValues,
    mcJitOptionNumOptions
} mcJitOption;

typedef enum _mcLibraryOption {
    mcLibraryHostUniversalFunctionAndDataTable,
    mcLibraryBinaryIsPreserved,
    mcLibraryNumOptions
} mcLibraryOption;

typedef enum _mcJitInputType {
    mcJitInputBitcode = 0,
    mcJitInputDeviceObject,
    mcJitInputFatbinary,
    mcJitInputObject,
    mcJitInputLibrary,
    mcJitNumInputTypes
} mcJitInputType;

enum mcSharedMemConfig {
    mcSharedMemBankSizeDefault,
    mcSharedMemBankSizeFourByte,
    mcSharedMemBankSizeEightByte
};

typedef struct imcMemPool_t *mcMemPool_t;

typedef struct MCctx_st *mcCtx_t;

typedef enum mcCtxFlagsEnum {
    mcCtxSchedAuto         = 0x00,
    mcCtxSchedSpin         = 0x01,
    mcCtxSchedYield        = 0x02,
    mcCtxSchedBlockingSync = 0x04,
    mcCtxSchedMask         = 0x07,
    mcCtxMapHost           = 0x08,
    mcCtxLMemResizeToMax   = 0x10,
    mcCtxFlagsMask         = 0x1f
} mcCtxFlags;

typedef enum _mcExecAffinityType {
    mcExecAffinityTypeApCount = 0,
    mcExecAffinityTypeMax
} mcExecAffinityType;

typedef struct mcExecAffinityApCount_t {
    unsigned int val;
} mcExecAffinityApCount;

typedef struct mcExecAffinityParam_t {
    mcExecAffinityType type;
    union {
        mcExecAffinityApCount apCount;
    } param;
} mcExecAffinityParam;

typedef enum mcAccessProperty_enum {
    mcAccessPropertyNormal     = 0,
    mcAccessPropertyStreaming  = 1,
    mcAccessPropertyPersisting = 2
} mcAccessProperty;

enum mcSynchronizationPolicy {
    mcSyncPolicyAuto         = 1,
    mcSyncPolicySpin         = 2,
    mcSyncPolicyYield        = 3,
    mcSyncPolicyBlockingSync = 4
};

struct mcAccessPolicywindow {
    void *base_ptr;
    size_t num_bytes;
    float hitRatio;
    mcAccessProperty hitProp;
    mcAccessProperty missProp;
};

typedef enum mcStreamAttrID_enum {
    mcStreamAttributeAccessPolicyWindow    = 1,
    mcStreamAttributeSynchronizationPolicy = 3
} mcStreamAttrID;

typedef union mcStreamAttrValue {
    struct mcAccessPolicywindow accessPolicyWindow;
    enum mcSynchronizationPolicy syncPolicy;
} mcStreamAttrValue;

typedef enum mcFunctionAttribute_enum {
    MC_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 0,
    MC_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
    MC_FUNC_ATTRIBUTE_CONST_SIZE_BYTES,
    MC_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
    MC_FUNC_ATTRIBUTE_NUM_REGS,
    MC_FUNC_ATTRIBUTE_PTX_VERSION,
    MC_FUNC_ATTRIBUTE_BINARY_VERSION,
    MC_FUNC_ATTRIBUTE_CACHE_MODE_CA,
    MC_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
    MC_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
    MC_FUNC_ATTRIBUTE_MAX
} mcFunction_attribute;

static inline mcPos make_mcPos(size_t x, size_t y, size_t z)
{
    mcPos p;
    p.x = x;
    p.y = y;
    p.z = z;
    return p;
}

enum mcFuncCache_t {
    mcFuncCachePreferNone,
    mcFuncCachePreferShared,
    mcFuncCachePreferL1,
    mcFuncCachePreferEqual,
};

enum mcDeviceConfig_t {
    mcDeviceCacheFastWriteBack,
    mcDeviceCacheEarlyWriteBack,
};

enum mcLimit_t {
    mcLimitStackSize,
    mcLimitPrintfFifoSize,
    mcLimitMallocHeapSize,
    mcLimitDevRuntimeSyncDepth,
    mcLimitDevRuntimePendingLaunchCount,
    mcLimitMaxL2FetchGranularity,
    mcLimitPersistingL2CacheSize,
    mcLimitMax
};

typedef int mcDevice_t;

typedef struct MCevent_st *mcEvent_t;

enum mcMemPoolAttr {
    mcMemPoolReuseFollowEventDependencies = 0x1,
    mcMemPoolReuseAllowOpportunistic = 0x2,
    mcMemPoolReuseAllowInternalDependencies = 0x3,
    mcMemPoolAttrReleaseThreshold = 0x4,
    mcMemPoolAttrReservedMemCurrent = 0x5,
    mcMemPoolAttrReservedMemHigh = 0x6,
    mcMemPoolAttrUsedMemCurrent = 0x7,
    mcMemPoolAttrUsedMemHigh = 0x8
};

enum mcMemAccessFlags {
    mcMemAccessFlagsProtNone      = 0,
    mcMemAccessFlagsProtRead      = 1,
    mcMemAccessFlagsProtReadWrite = 3,
    mcMemAccessFlagsProtMax       = 0x7FFFFFFF
};

enum mcMemAllocationType {
    mcMemAllocationTypeInvalid = 0x0,
    mcMemAllocationTypePinned = 0x1,
    mcMemAllocationTypeMax    = 0x7FFFFFFF
};

enum mcMemAllocationHandleType {
    mcMemHandleTypeNone = 0x0,
    mcMemHandleTypePosixFileDescriptor =
        0x1,
    mcMemHandleTypeWin32 = 0x2,
    mcMemHandleTypeWin32Kmt =
        0x4,
    mcMemHandleTypeFabric =
        0x8,
    mcMemHandleTypeMax = 0x7FFFFFFF
};

enum mcMemLocationType {
    mcMemLocationTypeInvalid  = 0,
    mcMemLocationTypeNone     = 0,
    mcMemLocationTypeDevice   = 1,
    mcMemLocationTypeHost     = 2,
    mcMemLocationTypeHostNuma = 3,
    mcMemLocationTypeHostNumaCurrent =
        4,
    mcMemLocationTypeMax = 0x7FFFFFFF
};

struct mcMemLocation {
    enum mcMemLocationType type;
    int id;
};

typedef unsigned long long mcMemGenericAllocationHandle;

typedef struct mcMemAllocationProp_st {
    enum mcMemAllocationType type;
    enum mcMemAllocationHandleType requestedHandleTypes;
    struct mcMemLocation location;
    void *win32HandleMetaData;
    struct {
        unsigned char compressionType;
        unsigned char gpuDirectRDMACapable;
        unsigned short usage;
        unsigned char reserved[4];
    } allocFlags;
} mcMemAllocationProp;

typedef enum mcMemAllocationGranularityFlags_enum {
    MC_MEM_ALLOC_GRANULARITY_MINIMUM = 0x0,
    MC_MEM_ALLOC_GRANULARITY_RECOMMENDED =
        0x1
} mcMemAllocationGranularity_flags;

typedef enum mcMulticastGranularity_flags_enum {
    MC_MULTICAST_GRANULARITY_MINIMUM     = 0x0,
    MC_MULTICAST_GRANULARITY_RECOMMENDED = 0x1
} mcMulticastGranularity_flags;

typedef struct mcMulticastObjectProp_st {
    unsigned int numDevices;
    size_t size;
    unsigned long long handleTypes;
    unsigned long long flags;
} mcMulticastObjectProp_v1;
typedef mcMulticastObjectProp_v1 mcMulticastObjectProp;

struct mcMemPoolProps {
    enum mcMemAllocationType
        allocType;
    enum mcMemAllocationHandleType
        handleTypes;
    struct mcMemLocation location;
    void *win32SecurityAttributes;
    unsigned char reserved[64];
};

struct mcMemPoolPtrExportData {
    unsigned char reserved[MC_IPC_HANDLE_SIZE];
};

struct mcMemAccessDesc {
    struct mcMemLocation
        location;
    enum mcMemAccessFlags flags;
};

struct mcMemAllocNodeParams {
    struct mcMemPoolProps
        poolProps;
    const struct mcMemAccessDesc *accessDescs;
    size_t accessDescCount;
    size_t bytesize;
    void *dptr;
};

typedef void(MC_CB *mcHostFn_t)(void *userData);

typedef enum mcStreamBatchMemOpType_enum {
    MC_STREAM_MEM_OP_WAIT_VALUE_32       = 1,
    MC_STREAM_MEM_OP_WRITE_VALUE_32      = 2,
    MC_STREAM_MEM_OP_WAIT_VALUE_64       = 4,
    MC_STREAM_MEM_OP_WRITE_VALUE_64      = 5,
    MC_STREAM_MEM_OP_FLUSH_REMOTE_WRITES = 3
} mcStreamBatchMemOpType;

typedef union mcStreamBatchMemOpParams_union {
    mcStreamBatchMemOpType operation;
    struct mcStreamMemOpWaitValueParams_st {
        mcStreamBatchMemOpType operation;
        uint64_t address;
        union {
            uint32_t value;
            uint64_t value64;
        };
        unsigned int flags;
        mcDeviceptr_t alias;
    } waitValue;
    struct mcStreamMemOpWriteValueParams_st {
        mcStreamBatchMemOpType operation;
        uint64_t address;
        union {
            uint32_t value;
            uint64_t value64;
        };
        unsigned int flags;
        mcDeviceptr_t alias;
    } writeValue;
    struct mcStreamMemOpFlushRemoteWritesParams_st {
        mcStreamBatchMemOpType operation;
        unsigned int flags;
    } flushRemoteWrites;
    struct mcStreamMemOpMemoryBarrierParams_st {
        mcStreamBatchMemOpType operation;
        unsigned int flags;
    } memoryBarrier;
    uint64_t pad[6];
} mcStreamBatchMemOpParams_v1;
typedef mcStreamBatchMemOpParams_v1 mcStreamBatchMemOpParams;

typedef struct mcBatchMemOpNodeParams_st {
    MCcontext ctx;
    unsigned int count;
    mcStreamBatchMemOpParams *paramArray;
    unsigned int flags;
} mcBatchMemOpNodeParams;

typedef enum mcStreamWaitValue_flags_enum {
    MC_STREAM_WAIT_VALUE_GEQ   = 0x0,
    MC_STREAM_WAIT_VALUE_EQ    = 0x1,
    MC_STREAM_WAIT_VALUE_AND   = 0x2,
    MC_STREAM_WAIT_VALUE_NOR   = 0x3,
    MC_STREAM_WAIT_VALUE_FLUSH = 1 << 30
} mcStreamWaitValue_flags;

typedef enum mcStreamWriteValue_flags_enum {
    MC_STREAM_WRITE_VALUE_DEFAULT           = 0x0,
    MC_STREAM_WRITE_VALUE_NO_MEMORY_BARRIER = 0x1
} mcStreamWriteValue_flags;

typedef size_t(MC_CB *mcOccupancyB2DSize)(int blockSize);

enum mcGetDriverEntryPointFlags {
    mcEnableDefault                = 0x0,
    mcEnableLegacyStream           = 0x1,
    mcEnablePerThreadDefaultStream = 0x2
};

enum mcDriverEntryPointQueryResult {
    mcDriverEntryPointSuccess             = 0x0,
    mcDriverEntryPointSymbolNotFound      = 0x1,
    mcDriverEntryPointVersionNotSufficent = 0x2
};

typedef struct _mcMGSyncData {
    uint32_t w0;
    uint32_t w1;
} mcMGSyncData;

typedef struct _mcMGSyncInfo {
    mcMGSyncData *mgs;
    uint32_t grid_id;
    uint32_t num_grids;
    uint64_t pre_num;
    uint64_t all_sum;
} mcMGSyncInfo;

typedef enum mcExternalSemaphoreHandleType {
    mcExternalSemaphoreHandleTypeOpaqueFd               = 1,
    mcExternalSemaphoreHandleTypeOpaqueWin32            = 2,
    mcExternalSemaphoreHandleTypeOpaqueWin32Kmt         = 3,
    mcExternalSemaphoreHandleTypeD3D12Fence             = 4,
    mcExternalSemaphoreHandleTypeD3D11Fence             = 5,
    mcExternalSemaphoreHandleTypeNvSciSync              = 6,
    mcExternalSemaphoreHandleTypeKeyedMutex             = 7,
    mcExternalSemaphoreHandleTypeKeyedMutexKmt          = 8,
    mcExternalSemaphoreHandleTypeTimelineSemaphoreFd    = 9,
    mcExternalSemaphoreHandleTypeTimelineSemaphoreWin32 = 10
} mcDrvExternalSemaphoreHandleType;

typedef struct mcExternalSemaphore_st {
    unsigned int semaphore;
} * mcExternalSemaphore_t;

typedef struct mcExternalSemaphoreHandleDesc_st {
    enum mcExternalSemaphoreHandleType type;
    union {
        int fd;
        struct {
            void *handle;
            const void *name;
        } win32;
        const void *nvSciSyncObj;
    } handle;
    unsigned int flags;
} mcExternalSemaphoreHandleDesc;

struct mcExternalSemaphoreSignalParams_deprecated {
    struct {
        struct {
            unsigned long long value;
        } fence;
        union {
            void *fence;
            unsigned long long reserved;
        } nvSciSync;
        struct {
            unsigned long long key;
        } keyedMutex;
    } params;
    unsigned int flags;
};

struct mcExternalSemaphoreWaitParams_deprecated {
    struct {
        struct {
            unsigned long long value;
        } fence;
        union {
            void *fence;
            unsigned long long reserved;
        } nvSciSync;
        struct {
            unsigned long long key;
            unsigned int timeoutMs;
        } keyedMutex;
    } params;
    unsigned int flags;
};

typedef struct mcExternalSemaphoreSignalParams_st {
    struct {
        struct {
            unsigned long long value;
        } fence;
        union {
            void *fence;
            unsigned long long reserved;
        } nvSciSync;
        struct {
            unsigned long long key;
        } keyedMutex;
        unsigned int reserved[12];
    } params;
    unsigned int flags;
    unsigned int reserved[16];
} mcExternalSemaphoreSignalParams;

typedef struct mcExternalSemaphoreWaitParams_st {
    struct {
        struct {
            unsigned long long value;
        } fence;
        union {
            void *fence;
            unsigned long long reserved;
        } nvSciSync;
        struct {
            unsigned long long key;
            unsigned int timeoutMs;
        } keyedMutex;
        unsigned int reserved[10];
    } params;
    unsigned int flags;
    unsigned int reserved[16];
} mcExternalSemaphoreWaitParams;

typedef struct _mcExternalMemory_t {
    void *pointer;
} * mcExternalMemory_t;
enum mcExternalMemoryHandleType {
    mcExternalMemoryHandleTypeOpaqueFd         = 1,
    mcExternalMemoryHandleTypeOpaqueWin32      = 2,
    mcExternalMemoryHandleTypeOpaqueWin32Kmt   = 3,
    mcExternalMemoryHandleTypeD3D12Heap        = 4,
    mcExternalMemoryHandleTypeD3D12Resource    = 5,
    mcExternalMemoryHandleTypeD3D11Resource    = 6,
    mcExternalMemoryHandleTypeD3D11ResourceKmt = 7,
    mcExternalMemoryHandleTypeNvSciBuf         = 8
};

#define mcExternalMemoryDedicated                    0x1
#define mcExternalSemaphoreSignalSkipNvSciBufMemSync 0x01
#define mcExternalSemaphoreWaitSkipNvSciBufMemSync   0x02
#define mcNvSciSyncAttrSignal                        0x1
#define mcNvSciSyncAttrWait                          0x2

typedef struct mcExternalMemoryHandleDesc_st {
    enum mcExternalMemoryHandleType type;
    union {
        int fd;
        struct {
            void *handle;
            const void *name;
        } win32;
        const void *nvSciBufObject;
    } handle;
    unsigned long long size;
    unsigned int flags;
} mcExternalMemoryHandleDesc;

typedef struct mcExternalMemoryBufferDesc_st {
    unsigned long long offset;
    unsigned long long size;
    unsigned int flags;
} mcExternalMemoryBufferDesc;

typedef struct _mcMipmappedArray_t {
    void *pointerArray;
    mcChannelFormatDesc desc;
    unsigned int width;
    unsigned int height;
    unsigned int depth;
} * mcMipmappedArray_t;
typedef const struct _mcMipmappedArray_t *mcMipmappedArray_const_t;

typedef struct mcExternalMemoryMipmappedArrayDesc_st {
    unsigned long long offset;
    mcChannelFormatDesc formatDesc;
    struct mcExtent extent;
    unsigned int flags;
    unsigned int numLevels;
} mcExternalMemoryMipmappedArrayDesc;

typedef struct GraphNode *mcGraphNode_t;
typedef struct imcGraph *mcGraph_t;
typedef struct GraphExec *mcGraphExec_t;
typedef struct UserObject *mcUserObject_t;
typedef int *mcExternalSemaphore;
typedef unsigned long long mcGraphConditionalHandle;

typedef enum mcGraphMemAttributeType_enum {
    mcGraphMemAttrUsedMemCurrent = 0x0,
    mcGraphMemAttrUsedMemHigh = 0x1,
    mcGraphMemAttrReservedMemCurrent = 0x2,
    mcGraphMemAttrReservedMemHigh = 0x3
} mcGraphMemAttributeType;

typedef enum mcGraphNodeType_t {
    mcGraphNodeTypeKernel             = 0x00,
    mcGraphNodeTypeMemcpy             = 0x01,
    mcGraphNodeTypeMemset             = 0x02,
    mcGraphNodeTypeHost               = 0x03,
    mcGraphNodeTypeGraph              = 0x04,
    mcGraphNodeTypeEmpty              = 0x05,
    mcGraphNodeTypeWaitEvent          = 0x06,
    mcGraphNodeTypeEventRecord        = 0x07,
    mcGraphNodeTypeExtSemaphoreSignal = 0x08,
    mcGraphNodeTypeExtSemaphoreWait   = 0x09,
    mcGraphNodeTypeMemAlloc           = 0x0a,
    mcGraphNodeTypeMemFree            = 0x0b,
    mcGraphNodeTypeMemcpy1D           = 0x0c,
    mcGraphNodeTypeMemcpyFromSymbol   = 0x0d,
    mcGraphNodeTypeMemcpyToSymbol     = 0x0e,
    mcGraphNodeTypeIndirectBuffer     = 0x0f,
    mcGraphNodeTypeBatchMemOp         = 0x10,
    mcGraphNodeTypeConditional        = 0x11,
    mcGraphNodeTypeCount
} mcGraphNodeType;

typedef enum mcGraphDebugDotFlags_enum {
    mcGraphDebugDotFlagsVerbose = 1 << 0,
    mcGraphDebugDotFlagsRuntimeTypes = 1 << 1,
    mcGraphDebugDotFlagsKernelNodeParams = 1 << 2,
    mcGraphDebugDotFlagsMemcpyNodeParams = 1 << 3,
    mcGraphDebugDotFlagsMemsetNodeParams = 1 << 4,
    mcGraphDebugDotFlagsHostNodeParams = 1 << 5,
    mcGraphDebugDotFlagsEventNodeParams = 1 << 6,
    mcGraphDebugDotFlagsExtSemasSignalNodeParams = 1 << 7,
    mcGraphDebugDotFlagsExtSemasWaitNodeParams = 1 << 8,
    mcGraphDebugDotFlagsKernelNodeAttributes = 1 << 9,
    mcGraphDebugDotFlagsHandles = 1 << 10,
    mcGraphDebugDotFlagsMemAllocNodeParams = 1 << 11,
    mcGraphDebugDotFlagsMemFreeNodeParams = 1 << 12,
    mcGraphDebugDotFlagsBatchMemOpNodeParams = 1 << 13,
    mcGraphDebugDotFlagsIndirectBufferParams = 1 << 14,
    mcGraphDebugDotFlagsConditionalNodeParams = 1 << 15
} mcGraphDebugDotFlags;

typedef enum mcGraphExecUpdateResult_enum {
    mcGraphExecUpdateSuccess = 0x0,
    mcGraphExecUpdateError = 0x1,
    mcGraphExecUpdateErrorTopologyChanged = 0x2,
    mcGraphExecUpdateErrorNodeTypeChanged = 0x3,
    mcGraphExecUpdateErrorFunctionChanged = 0x4,
    mcGraphExecUpdateErrorParametersChanged = 0x5,
    mcGraphExecUpdateErrorNotSupported = 0x6,
    mcGraphExecUpdateErrorUnsupportedFunctionChange = 0x7,
    mcGraphExecUpdateErrorAttributesChanged = 0x8
} mcGraphExecUpdateResult;

typedef enum mcGraphInstantiateResult_enum {
    mcGraphInstantiateSuccess = 0,
    mcGraphInstantiateError = 1,
    mcGraphInstantiateInvalidStructure = 2,
    mcGraphInstantiateNodeOperationNotSupported = 3,
    mcGraphInstantiateMultipleDevicesNotSupported = 4
} mcGraphInstantiateResult;

typedef enum mcGraphInstantiateFlags_enum {
    mcGraphInstantiateFlagAutoFreeOnLaunch = 1,
    mcGraphInstantiateFlagUpload = 2,
    mcGraphInstantiateFlagDeviceLaunch = 4,
    mcGraphInstantiateFlagUseNodePriority = 8,
    mcGraphInstantiateFlagMask = 15
} mcGraphInstantiateFlags;

enum mcGraphConditionalHandleFlags { mcGraphCondAssignDefault = 1 };

enum mcGraphConditionalNodeType {
    mcGraphCondTypeIf     = 0,
    mcGraphCondTypeWhile  = 1,
    mcGraphCondTypeSwitch = 2,
};

typedef enum mcKernelNodeAttrID {
    mcKernelNodeAttributeAccessPolicyWindow = 1,
    mcKernelNodeAttributeCooperative = 2,
    mcKernelNodeAttributePriority = 8,
} mcKernelNodeAttrID;

typedef union mcKernelNodeAttrValue {
    struct mcAccessPolicywindow accessPolicyWindow;
    int cooperative;
} mcKernelNodeAttrValue;

enum mcUserObjectFlags {
    mcUserObjectNoDestructorSync = 0x1
};

enum mcUserObjectRetainFlags {
    mcGraphUserObjectMove = 0x1
};

typedef struct mcGraphExecUpdateResultInfo_st {
    mcGraphNode_t errorFromNode;
    mcGraphNode_t errorNode;
    mcGraphExecUpdateResult result;
} mcGraphExecUpdateResultInfo;

typedef struct mcGraphInstantiateParams_st {
    mcGraphNode_t errNode_out;
    unsigned long long flags;
    mcGraphInstantiateResult result_out;
    mcStream_t uploadStream;
} mcGraphInstantiateParams;

typedef enum mcGraphDependencyType_enum {
    mcGraphDependencyTypeDefault = 0,
    mcGraphDependencyTypeProgrammatic =
        1
} mcGraphDependencyType;

typedef struct mcGraphEdgeData_st {
    unsigned char
        from_port;
    unsigned char to_port;
    unsigned char type;
    unsigned char reserved[5];
} mcGraphEdgeData;

#define mcGraphKernelNodePortDefault 0

#define mcGraphKernelNodePortProgrammatic 1

#define mcGraphKernelNodePortLaunchCompletion 2

typedef struct mcMemcpy3Dparms_st {
    mcArray_t dstArray;
    mcPos dstPos;
    struct mcPitchedPtr dstPtr;
    struct mcExtent extent;
    mcMemcpyKind kind;
    mcArray_t srcArray;
    mcPos srcPos;
    struct mcPitchedPtr srcPtr;
} mcMemcpy3Dparms;

typedef struct mcExternalSemaphoreSignalNodeParams_st {
    mcExternalSemaphore_t *extSemArray;
    const mcExternalSemaphoreSignalParams *paramsArray;
    unsigned int numExtSems;
} mcExternalSemaphoreSignalNodeParams;

typedef struct mcExternalSemaphoreWaitNodeParams_st {
    mcExternalSemaphore_t *extSemArray;
    const mcExternalSemaphoreSignalParams *paramsArray;
    unsigned int numExtSems;
} mcExternalSemaphoreWaitNodeParams;

typedef struct mcHostNodeParams_st {
    mcHostFn_t fn;
    void *userData;
} mcHostNodeParams;

typedef struct mcKernelNodeParams_st {
    void *func;
    dim3 gridDim;
    dim3 blockDim;
    unsigned int sharedMemBytes;
    void **kernelParams;
    void **extra;
} mcKernelNodeParams;

typedef struct mcMemcpyNodeParams_st {
    int flags;
    int reserved[3];
    struct mcMemcpy3DParms copyParams;
} mcMemcpyNodeParams;

typedef struct mcMemsetParams_st {
    void *dst;
    size_t pitch;
    unsigned int value;
    unsigned int elementSize;
    size_t width;
    size_t height;
} mcMemsetParams;

typedef struct mcChildGraphNodeParams_st {
    mcGraph_t graph;
} mcChildGraphNodeParams;

typedef struct mcEventWaitNodeParams_st {
    mcEvent_t event;
} mcEventWaitNodeParams;

typedef struct mcEventRecordNodeParams_st {
    mcEvent_t event;
} mcEventRecordNodeParams;

typedef struct mcMemFreeNodeParams {
    void *dptr;
} mcMemFreeNodeParams;

typedef enum mcStreamCaptureMode_enum {
    mcStreamCaptureModeGlobal = 0,
    mcStreamCaptureModeThreadLocal = 1,
    mcStreamCaptureModeRelaxed     = 2
} mcStreamCaptureMode;

typedef enum mcStreamCaptureStatus_enum {
    mcStreamCaptureStatusNone        = 0,
    mcStreamCaptureStatusActive      = 1,
    mcStreamCaptureStatusInvalidated = 2
} mcStreamCaptureStatus;

typedef enum mcStreamUpdateCaptureDependenciesFlags_enum {
    mcStreamAddCaptureDependencies = 0x0,
    mcStreamSetCaptureDependencies = 0x1
} mcStreamUpdateCaptureDependenciesFlags;

typedef enum mcMultiNodeFabricClusterType_enum {
    mcMNFCNoFabric           = 0x0,
    mcMNFCDragonfly          = 0x1,
    mcMNFCPcieSwitchBox      = 0x2,
    mcMNFCMetaxlinkSwitchBox = 0x3,
    mcMNFCDragonfly16Cube    = 0x4,
    mcMNFCMaxType            = 0x5
} mcMultiNodeFabricClusterType;

typedef enum mcMultiNodeFabricStatus_enum {
    mcFabricConnected = 0x0,
    mcFabricNotReady  = 0x1
} mcMultiNodeFabricStatus;

#define MACA_MAX_METAXLINK_PORT_NUM 7

typedef struct mcFabricInfo_st {
    mcMultiNodeFabricClusterType type;
    uint32_t fabricId;
    uint32_t index;
    uint32_t directLinkGroup;
    uint32_t totalGpu;
    mcMultiNodeFabricStatus status;
} mcFabricInfo;

typedef struct mcMetaxLinkSwitchInfo_st {
    uint32_t switchId;
    uint32_t index;
    uint32_t totalGpu;
    mcMultiNodeFabricStatus status;
} mcMetaxLinkSwitchInfo;

typedef struct mcMetaxLinkPortInfo_st {
    uint32_t nSubSwitch;
    mcMetaxLinkSwitchInfo switchs[MACA_MAX_METAXLINK_PORT_NUM];
} mcMetaxLinkPortInfo;

struct mcGraphicsResource;

enum mcGraphicsRegisterFlags {
    mcGraphicsRegisterFlagsNone     = 0,
    mcGraphicsRegisterFlagsReadOnly = 1,
    mcGraphicsRegisterFlagsWriteDiscard =
        2,
    mcGraphicsRegisterFlagsSurfaceLoadStore =
        4,
    mcGraphicsRegisterFlagsTextureGather =
        8
};

enum mcGraphicsMapFlags {
    mcGraphicsMapFlagsNone     = 0,
    mcGraphicsMapFlagsReadOnly = 1,
    mcGraphicsMapFlagsWriteDiscard =
        2
};

enum mcGraphicsCubeFace {
    mcGraphicsCubeFacePositiveX = 0x00,
    mcGraphicsCubeFaceNegativeX = 0x01,
    mcGraphicsCubeFacePositiveY = 0x02,
    mcGraphicsCubeFaceNegativeY = 0x03,
    mcGraphicsCubeFacePositiveZ = 0x04,
    mcGraphicsCubeFaceNegativeZ = 0x05
};

typedef struct mcGraphicsResource *mcGraphicsResource_t;

enum mcResourceType {
    mcResourceTypeArray          = 0x00,
    mcResourceTypeMipmappedArray = 0x01,
    mcResourceTypeLinear         = 0x02,
    mcResourceTypePitch2D        = 0x03
};

enum mcResourceViewFormat {
    mcResViewFormatNone = 0x00,
    mcResViewFormatUnsignedChar1             = 0x01,
    mcResViewFormatUnsignedChar2             = 0x02,
    mcResViewFormatUnsignedChar4             = 0x03,
    mcResViewFormatSignedChar1               = 0x04,
    mcResViewFormatSignedChar2               = 0x05,
    mcResViewFormatSignedChar4               = 0x06,
    mcResViewFormatUnsignedShort1            = 0x07,
    mcResViewFormatUnsignedShort2            = 0x08,
    mcResViewFormatUnsignedShort4            = 0x09,
    mcResViewFormatSignedShort1              = 0x0a,
    mcResViewFormatSignedShort2              = 0x0b,
    mcResViewFormatSignedShort4              = 0x0c,
    mcResViewFormatUnsignedInt1              = 0x0d,
    mcResViewFormatUnsignedInt2              = 0x0e,
    mcResViewFormatUnsignedInt4              = 0x0f,
    mcResViewFormatSignedInt1                = 0x10,
    mcResViewFormatSignedInt2                = 0x11,
    mcResViewFormatSignedInt4                = 0x12,
    mcResViewFormatHalf1                     = 0x13,
    mcResViewFormatHalf2                     = 0x14,
    mcResViewFormatHalf4                     = 0x15,
    mcResViewFormatFloat1                    = 0x16,
    mcResViewFormatFloat2                    = 0x17,
    mcResViewFormatFloat4                    = 0x18,
    mcResViewFormatUnsignedBlockCompressed1  = 0x19,
    mcResViewFormatUnsignedBlockCompressed2  = 0x1a,
    mcResViewFormatUnsignedBlockCompressed3  = 0x1b,
    mcResViewFormatUnsignedBlockCompressed4  = 0x1c,
    mcResViewFormatSignedBlockCompressed4    = 0x1d,
    mcResViewFormatUnsignedBlockCompressed5  = 0x1e,
    mcResViewFormatSignedBlockCompressed5    = 0x1f,
    mcResViewFormatUnsignedBlockCompressed6H = 0x20,
    mcResViewFormatSignedBlockCompressed6H   = 0x21,
    mcResViewFormatUnsignedBlockCompressed7  = 0x22
};

struct mcResourceDesc {
    enum mcResourceType resType;
    union {
        struct {
            mcArray_t array;
        } array;
        struct {
            mcMipmappedArray_t mipmap;
        } mipmap;
        struct {
            void *devPtr;
            mcChannelFormatDesc desc;
            size_t sizeInBytes;
        } linear;
        struct {
            void *devPtr;
            mcChannelFormatDesc desc;
            size_t width;
            size_t height;
            size_t pitchInBytes;
        } pitch2D;
    } res;
};

struct mcResourceViewDesc {
    enum mcResourceViewFormat format;
    size_t width;
    size_t height;
    size_t depth;
    unsigned int firstMipmapLevel;
    unsigned int lastMipmapLevel;
    unsigned int firstLayer;
    unsigned int lastLayer;
};

enum mcClusterSchedulingPolicy {
    mcClusterSchedulingPolicyDefault = 0,
    mcClusterSchedulingPolicySpread  = 1,
    mcClusterSchedulingPolicyLoadBalancing =
        2
};

typedef struct mcLaunchMemSyncDomainMap_st {
    unsigned char default_;
    unsigned char remote;
} mcLaunchMemSyncDomainMap;

typedef enum mcLaunchMemSyncDomain {
    mcLaunchMemSyncDomainDefault = 0,
    mcLaunchMemSyncDomainRemote  = 1
} mcLaunchMemSyncDomain;

typedef struct mcGraphDeviceNode {
    int deviceUpdatable;
    void *devNode;
} mcGraphDeviceNode_t;

typedef enum mcLaunchAttributeID {
    mcLaunchAttributeIgnore = 0
    ,
    mcLaunchAttributeAccessPolicyWindow = 1
    ,
    mcLaunchAttributeCooperative = 2
    ,
    mcLaunchAttributeSynchronizationPolicy =
        3
    ,
    mcLaunchAttributeClusterDimension = 4
    ,
    mcLaunchAttributeClusterSchedulingPolicyPreference =
        5
    ,
    mcLaunchAttributeProgrammaticStreamSerialization =
        6
    ,
    mcLaunchAttributeProgrammaticEvent = 7
    ,
    mcLaunchAttributePriority = 8
    ,
    mcLaunchAttributeMemSyncDomainMap = 9
    ,
    mcLaunchAttributeMemSyncDomain = 10
    ,
    mcLaunchAttributePreferredClusterDimension = 11
    ,
    mcLaunchAttributeLaunchCompletionEvent =
        12
    ,
    mcLaunchAttributeDeviceUpdatableKernelNode =
        13
    ,
    mcLaunchAttributePreferredSharedMemoryCarveout =
        14
} mcLaunchAttributeID;

typedef union mcLaunchAttributeValue {
    char pad[64];
    struct mcAccessPolicywindow accessPolicyWindow;
    int cooperative;
    enum mcSynchronizationPolicy
        syncPolicy;
    struct {
        unsigned int x;
        unsigned int y;
        unsigned int z;
    } clusterDim;
    enum mcClusterSchedulingPolicy
        clusterSchedulingPolicyPreference;
    int programmaticStreamSerializationAllowed;
    struct {
        mcEvent_t event;
        int flags;
        int triggerAtBlockStart;
    } programmaticEvent;
    int priority;
    mcLaunchMemSyncDomainMap memSyncDomainMap;
    mcLaunchMemSyncDomain
        memSyncDomain;
    struct {
        mcEvent_t event;
        int flags;
    } launchCompletionEvent;
    struct {
        int deviceUpdatable;
        mcGraphDeviceNode_t
            devNode;
    } deviceUpdatableKernelNode;
    unsigned int sharedMemCarveout;
} mcLaunchAttributeValue;

typedef struct mcLaunchAttribute_st {
    mcLaunchAttributeID id;
    char pad[8 - sizeof(mcLaunchAttributeID)];
    mcLaunchAttributeValue val;
} mcLaunchAttribute;

typedef struct mcLaunchConfig_st {
    dim3 gridDim;
    dim3 blockDim;
    size_t dynamicSmemBytes;
    mcStream_t stream;
    mcLaunchAttribute
        *attrs;
    unsigned int numAttrs;
} mcLaunchConfig_t;

typedef struct mcLaunchConfigExtension_st {
    unsigned int gridDimX;
    unsigned int gridDimY;
    unsigned int gridDimZ;
    unsigned int blockDimX;
    unsigned int blockDimY;
    unsigned int blockDimZ;
    unsigned int sharedMemBytes;
    mcStream_t hStream;
    mcLaunchAttribute
        *attrs;
    unsigned int numAttrs;
} mcLaunchConfigExtension;

typedef struct mcConditionalNodeParams_st {
    mcGraphConditionalHandle handle;
    enum mcGraphConditionalNodeType type;
    unsigned int size;
    mcGraph_t *phGraph_out;
} mcConditionalNodeParams;

typedef struct mcGraphNodeParams_st {
    mcGraphNodeType type;
    int reserved0[3];
    union {
        long long reserved1[29];
        mcKernelNodeParams kernel;
        mcMemcpyNodeParams memcpy;
        mcMemsetParams memset;
        mcHostNodeParams host;
        mcChildGraphNodeParams graph;
        mcEventWaitNodeParams eventWait;
        mcEventRecordNodeParams eventRecord;
        mcExternalSemaphoreSignalNodeParams extSemSignal;
        mcExternalSemaphoreWaitNodeParams extSemWait;
        struct mcMemAllocNodeParams alloc;
        mcMemFreeNodeParams free;
        mcConditionalNodeParams conditional;
    };
    long long reserved2;
} mcGraphNodeParams;

#endif

#ifdef __cplusplus
#define __dparm_deprecated(x) [[deprecated(#x)]]
#define __dparm(x) = x
#else
#define __dparm_deprecated(x)
#define __dparm(x)
#endif

#ifdef __cplusplus
extern "C" {
#endif

// --- Compiler launch entry (from mcc/mcc_entry.h) ---
#ifndef _MCC_ENTRY_H_
#define _MCC_ENTRY_H_
uint32_t __mcPushCallConfiguration(dim3 gridDim, dim3 blockDim, size_t sharedMem __dparm(0),
                                   mcStream_t stream __dparm(0));
#endif

// --- Core MACA runtime C API declarations (from mc_runtime_api.h) ---
typedef int mcArrayMapInfo;
mcError_t mcInit(unsigned int flags);
mcError_t mcDeviceGetUuid(mcUuid_t *uuid, mcDevice_t device);
mcError_t mcChooseDevice(int *deviceId, const mcDeviceProp_t *prop);
mcError_t mcDeviceFlushGPUDirectRDMAWrites(enum mcFlushGPUDirectRDMAWritesTarget target,
                                           enum mcFlushGPUDirectRDMAWritesScope scope);
mcError_t mcDeviceGetAttribute(int *value, enum mcDeviceAttribute_t attr, int deviceId);
mcError_t mcDeviceGetFabricInfo(mcFabricInfo *info);
mcError_t mcDeviceGetMetaxLinkPortInfo(mcMetaxLinkPortInfo *info, int deviceId);
mcError_t mcDeviceGetByPCIBusId(int *device, const char *pciBusId);
mcError_t mcDeviceGetCacheConfig(enum mcFuncCache_t *cacheConfig);
mcError_t mcDeviceGetLimit(size_t *pValue, enum mcLimit_t limit);
mcError_t mcDeviceGetP2PAttribute(int *value, enum mcDeviceP2PAttr attr, int srcDevice, int dstDevice);
mcError_t mcDeviceGetPCIBusId(char *pciBusId, int len, int device);
mcError_t mcDeviceGetSharedMemConfig(enum mcSharedMemConfig *pConfig);
mcError_t mcDeviceGetStreamPriorityRange(int *leastPriority, int *greatestPriority);
mcError_t mcDeviceReset(void);
mcError_t mcDeviceSetCacheConfig(enum mcFuncCache_t cacheConfig);
mcError_t mcDeviceSetSharedMemConfig(enum mcSharedMemConfig config);
mcError_t mcDeviceSynchronize(void);
mcError_t mcGetDevice(int *deviceId);
mcError_t mcGetDeviceCount(int *count);
mcError_t mcGetDeviceFlags(unsigned int *flags);
mcError_t mcGetDeviceProperties(mcDeviceProp_t *prop, int deviceId);
mcError_t mcSetDevice(int deviceId);
mcError_t mcSetDeviceFlags(unsigned int flag);
mcError_t mcSetValidDevices(int *deviceArray, int len);
mcError_t mcDeviceComputeCapability_V2(int *major, unsigned char *minor, mcDevice_t device);
mcError_t mcDeviceGet(mcDevice_t *device, int ordinal);
mcError_t mcDeviceGetName(char *name, int len, mcDevice_t device);
mcError_t mcDeviceTotalMem(size_t *totmem, mcDevice_t deivce);
mcError_t mcDeviceGetDefaultMemPool(mcMemPool_t *memPool, mcDevice_t deivce);
mcError_t mcDeviceGetMemPool(mcMemPool_t *memPool, mcDevice_t deivce);
mcError_t mcDeviceReset(void);
mcError_t mcDeviceSetLimit(enum mcLimit_t limit, size_t value);
mcError_t mcDeviceGetLuid(char *luid, unsigned int *deviceNodeMask, mcDevice_t dev);
mcError_t mcDeviceSetMemPool(mcDevice_t dev, mcMemPool_t pool);
mcError_t mcDeviceConfigAsync(enum mcDeviceConfig_t config, void* value, mcStream_t stream);
mcError_t mcStreamCreate(mcStream_t *stream);
mcError_t mcStreamCreateWithFlags(mcStream_t *pStream, unsigned int flags);
mcError_t mcStreamCreateWithPriority(mcStream_t *stream, unsigned int flags, int priority);
mcError_t mcStreamDestroy(mcStream_t stream);
mcError_t mcStreamGetFlags(mcStream_t hStream, unsigned int *flags);
mcError_t mcStreamGetPriority(mcStream_t hStream, int *priority);
mcError_t mcStreamGetCtx(mcStream_t hStream, mcCtx_t *ctx);
mcError_t mcStreamSetAttribute(mcStream_t hStream, mcStreamAttrID attr,
                               const mcStreamAttrValue *value);
mcError_t mcStreamGetAttribute(mcStream_t hStream, mcStreamAttrID attr,
                               mcStreamAttrValue *value_out);
mcError_t mcStreamCopyAttributes(mcStream_t dst, mcStream_t src);
mcError_t mcStreamQuery(mcStream_t stream);
mcError_t mcStreamSynchronize(mcStream_t stream);
mcError_t mcStreamWaitEvent(mcStream_t stream, mcEvent_t event, unsigned int flags __dparm(0));
mcError_t mcStreamAddCallback(mcStream_t stream, mcStreamCallback_t callback, void *userData,
                              unsigned int flags);
mcError_t mcStreamAttachMemAsync(mcStream_t stream, void *devPtr, size_t length __dparm(0),
                                 unsigned int flags __dparm(mcMemAttachSingle));
mcError_t mcStreamBeginCapture(mcStream_t stream, mcStreamCaptureMode mode);
mcError_t mcStreamEndCapture(mcStream_t stream, mcGraph_t *pGraph);
mcError_t mcStreamIsCapturing(mcStream_t stream, mcStreamCaptureStatus *pCaptureStatus);
mcError_t mcStreamGetCaptureInfo(mcStream_t stream, mcStreamCaptureStatus *captureStatus_out,
                                 unsigned long long *id_out __dparm(0),
                                 mcGraph_t *graph_out __dparm(0),
                                 const mcGraphNode_t **dependencies_out __dparm(0),
                                 size_t *numDependencies_out __dparm(0));
mcError_t mcStreamUpdateCaptureDependencies(mcStream_t stream, mcGraphNode_t *dependencies,
                                            size_t numDependencies, unsigned int flags __dparm(0));
mcError_t mcThreadExchangeStreamCaptureMode(mcStreamCaptureMode *mode);
typedef int mcLaunchParm;
mcError_t mcLaunchKernel(const void *function_address, dim3 numBlocks, dim3 dimBlocks, void **args,
                         size_t sharedMemBytes __dparm(0), mcStream_t stream __dparm(0));
mcError_t mcLaunchBatchKernels(const mcLaunchParams* launchParamsList, unsigned int numKernels);
mcError_t mcExtLaunchKernelGGL(void *kernel, dim3 numBlocks, dim3 dimBlocks,
                               void **args, uint32_t sharedMemBytes, mcStream_t stream,
                               mcEvent_t startEvent, mcEvent_t stopEvent, uint32_t flags);
mcError_t __mcRegisterManagedVar(void *mcModule, void **pointer, void *init_value, const char *name,
                                 size_t size, unsigned align);
mcError_t __mcUnRegisterManagedVar(void *pointer);
mcError_t mcModuleLaunchKernel(mcFunction_t f, unsigned int gridDimX, unsigned int gridDimY,
                               unsigned int gridDimZ, unsigned int blockDimX,
                               unsigned int blockDimY, unsigned int blockDimZ,
                               unsigned int sharedMemBytes, mcStream_t hStream, void **kernelParams,
                               void **extra);
mcError_t mcLaunchCooperativeKernel(const void *f, dim3 gridDim, dim3 blockDim,
                                    void **kernelParams, unsigned int sharedMemBytes,
                                    mcStream_t stream);
mcError_t mcLaunchKernelExC(const mcLaunchConfig_t *config, const void *func, void **args);
mcError_t mcLaunchCooperativeKernelMultiDevice(mcLaunchParams *launchParamsList, int numDevices,
                                               unsigned int flags);
mcError_t mcExtLaunchMultiKernelMultiDevice(mcLaunchParams *launchParamsList, int numDevices,
                                            unsigned int flags);
mcError_t mcExtModuleLaunchKernel(mcFunction_t f, uint32_t globalWorkSizeX,
                                  uint32_t globalWorkSizeY, uint32_t globalWorkSizeZ,
                                  uint32_t localWorkSizeX, uint32_t localWorkSizeY,
                                  uint32_t localWorkSizeZ, size_t sharedMemBytes,
                                  mcStream_t hStream, void **kernelParams, void **extra,
                                  mcEvent_t startEvent __dparm(nullptr),
                                  mcEvent_t stopEvent __dparm(nullptr), uint32_t flags __dparm(0));
mcError_t mcHccModuleLaunchKernel(mcFunction_t f, uint32_t globalWorkSizeX,
                                  uint32_t globalWorkSizeY, uint32_t globalWorkSizeZ,
                                  uint32_t localWorkSizeX, uint32_t localWorkSizeY,
                                  uint32_t localWorkSizeZ, size_t sharedMemBytes,
                                  mcStream_t hStream, void **kernelParams, void **extra,
                                  mcEvent_t startEvent __dparm(nullptr),
                                  mcEvent_t stopEvent __dparm(nullptr));
mcError_t mcLaunchHostFunc(mcStream_t stream, mcHostFn_t fn, void *userData);
mcError_t mcFuncGetAttributes(struct mcFuncAttributes *attr, const void *func);
mcError_t mcFuncSetAttribute(const void *func, mcFuncAttribute attr, int value);
mcError_t mcFuncSetCacheConfig(const void *func, enum mcFuncCache_t cacheConfig);
mcError_t mcFuncSetSharedMemConfig(const void *func, enum mcSharedMemConfig config);
mcError_t mcEventCreate(mcEvent_t *event);
mcError_t mcEventCreateWithFlags(mcEvent_t *event, unsigned int flags);
mcError_t mcEventRecord(mcEvent_t event, mcStream_t stream __dparm(nullptr));
mcError_t mcEventRecordWithFlags(mcEvent_t event, mcStream_t stream __dparm(nullptr),
                                 unsigned int flags __dparm(0));
mcError_t mcEventSynchronize(mcEvent_t event);
mcError_t mcEventElapsedTime(float *ms, mcEvent_t start, mcEvent_t stop);
mcError_t mcEventElapsedTimeWithFlags(float *ms, mcEvent_t start, mcEvent_t stop,
                                      unsigned int flag);
mcError_t mcEventQuery(mcEvent_t event);
mcError_t mcEventDestroy(mcEvent_t event);
mcError_t mcOccupancyAvailableDynamicSMemPerBlock(size_t *dynamicSmemSize, const void *f,
                                                  int numBlocks, int blockSize);
mcError_t mcOccupancyMaxPotentialBlockSize(int *gridSize, int *blockSize, const void *f,
                                           size_t dynSharedMemPerBlk, int blockSizeLimit);
mcError_t mcOccupancyMaxPotentialBlockSizeWithFlags(int *gridSize, int *blockSize, const void *f,
                                                    size_t dynSharedMemPerBlk, int blockSizeLimit,
                                                    unsigned int flags);
mcError_t mcOccupancyMaxActiveBlocksPerMultiprocessor(int *numBlocks, const void *f, int blockSize,
                                                      size_t dynamicSMemSize);
mcError_t mcOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(int *numBlocks, const void *f,
                                                               int blockSize,
                                                               size_t dynamicSMemSize,
                                                               unsigned int flags);
mcError_t mcModuleOccupancyMaxActiveBlocksPerMultiprocessor(int *numBlocks, mcFunction_t f,
                                                            int blockSize, size_t dynamicSMemSize);
mcError_t mcRuntimeGetVersion(int *version);
mcError_t mcDriverGetVersion(int *version);
mcError_t mcRuntimeGetFullVersion(int *version, int *branch, int *build);
mcError_t mcGetLastError(void);
mcError_t mcPeekAtLastError(void);
const char *mcGetErrorName(mcError_t mc_error);
const char *mcGetErrorString(mcError_t mc_error);
mcError_t mcExtGetLinkTypeAndHopCount(int device1, int device2, uint32_t *linktype,
                                      uint32_t *hopcount);
mcError_t mcDeviceEnablePeerAccess(int peerDeviceId, unsigned int flags);
mcError_t mcDeviceDisablePeerAccess(int peerDeviceId);
mcError_t mcDeviceCanAccessPeer(int *canAccessPeer, int deviceId, int peerDeviceId);
mcError_t mcCtxEnablePeerAccess(mcCtx_t peerContext, unsigned int Flags);
mcError_t mcCtxDisablePeerAccess(mcCtx_t peerContext);
mcError_t mcIpcGetEventHandle(mcIpcEventHandle_t *ipc_hdl, mcEvent_t event);
mcError_t mcIpcOpenEventHandle(mcEvent_t *event, mcIpcEventHandle_t ipc_hdl);
mcError_t mcIpcGetMemHandle(mcIpcMemHandle_t *handle, void *devPtr);
mcError_t mcIpcGetMemHandleCross(mcIpcMemHandle_t *handle, void *devPtr);
mcError_t mcIpcGetMemHandleCross_v2(mcIpcCrossMemHandle_t *handle, void *devPtr);
mcError_t mcIpcOpenMemHandle(void **devPtr, mcIpcMemHandle_t handle, unsigned int flags);
mcError_t mcIpcOpenMemHandleCross(void **devPtr, mcIpcMemHandle_t handle, unsigned int flags);
mcError_t mcIpcOpenMemHandleCross_v2(void **devPtr, mcIpcCrossMemHandle_t *handle, unsigned int flags);
mcError_t mcIpcCloseMemHandle(void *devPtr);
mcError_t mcMemGetHandleForAddressRange(void* handle, void* dptr, size_t size, int handleType, unsigned long long flags);
mcError_t mcMemOpenHandleForAddressRange(int fd, void **devPtr, size_t* metadata_size, void** metadata);
mcError_t mcMemUnmapHandleForAddressRange(void *devPtr);
mcError_t mcMalloc(void **ptr, size_t bytesize);
mcError_t mcFree(void *ptr);
mcError_t mcMallocHost(void **ptr, size_t size, unsigned int flags __dparm(mcMallocHostDefault));
mcError_t mcFreeHost(void *ptr);
mcError_t mcMallocPitch(void **ptr, size_t *pitch, size_t width, size_t height);
mcError_t mcMalloc3D(struct mcPitchedPtr *pitchedDevPtr, struct mcExtent extent);
mcError_t mcHostRegister(void *hostPtr, size_t sizeBytes,
                         unsigned int flags __dparm(mcHostRegisterDefault));
mcError_t mcHostUnregister(void *hostPtr);
mcError_t mcHostGetDevicePointer(void **devPtr, void *hostPtr, unsigned int flags __dparm(0));
mcError_t mcHostGetFlags(unsigned int *flagsPtr, void *hostPtr);
mcError_t mcExtMallocWithFlags(void **ptr, size_t sizeBytes, unsigned int flags);
mcError_t mcMemcpy(void *dst, const void *src, size_t count, mcMemcpyKind kind);
mcError_t mcMemcpyAsync(void *dst, const void *src, size_t count, mcMemcpyKind kind,
                        mcStream_t stream __dparm(0));
mcError_t mcMemcpyWithStream(void *dst, const void *src, size_t sizeBytes, mcMemcpyKind kind,
                             mcStream_t stream);
mcError_t mcMemcpyPeer(void *dst, int dstDevice, const void *src, int srcDevice, size_t sizeBytes);
mcError_t mcMemcpyPeerAsync(void *dst, int dstDevice, const void *src, int srcDevice,
                            size_t sizeBytes, mcStream_t stream);
mcError_t mcMemcpyParam2D(const mc_Memcpy2D *pCopy);
mcError_t mcMemcpyParam2DAsync(const mc_Memcpy2D *pCopy, mcStream_t stream __dparm(0));
mcError_t mcMemcpyParam3D(const mc_Memcpy3D *pCopy);
mcError_t mcMemcpyParam3DAsync(const mc_Memcpy3D *pCopy, mcStream_t hStream);
mcError_t mcMemcpy2D(void *dst, size_t dpitch, const void *src, size_t spitch, size_t width,
                     size_t height, mcMemcpyKind kind);
mcError_t mcMemcpy2DAsync(void *dst, size_t dpitch, const void *src, size_t spitch, size_t width,
                          size_t height, mcMemcpyKind kind, mcStream_t stream);
mcError_t mcGetSymbolAddress(void **devPtr, const void *symbol);
mcError_t mcGetSymbolSize(size_t *size, const void *symbol);
mcError_t mcMemcpyFromSymbol(void *dst, const void *symbol, size_t sizeBytes,
                             size_t offset __dparm(0), mcMemcpyKind kind __dparm(mcMemcpyDefault));
mcError_t mcMemcpyFromSymbolAsync(void *dst, const void *symbol, size_t sizeBytes,
                                  size_t offset __dparm(0),
                                  mcMemcpyKind kind __dparm(mcMemcpyDefault),
                                  mcStream_t stream __dparm(nullptr));
mcError_t mcMemcpyToSymbol(const void *symbol, const void *src, size_t sizeBytes,
                           size_t offset __dparm(0), mcMemcpyKind kind __dparm(mcMemcpyDefault));
mcError_t mcMemcpyToSymbolAsync(const void *symbol, const void *src, size_t sizeBytes,
                                size_t offset __dparm(0),
                                mcMemcpyKind kind __dparm(mcMemcpyDefault),
                                mcStream_t stream __dparm(nullptr));
mcError_t mcMemcpy2DUnaligned(const mc_Memcpy2D *pCopy);
mcError_t mcMemcpy3D(const struct mcMemcpy3DParms *pCopy);
mcError_t mcMemcpy3DAsync(const struct mcMemcpy3DParms *pCopy, mcStream_t hStream);
mcError_t mcMemcpy3DPeer(const struct mcMemcpy3DParms *pCopy);
mcError_t mcMemcpy3DPeerAsync(const struct mcMemcpy3DParms *pCopy, mcStream_t hStream);
mcError_t mcMemcpyDtoD(mcDeviceptr_t dstDevice, mcDeviceptr_t srcDevice, size_t ByteCount);
mcError_t mcMemcpyDtoDAsync(mcDeviceptr_t dstDevice, mcDeviceptr_t srcDevice, size_t ByteCount,
                            mcStream_t hStream);
mcError_t mcMemcpyDtoH(void *dstHost, mcDeviceptr_t srcDevice, size_t ByteCount);
mcError_t mcMemcpyDtoHAsync(void *dstHost, mcDeviceptr_t srcDevice, size_t ByteCount,
                            mcStream_t hStream);
mcError_t mcMemcpyHtoD(mcDeviceptr_t dstDevice, const void *srcHost, size_t ByteCount);
mcError_t mcMemcpyHtoDAsync(mcDeviceptr_t dstDevice, const void *srcHost, size_t ByteCount,
                            mcStream_t hStream);
mcError_t mcMemset(void *dst, int value, size_t sizeBytes);
mcError_t mcMemsetAsync(void *dst, int value, size_t sizeBytes, mcStream_t stream);
mcError_t mcMemset2D(void *dst, size_t pitch, int value, size_t width, size_t height);
mcError_t mcMemset2DAsync(void *dst, size_t pitch, int value, size_t width, size_t height,
                          mcStream_t stream);
mcError_t mcMemset3D(struct mcPitchedPtr pitchedDevPtr, int value, struct mcExtent extent);
mcError_t mcMemset3DAsync(struct mcPitchedPtr pitchedDevPtr, int value, struct mcExtent extent,
                          mcStream_t stream);
mcError_t mcMemsetD8(mcDeviceptr_t dstDevice, unsigned char mValue, size_t mSize);
mcError_t mcMemsetD8Async(mcDeviceptr_t dstDevice, unsigned char mValue, size_t mSize,
                          mcStream_t hStream);
mcError_t mcMemsetD16(mcDeviceptr_t dstDevice, unsigned short mValue, size_t mSize);
mcError_t mcMemsetD16Async(mcDeviceptr_t dstDevice, unsigned short mValue, size_t mSize,
                           mcStream_t hStream);
mcError_t mcMemsetD32(mcDeviceptr_t dstDevice, unsigned int mValue, size_t mSize);
mcError_t mcMemsetD32Async(mcDeviceptr_t dstDevice, unsigned int mValue, size_t mSize,
                           mcStream_t hStream);
mcError_t mcMemsetD2D8(mcDeviceptr_t dstDevice, size_t dstPitch, unsigned char mValue,
                       size_t mWidth, size_t mHeight);
mcError_t mcMemsetD2D8Async(mcDeviceptr_t dstDevice, size_t dstPitch, unsigned char mValue,
                            size_t mWidth, size_t mHeight, mcStream_t hStream);
mcError_t mcMemsetD2D16(mcDeviceptr_t dstDevice, size_t dstPitch, unsigned short mValue,
                        size_t mWidth, size_t mHeight);
mcError_t mcMemsetD2D16Async(mcDeviceptr_t dstDevice, size_t dstPitch, unsigned short mValue,
                             size_t mWidth, size_t mHeight, mcStream_t hStream);
mcError_t mcMemsetD2D32(mcDeviceptr_t dstDevice, size_t dstPitch, unsigned int mValue,
                        size_t mWidth, size_t mHeight);
mcError_t mcMemsetD2D32Async(mcDeviceptr_t dstDevice, size_t dstPitch, unsigned int mValue,
                             size_t mWidth, size_t mHeight, mcStream_t hStream);
mcError_t mcMallocManaged(void **dev_ptr, size_t size,
                          unsigned int flags __dparm(mcMemAttachGlobal));
mcError_t mcMemAdvise(const void *dev_ptr, size_t count, mcMemoryAdvise_t advice, int device);
mcError_t mcMemPrefetchAsync(const void *dev_ptr, size_t count, int device,
                             mcStream_t stream __dparm(0));
mcError_t mcMemGetInfo(size_t *free, size_t *total);
mcError_t mcMemGetAddressRange(mcDeviceptr_t *base, size_t *size, mcDeviceptr_t ptr);
mcError_t mcMemPtrGetInfo(void *ptr, size_t *size);
mcError_t mcMemRangeGetAttribute(void *data, size_t data_size, mcMemRangeAttribute_t attribute,
                                 const void *dev_ptr, size_t count);
mcError_t mcMemRangeGetAttributes(void **data, size_t *data_sizes,
                                  mcMemRangeAttribute_t *attributes, size_t num_attributes,
                                  const void *dev_ptr, size_t count);
mcError_t mcPointerGetAttributes(mcPointerAttribute_t *attributes, const void *ptr);
mcError_t mcPointerGetAttribute(void *data, mcPointerAttributeType_t attribute_type,
                                mcDeviceptr_t ptr);
mcError_t mcPointerSetAttribute(void *data, mcPointerAttributeType_t attribute, mcDeviceptr_t ptr);
mcError_t mcFreeArray(mcArray *array);
mcError_t mcMemcpyToArray(mcArray *dst, size_t wOffset, size_t hOffset, const void *src,
                          size_t count, mcMemcpyKind kind);
mcError_t mcMemcpy2DToArray(mcArray *dst, size_t wOffset, size_t hOffset, const void *src,
                            size_t spitch, size_t width, size_t height, mcMemcpyKind kind);
mcError_t mcLinkAddData(mcLinkState_t state, mcJitInputType type, void *data, size_t size,
                        const char *name, unsigned int numOptions, mcJitOption *options,
                        void **optionValues);
mcError_t mcLinkAddFile(mcLinkState_t state, mcJitInputType type, const char *path,
                        unsigned int numOptions, mcJitOption *options, void **optionValues);
mcError_t mcLinkComplete(mcLinkState_t state, void **dataOut, size_t *sizeOut);
mcError_t mcLinkCreate(unsigned int numOptions, mcJitOption *options, void **optionValues,
                       mcLinkState_t *stateOut);
mcError_t mcLinkDestroy(mcLinkState_t state);
mcError_t mcModuleLoad(mcModule_t *module, const char *fname);
mcError_t mcModuleUnload(mcModule_t module);
mcError_t mcModuleGetFunction(mcFunction_t *function, mcModule_t module, const char *kname);
mcError_t mcGetFuncBySymbol(mcFunction_t *functionPtr, const void *symbolPtr);
mcError_t mcFuncGetAttribute(int *value, mcFunction_attribute attrib, mcFunction_t hfunc);
mcError_t mcFuncGetModule(mcModule_t *module, mcFunction_t f);
mcError_t mcModuleLoadData(mcModule_t *module, const void *image);
mcError_t mcModuleLoadDataEx(mcModule_t *module, const void *image, unsigned int numOptions,
                             mcJitOption *options, void **optionValues);
mcError_t mcModuleLoadFatBinary(mcModule_t *module, const void *fatbin);
mcError_t mcModuleGetGlobal(mcDeviceptr_t *dptr, size_t *bytes, mcModule_t hmod, const char *name);
mcError_t mcCtxCreate(mcCtx_t *pctx, unsigned int flags, mcDevice_t dev);
mcError_t mcCtxDestroy(mcCtx_t ctx);
mcError_t mcCtxSetCacheConfig(enum mcFuncCache_t config);
mcError_t mcCtxGetCacheConfig(enum mcFuncCache_t *pconfig);
mcError_t mcCtxSetCurrent(mcCtx_t ctx);
mcError_t mcCtxGetCurrent(mcCtx_t *pctx);
mcError_t mcCtxGetDevice(mcDevice_t *device);
mcError_t mcCtxGetFlags(unsigned int *flags);
mcError_t mcCtxGetLimit(size_t *val, enum mcLimit_t limit);
mcError_t mcCtxPushCurrent(mcCtx_t ctx);
mcError_t mcCtxPopCurrent(mcCtx_t *pctx);
mcError_t mcCtxResetPersistingL2Cache();
mcError_t mcCtxSetSharedMemConfig(enum mcSharedMemConfig config);
mcError_t mcCtxGetSharedMemConfig(enum mcSharedMemConfig *pConfig);
mcError_t mcCtxGetStreamPriorityRange(int *leastPriority, int *greatestPriority);
mcError_t mcCtxGetApiVersion(mcCtx_t ctx, unsigned int *version);
mcError_t mcCtxSynchronize();
mcError_t mcCtxCreate_v3(mcCtx_t *pctx, mcExecAffinityParam *paramsArray, int numParams,
                         unsigned int flags, mcDevice_t dev);
mcError_t mcCtxGetExecAffinity(mcExecAffinityParam *pExecAffinity, mcExecAffinityType type);
mcError_t mcCtxSetLimit(enum mcLimit_t limit, size_t value);
mcError_t mcDevicePrimaryCtxGetState(mcDevice_t dev, unsigned int *flags, int *active);
mcError_t mcDevicePrimaryCtxReset(mcDevice_t dev);
mcError_t mcDevicePrimaryCtxRetain(mcCtx_t *pctx, mcDevice_t dev);
mcError_t mcDevicePrimaryCtxSetFlags(mcDevice_t dev, unsigned int flags);
mcError_t mcMemAddressReserve(mcDeviceptr_t *ptr, size_t size, size_t alignment, mcDeviceptr_t addr,
                              unsigned long long flags);
mcError_t mcMemAddressFree(mcDeviceptr_t ptr, size_t size);
mcError_t mcMemCreate(mcMemGenericAllocationHandle *handle, size_t size,
                      const mcMemAllocationProp *prop, unsigned long long flags);
mcError_t mcMemRelease(mcMemGenericAllocationHandle handle);
mcError_t mcMemMap(mcDeviceptr_t ptr, size_t size, size_t offset,
                   mcMemGenericAllocationHandle handle, unsigned long long flags);
mcError_t mcMemUnmap(mcDeviceptr_t ptr, size_t size);
mcError_t mcMemSetAccess(mcDeviceptr_t ptr, size_t size, const struct mcMemAccessDesc *desc, size_t count);
mcError_t mcMemGetAccess(unsigned long long *flags, const struct mcMemLocation *location,
                         mcDeviceptr_t ptr);
mcError_t mcMemGetAllocationGranularity(size_t *granularity, const mcMemAllocationProp *prop,
                                        mcMemAllocationGranularity_flags option);
mcError_t mcMemGetAllocationPropertiesFromHandle(mcMemAllocationProp *prop,
                                                 mcMemGenericAllocationHandle handle);
mcError_t mcMemRetainAllocationHandle(mcMemGenericAllocationHandle *handle, void *addr);
mcError_t mcMemImportFromShareableHandle(mcMemGenericAllocationHandle *handle,
                                         void *shareableHandle,
                                         enum mcMemAllocationHandleType shHandleType);
mcError_t mcMemExportToShareableHandle(void *shareableHandle, mcMemGenericAllocationHandle handle,
                                       enum mcMemAllocationHandleType handleType,
                                       unsigned long long flags);
mcError_t mcStreamWaitValue32(mcStream_t stream, void *ptr, uint32_t value, unsigned int flags);
mcError_t mcStreamWaitValue64(mcStream_t stream, void *ptr, uint64_t value, unsigned int flags);
mcError_t mcStreamWriteValue32(mcStream_t stream, void *ptr, uint32_t value, unsigned int flags);
mcError_t mcStreamWriteValue64(mcStream_t stream, void *ptr, uint64_t value, unsigned int flags);
mcError_t mcFreeAsync(void *devPtr, mcStream_t hStream);
mcError_t mcMallocAsync(void **devPtr, size_t size, mcStream_t hStream);
mcError_t mcMallocFromPoolAsync(void **ptr, size_t size, mcMemPool_t memPool, mcStream_t stream);
mcError_t mcMemAllocAsync(mcDeviceptr_t *dptr, size_t bytesize, mcStream_t hStream);
mcError_t mcMemAllocFromPoolAsync(mcDeviceptr_t *dptr, size_t bytesize, mcMemPool_t pool,
                                  mcStream_t hStream);
mcError_t mcMemFreeAsync(mcDeviceptr_t dptr, mcStream_t hStream);
mcError_t mcMemPoolCreate(mcMemPool_t *memPool, const struct mcMemPoolProps *poolProps);
mcError_t mcMemPoolDestroy(mcMemPool_t memPool);
mcError_t mcMemPoolExportPointer(struct mcMemPoolPtrExportData *exportData, void *ptr);
mcError_t mcMemPoolExportToShareableHandle(void *sharedHandle, mcMemPool_t memPool,
                                           enum mcMemAllocationHandleType handleType,
                                           unsigned int flags);
mcError_t mcMemPoolGetAccess(enum mcMemAccessFlags *flags, mcMemPool_t memPool, struct mcMemLocation *location);
mcError_t mcMemPoolGetAttribute(mcMemPool_t memPool, enum mcMemPoolAttr attr, void *value);
mcError_t mcMemPoolImportFromShareableHandle(mcMemPool_t *memPool, void *sharedHandle,
                                             enum mcMemAllocationHandleType handleType,
                                             unsigned int flags);
mcError_t mcMemPoolImportPointer(void **ptr, mcMemPool_t memPool, struct mcMemPoolPtrExportData *exportData);
mcError_t mcMemPoolSetAccess(mcMemPool_t memPool, const struct mcMemAccessDesc *descList, size_t count);
mcError_t mcMemPoolSetAttribute(mcMemPool_t memPool, enum mcMemPoolAttr attr, void *value);
mcError_t mcMemPoolTrimTo(mcMemPool_t memPool, size_t minBytesToKeep);
mcError_t mcMulticastCreate(mcMemGenericAllocationHandle *mcHandle, const mcMulticastObjectProp *prop);
mcError_t mcMulticastAddDevice(mcMemGenericAllocationHandle mcHandle, mcDevice_t dev);
mcError_t mcMulticastBindMem(mcMemGenericAllocationHandle mcHandle, size_t mcOffset, mcMemGenericAllocationHandle memHandle, size_t memOffset, size_t size, unsigned long long flags);
mcError_t mcMulticastBindAddr(mcMemGenericAllocationHandle mcHandle, size_t mcOffset, mcDeviceptr_t memptr, size_t size, unsigned long long flags);
mcError_t mcMulticastUnbind(mcMemGenericAllocationHandle mcHandle, mcDevice_t dev, size_t mcOffset, size_t size);
mcError_t mcMulticastGetGranularity(size_t *granularity, const mcMulticastObjectProp *prop, mcMulticastGranularity_flags option);
mcError_t mcExtGetLinkTypeAndHopCount(int device1, int device2, uint32_t *linktype,
                                      uint32_t *hopcount);
mcError_t mcExtGetLinkTypeAndSpeedWidth(int device1, int device2, uint32_t *linktype,
                                      uint32_t *speed, uint32_t *width);
mcError_t mcGetDriverEntryPoint(const char *symbol, void **funcPtr, unsigned long long flags);
mcError_t mcGetProcAddress(const char *symbol, void **pfn, int mcVersion, uint64_t flags);
mcError_t mcDeviceGetGraphMemAttribute(int device, mcGraphMemAttributeType attr, void *value);
mcError_t mcDeviceGraphMemTrim(int device);
mcError_t mcDeviceSetGraphMemAttribute(int device, mcGraphMemAttributeType attr, void *value);
mcError_t mcGraphAddChildGraphNode(mcGraphNode_t *pGraphNode, mcGraph_t graph,
                                   const mcGraphNode_t *pDependencies, size_t numDependencies,
                                   mcGraph_t childGraph);
mcError_t mcGraphAddDependencies(mcGraph_t graph, const mcGraphNode_t *from,
                                 const mcGraphNode_t *to, size_t numDependencies);
mcError_t mcGraphAddEmptyNode(mcGraphNode_t *pGraphNode, mcGraph_t graph,
                              const mcGraphNode_t *pDependencies, size_t numDependencies);
mcError_t mcGraphAddEventRecordNode(mcGraphNode_t *pGraphNode, mcGraph_t graph,
                                    const mcGraphNode_t *pDependencies, size_t numDependencies,
                                    mcEvent_t event);
mcError_t mcGraphAddEventWaitNode(mcGraphNode_t *pGraphNode, mcGraph_t graph,
                                  const mcGraphNode_t *pDependencies, size_t numDependencies,
                                  mcEvent_t event);
__dparm_deprecated(mcGraphAddExternalSemaphoresSignalNode is not supported yet!)
mcError_t mcGraphAddExternalSemaphoresSignalNode(mcGraphNode_t *pGraphNode, mcGraph_t graph,
                                       const mcGraphNode_t *pDependencies, size_t numDependencies,
                                       const mcExternalSemaphoreSignalNodeParams *nodeParams);
__dparm_deprecated(mcGraphAddExternalSemaphoresWaitNode is not supported yet!)
mcError_t mcGraphAddExternalSemaphoresWaitNode(mcGraphNode_t *pGraphNode, mcGraph_t graph,
                                               const mcGraphNode_t *pDependencies,
                                               size_t numDependencies,
                                               const mcExternalSemaphoreWaitNodeParams *nodeParams);
mcError_t mcGraphAddHostNode(mcGraphNode_t *pGraphNode, mcGraph_t graph,
                             const mcGraphNode_t *pDependencies, size_t numDependencies,
                             const mcHostNodeParams *pNodeParams);
mcError_t mcGraphAddKernelNode(mcGraphNode_t *pGraphNode, mcGraph_t graph,
                               const mcGraphNode_t *pDependencies, size_t numDependencies,
                               const mcKernelNodeParams *pNodeParams);
mcError_t mcGraphAddMemAllocNode(mcGraphNode_t *pGraphNode, mcGraph_t graph,
                                 const mcGraphNode_t *pDependencies, size_t numDependencies,
                                 struct mcMemAllocNodeParams *nodeParams);
mcError_t mcGraphAddMemFreeNode(mcGraphNode_t *pGraphNode, mcGraph_t graph,
                                const mcGraphNode_t *pDependencies, size_t numDependencies,
                                void *dptr);
mcError_t mcGraphAddMemcpyNode(mcGraphNode_t *pGraphNode, mcGraph_t graph,
                               const mcGraphNode_t *pDependencies, size_t numDependencies,
                               const struct mcMemcpy3DParms *pCopyParams);
mcError_t mcGraphAddMemcpyNode1D(mcGraphNode_t *pGraphNode, mcGraph_t graph,
                                 const mcGraphNode_t *pDependencies, size_t numDependencies,
                                 void *dst, const void *src, size_t count, mcMemcpyKind kind);
mcError_t mcGraphAddMemcpyNodeFromSymbol(mcGraphNode_t *pGraphNode, mcGraph_t graph,
                                         const mcGraphNode_t *pDependencies, size_t numDependencies,
                                         void *dst, const void *symbol, size_t count, size_t offset,
                                         mcMemcpyKind kind);
mcError_t mcGraphAddMemcpyNodeToSymbol(mcGraphNode_t *pGraphNode, mcGraph_t graph,
                                       const mcGraphNode_t *pDependencies, size_t numDependencies,
                                       const void *symbol, const void *src, size_t count,
                                       size_t offset, mcMemcpyKind kind);
mcError_t mcGraphAddMemsetNode(mcGraphNode_t *pGraphNode, mcGraph_t graph,
                               const mcGraphNode_t *pDependencies, size_t numDependencies,
                               const mcMemsetParams *pMemsetParams);
mcError_t mcGraphChildGraphNodeGetGraph(mcGraphNode_t node, mcGraph_t *pGraph);
mcError_t mcGraphClone(mcGraph_t *pGraphClone, mcGraph_t originalGraph);
mcError_t mcGraphCreate(mcGraph_t *pGraph, unsigned int flags);
mcError_t mcGraphDebugDotPrint(mcGraph_t graph, const char *path, unsigned int flags);
mcError_t mcGraphDestroy(mcGraph_t graph);
mcError_t mcGraphDestroyNode(mcGraphNode_t node);
mcError_t mcGraphEventRecordNodeGetEvent(mcGraphNode_t node, mcEvent_t *event_out);
mcError_t mcGraphEventRecordNodeSetEvent(mcGraphNode_t node, mcEvent_t event);
mcError_t mcGraphEventWaitNodeGetEvent(mcGraphNode_t node, mcEvent_t *event_out);
mcError_t mcGraphEventWaitNodeSetEvent(mcGraphNode_t node, mcEvent_t event);
mcError_t mcGraphExecChildGraphNodeSetParams(mcGraphExec_t hGraphExec, mcGraphNode_t node,
                                             mcGraph_t childGraph);
mcError_t mcGraphExecDestroy(mcGraphExec_t graphExec);
mcError_t mcGraphExecEventRecordNodeSetEvent(mcGraphExec_t hGraphExec, mcGraphNode_t hNode,
                                             mcEvent_t event);
mcError_t mcGraphExecEventWaitNodeSetEvent(mcGraphExec_t hGraphExec, mcGraphNode_t hNode,
                                           mcEvent_t event);
__dparm_deprecated(mcGraphExecExternalSemaphoresSignalNodeSetParams is not supported yet!)
mcError_t mcGraphExecExternalSemaphoresSignalNodeSetParams(
            mcGraphExec_t hGraphExec, mcGraphNode_t hNode,
            const mcExternalSemaphoreSignalNodeParams *nodeParams);
__dparm_deprecated(mcGraphExecExternalSemaphoresWaitNodeSetParams is not supported yet!)
mcError_t
mcGraphExecExternalSemaphoresWaitNodeSetParams(mcGraphExec_t hGraphExec, mcGraphNode_t hNode,
                                               const mcExternalSemaphoreWaitNodeParams *nodeParams);
mcError_t mcGraphExecHostNodeSetParams(mcGraphExec_t hGraphExec, mcGraphNode_t node,
                                       const mcHostNodeParams *pNodeParams);
mcError_t mcGraphExecKernelNodeSetParams(mcGraphExec_t hGraphExec, mcGraphNode_t node,
                                         const mcKernelNodeParams *pNodeParams);
mcError_t mcGraphExecMemcpyNodeSetParams(mcGraphExec_t hGraphExec, mcGraphNode_t node,
                                         const struct mcMemcpy3DParms *pNodeParams);
mcError_t mcGraphExecMemcpyNodeSetParams1D(mcGraphExec_t hGraphExec, mcGraphNode_t node, void *dst,
                                           const void *src, size_t count, mcMemcpyKind kind);
mcError_t mcGraphExecMemcpyNodeSetParamsFromSymbol(mcGraphExec_t hGraphExec, mcGraphNode_t node,
                                                   void *dst, const void *symbol, size_t count,
                                                   size_t offset, mcMemcpyKind kind);
mcError_t mcGraphExecMemcpyNodeSetParamsToSymbol(mcGraphExec_t hGraphExec, mcGraphNode_t node,
                                                 const void *symbol, const void *src, size_t count,
                                                 size_t offset, mcMemcpyKind kind);
mcError_t mcGraphExecMemsetNodeSetParams(mcGraphExec_t hGraphExec, mcGraphNode_t node,
                                         const mcMemsetParams *pNodeParams);
mcError_t mcGraphExecUpdate(mcGraphExec_t hGraphExec, mcGraph_t hGraph,
                            mcGraphNode_t *hErrorNode_out,
                            mcGraphExecUpdateResult *updateResult_out);
__dparm_deprecated(mcGraphExternalSemaphoresSignalNodeGetParams is not supported yet!)
mcError_t mcGraphExternalSemaphoresSignalNodeGetParams(mcGraphNode_t hNode,
                                             mcExternalSemaphoreSignalNodeParams *params_out);
__dparm_deprecated(mcGraphExternalSemaphoresSignalNodeSetParams is not supported yet!)
mcError_t mcGraphExternalSemaphoresSignalNodeSetParams(mcGraphNode_t hNode,
                                             const mcExternalSemaphoreSignalNodeParams *nodeParams);
__dparm_deprecated(mcGraphExternalSemaphoresWaitNodeGetParams is not supported yet!)
mcError_t mcGraphExternalSemaphoresWaitNodeGetParams(mcGraphNode_t hNode,
                                                     mcExternalSemaphoreWaitNodeParams *params_out);
__dparm_deprecated(mcGraphExternalSemaphoresWaitNodeSetParams is not supported yet!)
mcError_t mcGraphExternalSemaphoresWaitNodeSetParams(mcGraphNode_t hNode,
                                           const mcExternalSemaphoreWaitNodeParams *nodeParams);
mcError_t mcGraphGetEdges(mcGraph_t graph, mcGraphNode_t *from, mcGraphNode_t *to,
                          size_t *numEdges);
mcError_t mcGraphGetNodes(mcGraph_t graph, mcGraphNode_t *nodes, size_t *numNodes);
mcError_t mcGraphGetRootNodes(mcGraph_t graph, mcGraphNode_t *pRootNodes, size_t *pNumRootNodes);
mcError_t mcGraphHostNodeGetParams(mcGraphNode_t node, mcHostNodeParams *pNodeParams);
mcError_t mcGraphHostNodeSetParams(mcGraphNode_t node, const mcHostNodeParams *pNodeParams);
mcError_t mcGraphInstantiate(mcGraphExec_t *pGraphExec, mcGraph_t graph, mcGraphNode_t *pErrorNode,
                             char *pLogBuffer, size_t bufferSize);
mcError_t mcGraphInstantiateWithFlags(mcGraphExec_t *pGraphExec, mcGraph_t graph,
                                      unsigned long long flags);
mcError_t mcGraphInstantiateWithParams(mcGraphExec_t *pGraphExec, mcGraph_t graph,
                                       mcGraphInstantiateParams *instantiateParams);
mcError_t mcGraphExecGetFlags(mcGraphExec_t graphExec, unsigned long long *flags);
mcError_t mcGraphKernelNodeCopyAttributes(mcGraphNode_t hDst, mcGraphNode_t hSrc);
mcError_t mcGraphKernelNodeGetAttribute(mcGraphNode_t hNode, mcKernelNodeAttrID attr,
                                        mcKernelNodeAttrValue *value_out);
mcError_t mcGraphKernelNodeGetParams(mcGraphNode_t node, mcKernelNodeParams *pNodeParams);
mcError_t mcGraphKernelNodeSetAttribute(mcGraphNode_t hNode, mcKernelNodeAttrID attr,
                                        const mcKernelNodeAttrValue *value);
mcError_t mcGraphKernelNodeSetParams(mcGraphNode_t node, const mcKernelNodeParams *pNodeParams);
mcError_t mcGraphLaunch(mcGraphExec_t graphExec, mcStream_t stream);
mcError_t mcGraphMemAllocNodeGetParams(mcGraphNode_t node, struct mcMemAllocNodeParams *params_out);
mcError_t mcGraphMemFreeNodeGetParams(mcGraphNode_t node, void *dptr_out);
mcError_t mcGraphMemcpyNodeGetParams(mcGraphNode_t node, struct mcMemcpy3DParms *pNodeParams);
mcError_t mcGraphMemcpyNodeSetParams(mcGraphNode_t node, const struct mcMemcpy3DParms *pNodeParams);
mcError_t mcGraphMemcpyNodeSetParams1D(mcGraphNode_t node, void *dst, const void *src, size_t count,
                                       mcMemcpyKind kind);
mcError_t mcGraphMemcpyNodeSetParamsFromSymbol(mcGraphNode_t node, void *dst, const void *symbol,
                                               size_t count, size_t offset, mcMemcpyKind kind);
mcError_t mcGraphMemcpyNodeSetParamsToSymbol(mcGraphNode_t node, const void *symbol,
                                             const void *src, size_t count, size_t offset,
                                             mcMemcpyKind kind);
mcError_t mcGraphMemsetNodeGetParams(mcGraphNode_t node, mcMemsetParams *pNodeParams);
mcError_t mcGraphMemsetNodeSetParams(mcGraphNode_t node, const mcMemsetParams *pNodeParams);
mcError_t mcGraphNodeFindInClone(mcGraphNode_t *pNode, mcGraphNode_t originalNode,
                                 mcGraph_t clonedGraph);
mcError_t mcGraphNodeGetDependencies(mcGraphNode_t node, mcGraphNode_t *pDependencies,
                                     size_t *pNumDependencies);
mcError_t mcGraphNodeGetDependentNodes(mcGraphNode_t node, mcGraphNode_t *pDependentNodes,
                                       size_t *pNumDependentNodes);
mcError_t mcGraphNodeGetEnabled(mcGraphExec_t hGraphExec, mcGraphNode_t hNode,
                                unsigned int *isEnabled);
mcError_t mcGraphNodeGetType(mcGraphNode_t node, mcGraphNodeType *pType);
mcError_t mcGraphNodeSetEnabled(mcGraphExec_t hGraphExec, mcGraphNode_t hNode,
                                unsigned int isEnabled);
mcError_t mcGraphReleaseUserObject(mcGraph_t graph, mcUserObject_t object,
                                   unsigned int count __dparm(1));
mcError_t mcGraphRemoveDependencies(mcGraph_t graph, const mcGraphNode_t *from,
                                    const mcGraphNode_t *to, size_t numDependencies);
mcError_t mcGraphRetainUserObject(mcGraph_t graph, mcUserObject_t object,
                                  unsigned int count __dparm(1), unsigned int flags __dparm(0));
mcError_t mcGraphUpload(mcGraphExec_t graphExec, mcStream_t stream);
mcError_t mcUserObjectCreate(mcUserObject_t *object_out, void *ptr, mcHostFn_t destroy,
                             unsigned int initialRefcount, unsigned int flags);
mcError_t mcUserObjectRelease(mcUserObject_t object, unsigned int count __dparm(1));
mcError_t mcUserObjectRetain(mcUserObject_t object, unsigned int count __dparm(1));
mcError_t mcSetSubDevice(int deviceId, int subDeviceId);
mcError_t mcGetSubDevice(int *deviceId, int *subDeviceId);
mcError_t mcGetSubDeviceCount(int deviceId, int *count);
mcError_t mcMemRemap(void **hostPtr, mcDeviceptr_t ptr, size_t size, size_t offset,
                     unsigned long long flags);
mcError_t mcMemUnremap(void *hostPtr, size_t size);
mcError_t mcMemMapIova(void **mappedPtr, mcDeviceptr_t ptr, size_t size, size_t offset,
                     unsigned long long flags);
mcError_t mcMemUnmapIova(void *ptr, size_t size);
mcError_t mcExtDeviceGetAttribute(int *value, enum mcExtDeviceAttribute_t attr, int deviceId);
mcError_t mcIpcCloseMemHandleNonMemAware(void *devPtr);
mcError_t mcEnableMemoryAware(mcMemoryAware_t callback);
mcError_t mcDisableMemoryAware(void);
mcError_t mcExtBatchCopyFlagAndWait(mcCopyFlag_t *copyBatch, size_t cpBatchSize, mcWait_t *waitBatch,
                                    size_t waitBatchSize, mcStream_t stream);
mcError_t mcExtBatchCopyFlagAndWaitV2(mcCopyFlag_t *copyBatch, size_t cpBatchSize, mcWait_t *waitBatch,
                                    size_t waitBatchSize, mcStream_t stream);
mcError_t mcExtPointerGetAttributes(mcExtPointerAttribute_t *attributes, mcDeviceptr_t ptr);
mcError_t mcExtMemExportToShareableHandle(mcExtVmmSharableHandle_t *shareableHandle,
                                          mcMemGenericAllocationHandle handle,
                                          enum mcMemAllocationHandleType handleType,
                                          unsigned long long flags);
mcError_t mcExtMemImportFromShareableHandle(mcMemGenericAllocationHandle *handle,
                                         mcExtVmmSharableHandle_t shareableHandle,
                                         enum mcMemAllocationHandleType shHandleType);
mcError_t mcMemUnmapNonMemAware(mcDeviceptr_t ptr, size_t size);
mcError_t mcStreamGetId(mcStream_t hStream, unsigned long long *streamId);
mcError_t mcCtxGetId(mcCtx_t ctx, unsigned long long *ctxId);
mcError_t mcStreamCheckReuseQueue(const mcStream_t *streams, size_t numStreams, bool *isReuse);
mcError_t mcStreamCheckQueueAddtionalInfo(mcStream_t stream, uint64_t *info);
mcError_t mcDeviceCanAccessPciePeer(int *canAccessPeer, int deviceId, int peerDeviceId);
mcError_t mcGraphInstantiate_V2(mcGraphExec_t *pGraphExec, mcGraph_t graph,
                                      unsigned long long flags __dparm(0));
mcError_t mcGraphExecUpdate_V2(mcGraphExec_t hGraphExec, mcGraph_t hGraph,
                            mcGraphExecUpdateResultInfo *resultInfo);
mcError_t mcDeviceComputeCapability(int *major, int *minor, mcDevice_t device);
mcError_t mcMemAdvise_v2(const void *dev_ptr, size_t count, mcMemoryAdvise_t advice,
                         struct mcMemLocation location);
mcError_t mcModuleLaunchKernelEx(const mcLaunchConfigExtension *config, mcFunction_t f,
                                 void **kernelParams, void **extra);
mcError_t mcGraphAddDependencies_v2(mcGraph_t graph, const mcGraphNode_t *from,
                                    const mcGraphNode_t *to, const mcGraphEdgeData *edgeData,
                                    size_t numDependencies);
mcError_t mcGraphNodeGetDependencies_v2(mcGraphNode_t node, mcGraphNode_t *pDependencies,
                                        mcGraphEdgeData *edgeData, size_t *pNumDependencies);
mcError_t mcGraphRemoveDependencies_v2(mcGraph_t graph, const mcGraphNode_t *from,
                                       const mcGraphNode_t *to, const mcGraphEdgeData *edgeData,
                                       size_t numDependencies);
mcError_t mcGraphGetEdges_v2(mcGraph_t graph, mcGraphNode_t *from, mcGraphNode_t *to,
                             mcGraphEdgeData *edgeData, size_t *numEdges);
mcError_t mcGraphNodeGetDependentNodes_v2(mcGraphNode_t node, mcGraphNode_t *pDependentNodes,
                                          mcGraphEdgeData *edgeData, size_t *pNumDependentNodes);
mcError_t mcStreamGetDevice(mcStream_t hStream, mcDevice_t *device);
mcError_t mcLibraryLoadData(mcLibrary_t *library, const void *image, mcJitOption *jitOptions,
                            void **jitOptionsValues, unsigned int numJitOptions,
                            mcLibraryOption *libraryOptions, void **libraryOptionValues,
                            unsigned int numLibraryOptions);
mcError_t mcLibraryUnload(mcLibrary_t library);
mcError_t mcLibraryGetKernel(mcKernel_t *pKernel, mcLibrary_t library, const char *name);
mcError_t mcModuleLaunchBatchKernels(const mcModuleLaunchKernelParams *launchParamsList, unsigned int numKernels);
mcError_t mcGraphAddNode(mcGraphNode_t *pGraphNode, mcGraph_t graph,
                         const mcGraphNode_t *pDependencies, size_t numDependencies,
                         mcGraphNodeParams *nodeParams);
mcError_t mcGraphConditionalHandleCreate(mcGraphConditionalHandle *pHandle_out, mcGraph_t graph,
                                         unsigned int defaultLaunchValue __dparm(0),
                                         unsigned int flags __dparm(0));
mcError_t mcStreamBeginCaptureToGraph(mcStream_t stream, mcGraph_t graph,
                                      const mcGraphNode_t *dependencies,
                                      const mcGraphEdgeData *dependencyData, size_t numDependencies,
                                      mcStreamCaptureMode mode);
mcError_t mcCtxSetFlags(unsigned int flags);
mcError_t mcModuleGetLoadingMode(mcModuleLoadingMode *mode);
mcError_t mcFuncGetName(const char **name, const void *func);

#ifdef __cplusplus
}
#endif

#endif /* __INCLUDE_MC_RUNTIME_API_H__ */
