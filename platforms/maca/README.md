# MACA Platform Support for XSched

The MACA (MXMACA) adapter supports transparent Level-1 scheduling for MetaX GPU
applications. It intercepts the `mc*` runtime APIs, including stream creation, kernel
launch, asynchronous copy and memset, events, and synchronization, and submits the
asynchronous work to XSched XQueues.

The adapter builds against a private snapshot of MXMACA 3.7.2 headers. No MACA SDK
or native runtime is required on the build host. On the execution host, the adapter
resolves native functions from the real `libmcruntime.so` at runtime; neither HAL nor
shim links against it. Scheduling policy, preemption core, and IPC remain upstream.

## Support

<table>
  <tr>
    <th align="center">Platform</th>
    <th align="center">XPU</th>
    <th align="center">Shim</th>
    <th align="center">Level-1</th>
    <th align="center">Level-2</th>
    <th align="center">Level-3</th>
  </tr>
  <tr>
    <td align="center">MACA</td>
    <td align="center">MetaX GPUs</td>
    <td align="center">✅</td>
    <td align="center">✅</td>
    <td align="center">❌</td>
    <td align="center">❌</td>
  </tr>
</table>

Only Level-1 (Block) preemption is implemented. There is no deactivate/reactivate or
interrupt/restore path for MACA queues.

## Build

The build is Linux only; the CMake configure step rejects any other host system. The
adapter is currently validated on x86-64 only.

MACA does not support shim symlinks. Build with `make maca SHIM_SOFTLINK=OFF`
(the Makefile default is `ON`, which MACA rejects). For a direct CMake build,
pass `-DPLATFORM_MACA=ON -DSHIM_SOFTLINK=OFF`. At runtime, inject `libshimmaca.so`
with `LD_PRELOAD`.

No SDK path is needed. The two MXMACA 3.7.2 API headers live under
`hal/include/xsched/maca/hal/maca/`; their supporting headers live in `detail/`
beside them. These are build inputs only, not installed headers. See the
[third-party notices](hal/include/xsched/maca/hal/maca/THIRD_PARTY_NOTICES.md)
for provenance, local changes, and license information.

`make maca` cleans its build and install directories first. Use dedicated paths:

```bash
make maca SHIM_SOFTLINK=OFF BUILD_PATH=/absolute/path/to/build INSTALL_PATH=/absolute/path/to/install
```

The install contains `libhalmaca.so`, `libshimmaca.so` and the public header
`xsched/maca/hal.h`. The public header only declares an opaque stream handle;
a consumer that only uses the XSched HAL API needs no SDK includes.

This backend does not call `add_platform_test()`: there is no `platforms/maca/test/`
directory to build, so enabling `BUILD_TEST` neither registers nor requires a MACA platform
test, and the option stays usable for the other backends. Like `ascend` and `hip`, the
platform has no in-tree test or example; scheduling validation is run out of tree.

## Run

Use `LD_PRELOAD` to inject the MACA shim; do not rely on a `libmcruntime.so` symlink.
To enable automatic XQueue management for application-created streams:

```bash
export LD_LIBRARY_PATH=/path/to/xsched/output/lib:$LD_LIBRARY_PATH
export LD_PRELOAD=/path/to/xsched/output/lib/libshimmaca.so

export XSCHED_SCHEDULER=GLB
export XSCHED_AUTO_XQUEUE=ON
export XSCHED_AUTO_XQUEUE_LEVEL=1
export XSCHED_AUTO_XQUEUE_PRIORITY=0 # change as you need
```

Start `xserver` when using the global scheduler:

```bash
/path/to/xsched/output/bin/xserver HPF 50000
```

Then run the MACA application normally in another shell with the same environment
variables. The server and the application must agree on `XSCHED_SERVER_CHANNEL_KEY`
(default `1`) when the global scheduler is used.

Only streams that own an XQueue are managed. Streams created by the application are
managed when `XSCHED_AUTO_XQUEUE=ON`, or explicitly through `MacaQueueCreate()`. The
default stream and `mcStreamAllThreads` are never managed: a call on them first waits for
the work queued in the managed blocking streams of the current device, synchronizes those
native streams, and only then forwards the call to the runtime, so the legacy stream keeps
its ordering with respect to managed work.

See [transparent scheduling](../../examples/Linux/1_transparent_sched/README.md) for the
general workflow.

## Shim injection

Use `LD_PRELOAD=<prefix>/lib/libshimmaca.so`. MACA does not install a
`libmcruntime.so` symlink; a compatible native runtime must be available on
the execution host.

## MACA-specific configuration

The adapter reads one platform-specific variable; it is orthogonal to the generic XQueue
and scheduler configuration. Set it before the application starts; it is cached at first use.

| Variable | Behavior |
|---|---|
| `XSCHED_MACA_LIB` | Path to the real runtime. Set it for nonstandard installations; the driver also knows the conventional `/opt/maca/lib` location. |

Internal completion events are always created with the blocking-synchronization flag,
matching the CUDA and HIP adapters. Flags on application-created events are unchanged.

For ordinary kernel launches, the adapter tries to recover argument layouts when each
fat-binary bundle is registered, both in the main executable and in shared objects (DSOs).
It reads Clang offload bundles, including supported CCOB v3 containers, and checks their
format and target architecture before accepting the compiler-emitted layouts. This is an
internal compiler format, not a stable ABI.

On a managed stream, a usable layout lets the command deep-copy the caller's arguments
and defer dispatch. If the adapter cannot register a bundle's layouts, it warns and
falls back to borrowing arguments until the native launch call returns. This applies to
ordinary launches from the rejected bundle, not to other bundles in the same DSO.

Frameworks such as PyTorch ship kernels in DSOs. For deferred launches from a DSO, the
adapter pins that DSO and the accepted native registration until process exit, so queued
commands cannot outlive the code they reference. A parse failure does not pin that
bundle's registration; another bundle in the same DSO may still pin the library.

## Supported API scope

On a managed stream, the following calls become XQueue commands:

- kernel launches: `mcLaunchKernel`, `mcModuleLaunchKernel`, `mcLaunchKernelExC`
- copies: `mcMemcpyAsync` and the typed `mcMemcpyHtoDAsync` / `mcMemcpyDtoHAsync` /
  `mcMemcpyDtoDAsync` entry points, plus `mcMemcpyWithStream`
- memsets: `mcMemsetAsync`, `mcMemsetD32Async`
- events and ordering: `mcEventRecord`, `mcEventRecordWithFlags`, `mcStreamWaitEvent`
- host callbacks: `mcLaunchHostFunc`

Synchronous calls that act on the current context drain the queued work before they are
forwarded to the native runtime: `mcMalloc`, `mcFree`, `mcFreeHost`, `mcHostUnregister`,
`mcModuleUnload`, `mcMemPoolDestroy`, and the context and device teardown calls.

Stream-less copies and memsets (`mcMemcpy`, `mcMemset`, `mcMemcpyHtoD`, `mcMemcpyDtoH`,
`mcMemcpyDtoD`, `mcMemcpy2D`, `mcMemcpy3D`, `mcMemcpyPeer`, `mcMemcpyPeer_v0`,
`mcMemsetD8`, and the related symbol, array and `D2D` forms) are forwarded to the runtime
unchanged instead, matching the CUDA and HIP backends: no queue is drained for them. They
therefore do not observe work that XSched still holds in a queue, and an application must
use the asynchronous entry points when that ordering matters.

Several asynchronous calls are not supported on a managed stream and return
`mcErrorNotSupported` without touching the device. On the legacy stream they drain the
queued work and are forwarded as usual, and an unmanaged stream forwards them unchanged.
This covers graph and stream-capture operations, the 2D/3D copy and memset variants,
`mcMemsetD8Async` / `mcMemsetD16Async`, the deprecated `mcMemcpyAsync_v0` /
`mcMemcpyPeerAsync_v0` / `mcStreamBatchMemOp` entry points, `mcMemAllocAsync` /
`mcMemFreeAsync` and the pool variants, peer copies, cooperative launch, batch mem
operations, stream attributes, and stream callbacks.

Copies whose host buffer is pageable cannot be submitted as pure device work. They are
staged through a pinned buffer and complete synchronously, matching the documented behavior
of pageable copies, while still waiting for earlier stream work.

## Known limitations

- A `mcStreamWaitEvent` that crosses the managed/native boundary (an unmanaged stream
  waiting on a managed record, or a managed stream waiting on a native event) is satisfied
  by blocking the calling host thread. Avoid this pattern on a thread that must later let
  the producer make progress; the common managed-to-managed case stays asynchronous.
- Stream-less copies and memsets are executed by the runtime as soon as they are called.
  Work that a managed stream has queued but not submitted yet is not part of their ordering,
  so mixing them with managed work can observe stale data or reorder a transfer. Use the
  asynchronous entry points on managed streams.
- The argument-snapshot path does not catch allocation failure. Under host-heap exhaustion
  `std::bad_alloc` escapes the exported C entry point.
- A DSO pinned for argument snapshots and its accepted native registrations remain
  resident until process exit. Applications that load and unload different plugin libraries
  may retain those libraries longer than expected.
- Nothing here makes an arbitrary workload schedulable. Applications that use the
  unsupported calls above on managed streams observe an error return, not a silent
  fallback.

## Validation status

The adapter was built with MXMACA 3.7.2 on Linux. On MetaX C500 using `LD_PRELOAD`, a
single-task ResNet152 run passed output validation. An instrumented PUP run of ResNet152
and Qwen covered a 60-second shared window. Qwen passed output validation, but ResNet152
exceeded the reference tolerance, so the mixed-workload run did not pass overall.

Other SDK versions and multi-node client/server deployments are not validated.

Only x86-64 is validated, and one detail is architecture specific: exposing `dlsym` while
preserving `RTLD_NEXT` resolution needs the original caller's stack, which the adapter
implements with a small assembly trampoline on x86-64. Other architectures compile a plain
C++ `dlsym` wrapper, whose forwarding is weaker; treat non-x86-64 hosts as unverified.

These checks do not establish compatibility with every framework build on this platform.
