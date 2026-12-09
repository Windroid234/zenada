# ZenAda

Clean-room userland macOS Metal driver (`NVMTLDriver.bundle` / `NVMTLDevice`) written in C++20 and Objective-C++20. ZenAda implements the macOS Metal public API and private SPI surface and translates workloads onto Mesa's NVK Vulkan ICD (`libvulkan_nouveau.dylib`), targeting an NVIDIA Ada Lovelace AD107M (RTX 4050 Laptop, `0x10DE:0x28E1`, `sm_89`) on macOS 15+ with an AMD Zen 4 host (`-march=znver4`).

## Architecture

ZenAda is structured in three layers compiled with `-nostdlib++ -fno-exceptions -fno-rtti` (zero `libc++` dependency, zero TLS relocations, and AVX-512 fast paths):

- **Metal ABI & SPI Shims (`src/metal/`)**
  - `za_device_shim.mm`, `za_resources_shim.mm`, `za_encoders_shim.mm`, `za_event_shim.mm`
  - Exposes `NVMTLDevice` (registering Metal `*SPI` protocols and `_MTLDevice` inline limits needed by WindowServer, CoreDisplay, CoreImage, RenderBox, and MPS) along with Metal resource, command queue/buffer, encoder, event/fence, heap, and residency-set wrappers.
- **Core Driver & Pipeline Engine (`include/`, `src/core/`)**
  - `za_pipeline.cpp`: Parses metallibs (including fat metallibs and function constants), disassembles AIR bitcode via in-process `libLLVM.dylib` (with `nvmtl-air-dis` fallback), translates AIR to SPIR-V through `libnvmtl_translate.dylib`, and manages on-disk `aircache`/`spvcache` caches.
  - `za_render_enc.cpp`, `za_compute_enc.cpp`, `za_blit_enc.cpp`: Encodes render, compute, and blit work using bindless descriptor slots, buffer device address (BDA) tables, AVX-512 dirty-binding masks, and pooled inline constant arenas.
  - `za_surface_cache.cpp` & `za_hazard.cpp`: AVX-512-indexed IOSurface-to-`VkImage` LRU cache and per-command-buffer barrier/hazard tracking (including IOSurface writer tracking).
  - `za_cmd_queue.cpp`, `za_event_sync.cpp`, `za_resources.cpp`, `za_device.cpp`: Slab-allocated command buffers, deferred resource retirement, timeline-semaphore `MTLEvent`/`MTLSharedEvent` sync, and buffer/texture/heap allocation.
- **Vulkan / NVK Backend (`include/za_vk_abi.hpp`, `src/vulkan/za_vk_engine.cpp`)**
  - Dynamically loads `/Library/GPUBundles/nvmtl/libvulkan_nouveau.dylib` at runtime and binds custom NVK C ABI hooks (IOSurface import/dirty tracking, depth contract, sparse bind, TSG priority, SASS dispatch).
  - Includes a 64 MiB slab suballocator for VRAM/BAR1 memory and a headless fallback path when `NVAccel` or the Vulkan ICD is unavailable.
- **Build & Tests (`build/`, `tests/`)**
  - `build/build.sh` compiles `NVMTLDriver.bundle` and enforces 5 post-link gates (AVX-512/AVX2 emission, zero `libc++` / 9-dylib allowlist, zero forbidden ABI/TLV symbols, zero TLS relocations, and `dlopen` smoke test).
  - `build/install.sh` installs the staged bundle to `/Library/GPUBundles/NVMTLDriver.bundle` with automatic backup while preserving sibling runtime binaries.
  - `tests/za_selftest.mm` (16-test Metal ABI/hardware suite) and `tests/za_bench.mm` (microbenchmarks).

## Current Status

### What Works

- **macOS desktop bring-up**: WindowServer boots to the desktop with basic rendering (compositing, CoreDisplay/CoreImage/RenderBox/MPS bring-up, IOSurface wrapping, and presentation).
- **Device & SPI bring-up**: `NVMTLDevice` registration, Metal `*SPI` protocol conformance, `_MTLDevice` limits, and headless fallback when `NVAccel` is absent.
- **Core resources**: `Shared`, `Managed`, `Private`, and `NoCopy` buffers; 2D/3D/cube/array/IOSurface/YUV422 textures; heaps, samplers, and depth-stencil states.
- **Core command execution**: Render, compute, blit, and deferred/parallel render encoding; command buffer lifecycle and completion handlers; timeline-semaphore `MTLEvent`/`MTLSharedEvent` synchronization and hazard barrier flushing.
- **Shader pipeline**: Fat/single metallib loading, function constants, AIR disassembly, AIR-to-SPIR-V translation, and on-disk shader caching (using external sibling runtime binaries).
- **ABI verification**: Clean `-Werror` build passing all 5 post-link verification gates in `build/build.sh`.

### What Is Broken / Unimplemented

- **Basic rendering only**: Reaching the desktop works at a basic bring-up level; full visual correctness, complex app/compositor rendering, and long-term stability are still incomplete.
- **External out-of-tree runtime & hardcoded target**: Requires the separate `NVAccel` kernel driver and sibling runtime binaries under `/Library/GPUBundles/` (`libvulkan_nouveau.dylib`, `libnvmtl_translate.dylib`, `libLLVM.dylib`), and hardcodes AD107M (`0x10DE:0x28E1`, 6 GiB VRAM, 24 SMs) and Zen 4 (`-march=znver4`).
- **Unimplemented pipeline types**: Tile render pipelines, mesh render pipelines, tessellation patch draws, DAG/CIFilter libraries, and Metal 4 ML pipelines/tensors are unsupported or no-ops.
- **Stubbed subsystems**:
  - Ray tracing / acceleration structure encoding (`NVMTLAccelerationStructureCommandEncoder`) is currently a no-op stub.
  - MetalFX scalers (`NVMTLDLSSScaler` / denoised / frame interpolator) only perform a same-size blit copy with no actual upscaling.
  - Metal 4 (`MTL4*`) queues, compilers, and encoders are thin compatibility shims; `MTLIOCommandQueue`/`MTLIOFileHandle` and `MTLTextureViewPool` are unsupported.
  - Tile/mesh function-table bindings and sparse texture mapping moves are no-ops.

## Building & Installing

Requires macOS 15+ with Xcode command-line tools and the sibling runtime components (`libvulkan_nouveau.dylib`, `libnvmtl_translate.dylib`, `libLLVM.dylib`) installed under `/Library/GPUBundles/`:

```zsh
RELEASE=1 ./build/build.sh
sudo ./build/install.sh
```
