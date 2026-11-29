# Gen9 Console Engine -> Discrete-PC Adaptation: Problem Catalog, Specification & Target Architecture

> **Clean-Room Engineering Specification:** Synthesizes empirical hardware telemetry from Windows 11 (`AMD Ryzen 7 5700X`, PCIe 3.0 x16, `NVIDIA GeForce RTX 5080 16 GB GDDR7`, `32 GB DDR4`, tested with both `BAR1 = 256 MiB` ReBAR OFF and `BAR1 = 16,384 MiB` ReBAR ON), synthetic reference suites (`bcpack-uma-before-after`, `bcpack-uma-etalon`), and public Gen9 platform API boundary analysis.

---

## 1. Executive Summary

Running a Gen9 Unified Memory Architecture (UMA) console title on a discrete-VRAM PC encounters **two compounding classes of bottlenecks**:

1. **UMA-to-Discrete Translation Overhead (`VIctory-NVIDIA` layer):** Translating `80k–86k` command-list calls/frame, `23k–31k` raw buffer twins, `10k+` indirect draws, and tens of megabytes of per-frame dirty guest-RAM updates across PCIe produces `56–87 ms/core` of CPU command translation (`VICTORY_THIN`) and `42–58 ms` of GPU/PCIe synchronization (`copies`).
2. **Engine-Boundary Console Assumptions (Inside the Title Runtime):** Even with BIOS Resizable BAR (`16,384 MiB`) enabled and `VICTORY_WC_BAR=runs` active, a Gen9 title still:
   - Receives a **poisoned memory budget** (`27–30 GB` full host process commit reported as `title_used` against a `13.5 GB` title limit in `XMemGetWorkingSetStatistics`), causing perpetual over-budget streaming pressure and eviction churn.
   - Builds ray-tracing acceleration structures through console-specific `XboxBvhBuilder` APIs (7 C++ methods) instead of native hardware DXR 1.1 (`ID3D12GraphicsCommandList4::BuildRaytracingAccelerationStructure`).
   - Streams console-swizzled (`SW_64KB_D`) and BCPack-compressed assets without an isolated Async Compute queue decoupled from DLSS Frame Generation (`Streamline FG4x`) presentation.
   - Maintains a **triple-buffered memory footprint** (`~13.5 GB` guest RAM + `~12.8 GB` VRAM shadow + `6.2–8.9 GB` `DXGI Shared` including `4.1–6.5 GB` of `4 MiB` loose windows), pushing 32 GB hosts down to `0.29–1.10 GB` free RAM.

Public Gen9 API boundary analysis shows the console-specific platform surface is **narrow (~62 imports across 8 platform DLLs)**. This enables a clean **Two-Layer PC-Adaptation Architecture**:
- **Layer A (Engine-Boundary Native PC Adaptation):** Accurately bridge or natively replace the 8 console DLL seams (`xmem`, `XboxBvhBuilder`, `XCRDAPI`, `xg_xs`, media/audio) and expose native PC graphics/budget controls via `victory-loader` (`docs/native-graphics-proposal.md`).
- **Layer B (Gold-Standard UMA Translator):** Complete the remaining high-leverage optimizations inside `VIctory-NVIDIA` (cross-frame `ListViews`, batched `CopyDescriptors`, `VICTORY_WINDOWS_BAR_MB`, low-commit `WC_BAR`, and idle `loose_mb` eviction).

---

## 2. Measured Problem Registry (P1–P8)

All metrics below are empirically measured on the RTX 5080 16 GB test system across Rounds 34–38 (`0` D3D12 errors, `0` visual flicker).

| ID | Problem | Measured Evidence (Rounds 34–38) | Root Cause | Primary Layer |
|---|---|---|---|---|
| **P1** | **Memory Budget Poisoning (`XMemGetWorkingSetStatistics`)** | `crates/victory-hle/src/modules/xmem.rs` reports `counters.PagefileUsage` (`27–30 GB` full host commit) as `WorkingSet::title_used` vs `title_limit = 13.5 GB`; `gpu_optimal_used = 0`. | Process commit includes translator shadows, DXGI shared allocations, `WC_BAR` reference copies, and VRAM mirrors. The title sees `~200%` over-budget usage and continuously evicts/re-streams assets. | **Layer A (`xmem.rs`)** |
| **P2** | **Triple Memory Duplication & 32 GB RAM Starvation** | Commit `29.3–30.3 GB` on 32 GB host (`MinRAM = 0.29 GB` in R37, `1.10 GB` in R38); `DXGI Shared = 6.2–8.9 GB` (`loose_mb = 4.1–6.5 GB`); VRAM `12.3–12.8 GB`; `WC_BAR=runs` `Reference` adds `+955 MB` Commit. | Guest RAM (`~13.5 GB`) + VRAM shadow (`~12.8 GB`) + loose `4 MiB` windows (`4.1–6.5 GB`) + full-size CPU `Reference` copy coexist simultaneously. | **Layer B + Layer A** |
| **P3** | **`VICTORY_THIN` Command Translation CPU Wall** | `450–698 ms` total CPU/frame across 8 cores (`56–87 ms/core`) in dense scenes (`80k–86k` calls/f, `226.5` lists, `492.4` pieces, `10,242` `ExecuteIndirect`/f, `23k–31k` raw twins). | Two remaining hot paths in `crates/victory-gpu/src/descriptor/host.rs`: (1) `HostHeap::copy_from` and `copy_to` invoke `CopyDescriptorsSimple(1, ...)` one slot at a time (`~60,000` driver COM calls/f); (2) `ListViews` (`SLOTS = 16384`) clears every frame instead of persisting across frames until `SHADOW_EPOCH` or wrap. | **Layer B (`descriptor/host.rs`)** |
| **P4** | **Dense-Scene Non-WC `copies` Wall (`42.2 ms` even with ReBAR ON)** | R38 (`ReBAR ON` + `VICTORY_WC_BAR=runs`) reduced late-3D `copies` `53.3 -> 42.2 ms (-20.8%)` and `buf_card_mb 1,097 -> 420 MB`, leaving `42.2 ms` uneliminated (`7k–10k` bucket still at `8.0 FPS`). | `VICTORY_WC_BAR=runs` covers large (`>=1 MiB`) WC buffers; `4.1 GB` of `loose_mb` windows (`VICTORY_WINDOWS_BAR_MB=0`) and coherent non-WC buffers still copy via staged RAM -> GPU. | **Layer B (`shadow.rs` / `host.rs`)** |
| **P5** | **16 GB VRAM + DLSS FG4x Ceiling (`TEXTURE_ROOM_PERCENT` Trap)** | Raising `VICTORY_TEXTURE_ROOM_PERCENT=85` (R35) pushed VRAM to `15,009/16,303 MiB` + `9.93 GB` `DXGI Shared`, triggering WDDM PCIe VRAM thrash (late-3D `GPU: 3.8 -> 54.7 ms`). Reverting to `70%` (R36–R38) restored `GPU>=50 = 0`. | Streamline DLSS FG4x swapchain + history buffers + DWM require `~2.5–3.0 GB` of exclusive resident VRAM headroom on 16 GB cards. | **Layer B (Budget Policy)** |
| **P6** | **Console BVH / Ray-Tracing & Asset Streaming Queue Contention** | Console titles call `XboxBvhBuilder` (7 methods) and `XCRDAPI` (`DStorageGetFactory`), while `VICTORY_GPU_BCPACK=1` conflicts with Streamline FG4x when sharing the Direct queue (`GPU_BCPACK=0` workaround required). | Console BVH builders target console-tuned compute passes rather than native hardware DXR 1.1; GPU BCPack/detile requires a dedicated Async Compute queue decoupled from FG4x presentation. | **Layer A (`XboxBvhBuilder`, `XCRDAPI`, `xg_xs`)** |
| **P7** | **Hardware / OS ReBAR & Agility SDK Activation Traps** | On Windows 11 23H2, BIOS `Above 4G` + `Re-Size BAR` alone leaves `GPUUploadHeapSupported = false` until Agility SDK `1.610+` (`D3D12SDKVersion >= 610` + `D3D12Core.dll`) is exported; Linux NVIDIA requires `NVreg_EnableResizableBar=1`; PCIe 3.0 x16 caps sustained BAR writes at `11.37 GB/s`. | `D3D12_HEAP_TYPE_GPU_UPLOAD` requires all 3 links: UEFI `BAR1 == VRAM`, OS/driver exposure (Win11 Agility SDK `1.610+` or Linux `NVreg_EnableResizableBar=1`), and PCIe bandwidth awareness. | **Platform / Launcher** |
| **P8** | **Retail Console Binaries Lack PC Graphics/Budget Presets** | Shipping console builds target fixed unified hardware (`13.5 GB` UMA) without tiered PC VRAM/RAM presets. | Native PC budget/quality controls must be exposed through the launcher/native Graphics tab (`docs/native-graphics-proposal.md`) rather than assuming developer CLI flags exist. | **Layer A (`victory-loader`)** |

---

## 3. Gen9 Platform API Seam Map (62 Imports Across 8 Console DLLs)

| Platform DLL | Imports | Key Public Console APIs | PC-Adaptation Strategy |
|---|---:|---|---|
| **`d3d12_xs.dll`** | 3 | `D3D12ConfigureVirtualMemoryX`, `D3D12SerializeVersionedRootSignature`, `D3D12XboxCreateDevice` | Handled by `victory-gpu` (Layer B); upgrade virtual memory, BAR routing, and descriptor pipelines |
| **`xmem.dll`** | 12 | `XMemVirtualAlloc`, `XMemAlloc`/`Default`, `XMemFree`/`Default`, `XMemAllocatePhysicalPages`, `XMemFreePhysicalPages`, `XMemMapPhysicalPages`, `XMemMapPhysicalPagesScatter`, `XMemGetWorkingSetStatistics`, `XMemIsToolsMemAvailable`, `XMemTransferMemory` | **P1 Priority:** accurate title-only accounting + smooth DXGI VRAM/RAM pressure feedback in `victory-hle/src/modules/xmem.rs` |
| **`XboxBvhBuilder.dll`** | 7 | Constructor/destructor, `Set64BitMortonCodes`, `BuildRaytracingAccelerationStructureBatched2X`, `RehydrateRaytracingAccelerationStructureBatched2X`, `GetRaytracingAccelerationStructurePrebuildInfo`, `CopyRaytracingAccelerationStructure` | Native DXR 1.1 shim (`ID3D12Device5` / `ID3D12GraphicsCommandList4` targeting PC RT Cores) |
| **`xg_xs.dll`** | 2 | `XGCreateTextureComputer`, `XGSuggestSwizzleMode` | Pair with Async Compute GPU `SW_64KB_D` detile shader (zero CPU deswizzle) |
| **`XCRDAPI.dll`** | 1 | `DStorageGetFactory` | Native Win11 DirectStorage (`dstorage.dll`) + isolated Async Compute GPU BCPack (`bcpack-gpu-hlsl`) |
| **`Bink2` console DLL** | 23 | Standard Bink2 decoder exports | Native PC Bink2 / DXVA hardware video decode |
| **`xapu.dll` / `AcpHal.dll`** | 5 + 9 | Console hardware audio DSP / ACP HAL | Native PC AVX2 SIMD + WASAPI offload on isolated worker threads |

---

## 4. Target Two-Layer PC-Adaptation Architecture

```mermaid
flowchart TD
    Title["Gen9 Console Title Runtime"]

    subgraph LayerA["Layer A: Engine-Boundary Native PC Adaptation (HLE + Loader)"]
        XMemBudget["A1: Accurate XMem Budget Governor (Title-Only Commit + DXGI VRAM Feedback)"]
        DXRShim["A2: Native DXR 1.1 BVH Shim (7 XboxBvhBuilder Methods -> Hardware RT Cores)"]
        DSAsync["A3: Native DirectStorage + Isolated Async Compute GPU BCPack / Detile"]
        MediaAudio["A4: Native PC Bink2 + AVX2/WASAPI Audio Offload"]
        LoaderPatch["A5: victory-loader PC Presets & Native Graphics Tab"]
    end

    subgraph LayerB["Layer B: Gold-Standard UMA Translator (VIctory-NVIDIA)"]
        MemRouter["B1: 3-Tier Memory Router (Tier A ReBAR GPU_UPLOAD / Tier B1 WC UPLOAD / Tier B2 OpenExistingHeap)"]
        ThinPipe["B2: Low-Overhead VICTORY_THIN (Cross-Frame ListViews + Batched CopyDescriptors + BindCache)"]
        Writeback["B3: GPU Writeback & Scheduler (SM 5.1 CARD_COMPARE_MULTI_BATCH + DueWheel O(1) + Settle Unlocked)"]
        VramGuard["B4: Memory Discipline (70-75% VRAM Cap for FG4x + Loose Window Eviction + Low-Commit WC_BAR)"]
    end

    subgraph HostPC["Windows 11 / Linux Discrete PC Hardware"]
        D3D12["D3D12 Agility SDK 1.614+ (Direct + Async Copy + Async Compute Queues)"]
        GPU["Discrete GPU (16 GB VRAM, Full BAR1, Hardware RT Cores, Streamline FG4x)"]
        RAM["Host System RAM (Zero Triple-Copy Starvation)"]
    end

    Title -->|"XMem* (12 imports)"| XMemBudget
    Title -->|"XboxBvhBuilder (7 methods)"| DXRShim
    Title -->|"XCRDAPI + xg_xs (3 imports)"| DSAsync
    Title -->|"Video + Audio (37 imports)"| MediaAudio
    LoaderPatch -.->|"Native settings & budgets"| Title

    Title -->|"D3D12X Commands & UMA Writes"| MemRouter
    Title -->|"80k+ List Calls/f"| ThinPipe

    XMemBudget --> VramGuard
    MemRouter --> D3D12
    ThinPipe --> D3D12
    Writeback --> D3D12
    DXRShim --> D3D12
    DSAsync --> D3D12
    VramGuard --> RAM
    D3D12 --> GPU
    MediaAudio --> RAM
```

---

### 4.1 Layer A Specifications (Engine-Boundary Native PC Adaptation)

#### A1. Accurate `XMemGetWorkingSetStatistics` Budget Governor (Fixes P1 & Helps P2)
- **Current Defect (`crates/victory-hle/src/modules/xmem.rs`):** `WorkingSet::title_used` reads `K32GetProcessMemoryInfo(...).PagefileUsage` (`27–30 GB` full host commit) vs `title_limit = 13.5 GB`, and `gpu_optimal_used` is `0`.
- **Target Specification:**
  1. Maintain lock-free atomic byte counters (`AtomicU64`) inside `xmem.rs` for **title-owned allocations only**:
     - `TITLE_GPU_OPTIMAL_USED`: net committed bytes across `XMemVirtualAlloc` / `XMemAllocatePhysicalPages` flagged GPU-optimal (`0x2404` WC, `0x1404`/`0x8404` GPU-RO, `0x22004` coherent).
     - `TITLE_STANDARD_USED`: net committed bytes across CPU-standard (`0x181`, `XMemAllocDefault`) allocations.
  2. Sample host physical headroom at `~250 ms` cadence via `IDXGIAdapter3::QueryVideoMemoryInfo` (local VRAM `CurrentUsage` vs `Budget`) and `GlobalMemoryStatusEx`.
  3. Report true `title_used` and `gpu_optimal_used` under normal headroom; when host VRAM exceeds `80%` of DXGI `Budget` or host free RAM falls below `3.0 GB`, smoothly ramp the reported usage toward `92–98%` of `title_limit` so the title trims distant LODs/textures gracefully **before** WDDM pages VRAM across PCIe.

#### A2. Native DXR 1.1 Replacement for `XboxBvhBuilder.dll` (Fixes P6)
- Intercept the 7 public `XboxBvhBuilder` methods at the HLE DLL boundary and route them directly to native D3D12 DXR 1.1 (`ID3D12Device5::GetRaytracingAccelerationStructurePrebuildInfo`, `ID3D12GraphicsCommandList4::BuildRaytracingAccelerationStructure`, `CopyRaytracingAccelerationStructure`), respecting `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT = 256` and feature-flagged behind `VICTORY_NATIVE_DXR_BVH=1`.

#### A3. Isolated Async Compute GPU BCPack & `SW_64KB_D` Detile (Fixes P6 & P5 Conflict)
- Execute `bcpack-gpu-hlsl` decompression and `SW_64KB_D` Morton/tile detiling exclusively on a **dedicated `D3D12_COMMAND_LIST_TYPE_COMPUTE` queue** paired with a **dedicated `D3D12_COMMAND_LIST_TYPE_COPY` queue**, synchronized via GPU-side `ID3D12Fence` waits (`Queue::Wait`) — zero render-thread stalls and zero interference with NVIDIA Streamline FG4x presentation on the Direct queue.
- Back `XCRDAPI.dll::DStorageGetFactory` with native Win11 DirectStorage (`dstorage.dll`). Proven synthetic throughput (`bcpack-uma-before-after` on RTX 5080): `32× 256×256` textures reach 100% sharpness in **`1 frame (6.6 ms)`** vs **`32 frames (965 ms)`** (`146×` faster) with `PSNR=INF / SSIM=1.000000`.

#### A4. Native PC Media & Audio Offload (`Bink2`, `xapu`, `AcpHal`)
- Route console Bink2 calls to native PC decode/DXVA and isolate audio DSP (`xapu`/`AcpHal`) onto dedicated AVX2/WASAPI threads away from the primary render-translation workers.

#### A5. Native PC Graphics Controls & Budget Presets (`victory-loader`)
- Integrate the native Settings -> Graphics tab (`docs/native-graphics-proposal.md`) with `victory-gpu` F1 controls (`VICTORY_MENU_FRAMEGEN`, DLSS quality, resolution, VRAM budget tier) so `8/12/16/24 GB` GPUs automatically select safe `TEXTURE_ROOM_PERCENT` limits.

---

### 4.2 Layer B Specifications (Gold-Standard UMA Translator — `VIctory-NVIDIA`)

#### B1. The 3-Tier Physical Memory Routing Law (Fixes P4 & P7)

| Tier | Host Condition | Target Guest Pool (`XMem` Class) | D3D12 Mapping Strategy | Measured Cost (`16 MiB` / 1,024 spans) |
|---|---|---|---|---|
| **Tier A** | **ReBAR ON** (`BAR1 == VRAM`, Win11 Agility SDK `1.610+` or Linux `NVreg_EnableResizableBar=1`) | `0x2404` WC + active streaming buffers | Direct **`D3D12_HEAP_TYPE_GPU_UPLOAD`** + `VICTORY_WC_BAR=runs` + **`VICTORY_WINDOWS_BAR_MB`** | **`1.475 ms`** (`p95 1.566 ms`, `11.37 GB/s` PCIe 3.0 x16, **0 GPU DMA**, **0 staging RAM**, BIT-EXACT) |
| **Tier B1** | **ReBAR OFF** (`BAR1 = 256 MiB`) | `0x2404` WC sequential-write pools | Persistent mapped **`D3D12_HEAP_TYPE_UPLOAD`** (unsnooped WC RAM) -> **Async `COPY` Queue** (`2-frame fence pipeline`) | **`0.330 ms`** (GPU DMA, zero CPU `memcpy`, zero PCIe cache snoop) |
| **Tier B2** | **ReBAR OFF** (`BAR1 = 256 MiB`) | `0x22004` WB coherent pools | **`ID3D12Device3::OpenExistingHeapFromAddress`** (`ALLOW_CROSS_ADAPTER` + `Alignment = 65536` + `COPY_SOURCE`) -> **Async `COPY` Queue** | **`1.521 ms`** (`p95 1.627 ms`, `1.83×` vs legacy `2.782 ms`, **0 CPU `memcpy`**, **0 shadow RAM**, BIT-EXACT) |
| **Unwatched** | All hosts | `0x181` CPU-only | **`MEM_WRITE_WATCH` disabled** (`VICTORY_XMEM_CPU_UNWATCHED=1`) + `512 KiB` `AHEAD_GAP` coalescer | **`0.256 ms`** (`18.2×` vs `4.675 ms`, `0` wasted gap pages) |

**Next Layer B Memory Upgrades (P2 & P4):**
1. **Tune `VICTORY_WINDOWS_BAR_MB` (`512–1024 MiB` cap) with ReBAR ON:** Promotes hot `4 MiB` loose windows out of the `4.1 GB` staged-copy pool onto direct `GPU_UPLOAD` BAR while preserving FG4x VRAM headroom.
2. **Low-Commit `VICTORY_WC_BAR=runs`:** Replace full-size permanent CPU `Reference` buffers (`+955 MB` Commit) with sparse page-granularity tracking or `4 KiB` SIMD page-digest comparison (`< 20 MB` overhead while retaining full `#553` flicker protection).

#### B2. Next-Generation `VICTORY_THIN` Command & Descriptor Pipeline (Fixes P3)
1. **Batched `CopyDescriptors` (`crates/victory-gpu/src/descriptor/host.rs`):** Replace per-slot `HostHeap::copy_from` / `copy_to` calls to `CopyDescriptorsSimple(1, ...)` (`~60,000` driver COM calls/f) with per-thread scratch batching flushed via `ID3D12Device::CopyDescriptors(...)` (`~1,500–2,500` calls/f).
2. **Cross-Frame Persistent `ListViews` (`host.rs`):** Retain cached non-texture buffer descriptors across frames whenever `shadow_epoch` is unchanged and `next_slot < SLOTS (16,384)`, clearing only on shadow drop (`SHADOW_EPOCH` bump) or ring wrap.

#### B3. GPU Writeback & Scheduler (Verified & Enabled)
- **SM 5.1 `CARD_COMPARE_MULTI_BATCH`** (`VICTORY_CARD_MULTI_BATCH=1`, `bufs[1024]`, 8 relay-safe slots, WARP bit-exact verified).
- **Expanded `VICTORY_BIND_CACHE`** (`topology`, `viewports`, `scissors`, `blend_factor`, `stencil_ref`, `depth_bounds`, `replay()` safe).
- **`VICTORY_SETTLE_UNLOCKED=1`**, **`VICTORY_DUE_WHEEL=1`**, **`VICTORY_AHEAD_GAP_KB=512`**, **`VICTORY_XMEM_CPU_UNWATCHED=1`**.

#### B4. Memory & VRAM Budget Discipline (Fixes P2 & P5)
- **VRAM Cap Policy (`VICTORY_TEXTURE_ROOM_PERCENT`):** `70%` default (`75%` max) on `16 GB` GPUs with DLSS FG4x (`85%` triggers WDDM thrash); `80–85%` on `24 GB+`; `65%` on `12 GB`.
- **Idle `loose_mb` LRU Eviction:** Reclaim untouched `4 MiB` loose windows (`> 600` idle frames) when host free RAM `< 4 GB`.

---

## 5. Verified Empirical Scoreboard (Rounds 34 -> 38)

Measured on Windows 11 + RTX 5080 16 GB + DLSS FG4x (`0` D3D12 errors, `0` visual flicker):

| Metric | R34 Baseline (ReBAR OFF) | R37 (`CARD_MULTI` + `BIND_CACHE` + `LIST_VIEWS_FRAME`, ReBAR OFF) | R38 (`R37` + **ReBAR ON `16 GB`** + `WC_BAR=runs`) | Verified Gain (R34 -> R38) |
|---|---|---|---|---|
| **`ALL 3D` Median FPS** | `12.7 FPS` (`78.7 ms`) | `12.0 FPS` (10m) / `13.4 FPS` (20m) | **`15.0 FPS` (`66.7 ms`)** | **`+18–25%` FPS** |
| **`1k–4k` Draws Median FPS** | `~15.0 FPS` | `15.0 FPS` (`66.7 ms`) | **`21.0 FPS` (`47.6 ms`)** | **`+40.0%` FPS (`-19.1 ms`)** |
| **`4k–7k` Draws Median FPS** | `~13.0 FPS` | `13.0 FPS` (`76.9 ms`) | **`15.5 FPS` (`64.5 ms`)** | **`+19.2%` FPS (`-12.4 ms`)** |
| **`>=10k` Dense 3D FPS** | `9.00 FPS` (`111.1 ms`) | `10.50 FPS` (`95.2 ms`, `+16.7%`) | **`11.00 FPS` (`90.9 ms`)** | **`+22.2%` FPS (`-20.2 ms`)** |
| **Peak `THIN` CPU (`>=60k` calls)** | `86.5 ms / 10k` | **`53.0 ms / 10k` (`-38.7%`)** | **`~53 ms / 10k`** | **`-38.7%` CPU translation** |
| **Late-3D `copies` Time** | `~55 ms` | `53.3 ms` | **`42.2 ms` (`-20.8%` vs R37)** | **`-13 ms` DMA/sync** |
| **`DXGI Shared` Median** | `~7.5 GB` | `7.42 GB` | **`6.17 GB` (`-1.25 GB`)** | **`-1.3 GB` shared RAM** |
| **Min Free System RAM (32 GB)** | `~0.3 GB` | `0.29 GB` | **`1.10 GB` (`3.8×`)** | **Zero OOM freeze** |
| **D3D12 Errors / `#553` Flicker** | `0 / 0` | `0 / 0` | **`0 / 0`** | **100% visual integrity** |

---

## 6. Phased Implementation Roadmap & Targets

| Phase | Deliverables | Primary Bottleneck | Target Native FPS (RTX 5080, ReBAR ON) | Target RAM / VRAM Impact |
|---|---|---|---|---|
| **Phase 1 (Immediate)** | 1. Accurate `XMemGetWorkingSetStatistics` (A1)<br>2. Batched `CopyDescriptors` (B2.1)<br>3. Cross-Frame `ListViews` (B2.2) | **P1** + **P3** | Dense 3D (`>=10k`): **`11.0 -> 14–16 FPS`**<br>Mid 3D (`1k–4k`): **`21 -> 25–28 FPS`** | Eliminates over-budget eviction churn; `~0` extra RAM |
| **Phase 2 (Memory & Copies)** | 1. Tune `VICTORY_WINDOWS_BAR_MB` (`512–1024 MiB`) (B1)<br>2. Low-Commit `WC_BAR=runs` (B1)<br>3. Idle `loose_mb` LRU Eviction (B4) | **P2** + **P4** | Dense 3D (`7k–10k` / `>=10k`): **`14–16 -> 18–22 FPS`** (`copies 42 -> 18–25 ms`) | Commit **`30.3 -> 22–24 GB`** (`MinRAM 1.1 -> 6–8 GB` free on 32 GB) |
| **Phase 3 (Async Pipeline & UI)** | 1. Isolated Async Compute GPU BCPack + `SW_64KB_D` Detile (A3)<br>2. Native Graphics Tab + auto-tier presets (A5) | **P5** + **P6** + **P8** | Cuts `tex` `15.8 -> < 3 ms`; eliminates streaming spikes; 1-frame sharp textures | Eliminates CPU decompression RAM churn; safe presets on 12/16/24 GB GPUs |
| **Phase 4 (Native RT & Media)** | 1. Native DXR 1.1 `XboxBvhBuilder` Shim (A2)<br>2. Native PC Bink2 + AVX2/WASAPI audio (A4) | **P6** | Dense RT 3D: **`22 -> 28–35+ FPS`** native (`110–140+` with FG4x) | Reduces BVH scratch VRAM & command-list pressure |

---

## 7. Verification Gates

1. **Zero Visual Degradation:** Every change must pass `0` D3D12 errors, `0` `#553` flicker across live screenshots, and `PSNR=INF / SSIM=1.000000` on deterministic synthetic suites (`bcpack-uma-before-after --ab-auto`).
2. **Strict Scene-Aligned A/B:** Compare strictly 3D draw-count buckets (`1k–4k`, `4k–7k`, `7k–10k`, `>=10k`), `Prep`, `copies`, `THIN ms/10k`, `VRAM max`, `DXGI Shared`, `Commit max`, and `MinRAM`.
