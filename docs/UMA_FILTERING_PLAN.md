# UMA-to-dGPU Memory Filtering Plan & Cross-Emulator Prior Art

> **Purpose:** Actionable optimization plan combining (1) why console UMA traffic stalls PC PCIe while native PC engines do not, (2) proven UMA memory-filtering architectures across 5 major console emulators (`shadPS4`, `yuzu`/`Ryujinx`, `Xenia Canary`, `RPCS3`, `WinDurango`/`XWine1`), (3) empirical lessons from Round 39 on RTX 5080, and (4) the concrete R40–R45 implementation roadmap for `VIctory-NVIDIA`.

---

## 1. Why Native PC Engines Don't Hit the PCIe Wall (Console UMA vs PC dGPU)

| Aspect | Gen9 Console (Xbox Series X UMA) | Native PC Engine (Discrete GPU) | Console Binary Under Translator (`VIctory`) |
|---|---|---|---|
| **Memory Topology** | Single `~560 GB/s` GDDR6 pool shared directly by CPU & GPU (no PCIe bus) | Split DDR RAM + GDDR VRAM (`~960 GB/s` on RTX 5080) connected via PCIe (`11.4–25 GB/s`) | Console binary writes all `13.5 GB` into RAM assuming UMA; translator mirrors across PCIe |
| **Static Assets (99%)** | Loaded once into shared GDDR6 | Uploaded once to `DEFAULT` VRAM and freed from RAM (`0` PCIe traffic afterward) | Held simultaneously in RAM (`~13.5 GB`), VRAM (`~12.8 GB`), and `DXGI Shared` (`6–8 GB`) |
| **Per-Frame PCIe Traffic** | N/A | Only `~1–5 MB/frame` (camera matrices, instance transforms, skinning bones) -> `~0.4 ms` on PCIe 3.0 | Tens of MB/frame of dirty pages + `4.1–6.2 GB` of `4 MiB` loose windows -> `42–53 ms` `copies` |
| **Coherency Detection** | Hardware cache coherent | Explicit API transitions by engine | `MEM_WRITE_WATCH` + byte-compare (`Reference` buffer `+955 MB` Commit) + GPU readback checks |

---

## 2. How Top Console Emulators Solve This (Prior Art Survey)

Every major modern console emulator has hit this exact UMA-to-dGPU wall and converged on **five reusable filtering & caching techniques**:

| Emulator (Target Console) | Core UMA Memory Subsystem | How It Filters RAM vs VRAM & Cuts PCIe Traffic | Direct Lesson for `VIctory-NVIDIA` |
|---|---|---|---|
| **`shadPS4`** *(PS4: 8 GB GDDR5 UMA -> Vulkan)* | `BufferCache` + `MemoryTracker` + `FaultManager` (`src/video_core/buffer_cache/`) | - OS page-fault tracking (`userfaultfd` on Linux / `VirtualProtect` on Windows) instead of full scans.<br>- **Sparse arena buffers** + **batched uploads**.<br>- **Selectable Readback Modes** (*Precise / Relaxed / Disabled*) to avoid `Scheduler::Finish` CPU-GPU stalls unless strictly required.<br>- Host-visible ReBAR (`eHostVisible \| eHostCoherent` device-local) for direct streaming. | Adopt **selectable readback tiers** and **batched sparse uploads**; pair ReBAR host-visible VRAM with zero-stall async paths. |
| **`yuzu` / `Ryujinx`** *(Switch: Tegra X1 UMA -> Vulkan)* | Post-rewrite `BufferCache` + `RegionManager` (`video_core/buffer_cache/`) | - **Dual-direction 4 KiB page bitsets (`cpu_modified` & `gpu_modified`)**: only uploads pages where `cpu_modified == 1` AND the range is actually bound by a draw/dispatch.<br>- **Persistent Ring `stream_buffer`** for high-churn dynamic vertex/uniform buffers.<br>- **`VK_EXT_external_memory_host`** (Vulkan equivalent of D3D12 `OpenExistingHeapFromAddress`) to let GPU DMA straight from host RAM with zero CPU `memcpy`.<br>- Deferred `FlushUploadBatch` (coalescing multiple CPU writes within a frame into 1 upload right before GPU use). | Adopt **bind-driven demand sync** (skip dirty pages not referenced by current frame's draws), **4 KiB granular ranges**, and **`OpenExistingHeapFromAddress` + Async COPY** for coherent pools. |
| **`Xenia Canary`** *(Xbox 360: 512 MB GDDR3 UMA -> D3D12/Vulkan)* | `SharedMemory` + Page Watch | - Maps guest physical space as a **single unified GPU storage buffer / tiled resource** so shaders fetch directly without per-object buffer churn.<br>- `PAGE_READONLY` access-violation watch flags only modified 4 KiB pages; **byte-granular dirty ranges** upload only changed spans.<br>- Avoids synchronous `readback_resolve` unless forced; keeps render-target chains GPU-resident. | Reinforces **sub-window granularity** (`VICTORY_WINDOW_KB` instead of monolithic `4 MiB` loose windows) and minimizing synchronous GPU->CPU readbacks. |
| **`RPCS3`** *(PS3: Cell XDR + RSX GDDR3 -> Vulkan)* | `rsx::buffer_cache` + Page Faults | - Separates optional GPU->CPU feedback (`write_color_buffers`) and strict serialization (`strict_rendering_mode`) from the fast async path.<br>- Tracks texture/buffer invalidations via hardware page faults without re-uploading untouched memory. | Confirms **asynchronous decoupled pipelines** + **strict vs relaxed writeback filtering** as key to eliminating `40+ ms` stalls. |
| **`WinDurango` / `XWine1`** *(Xbox One/Series D3D12X -> Win32 D3D12)* | D3D12X UMA Translation Layer | - Maps console UMA pools directly onto Agility SDK **`D3D12_HEAP_TYPE_GPU_UPLOAD`** when BIOS ReBAR (`BAR1 == VRAM`) is available, collapsing `RAM -> UPLOAD -> DEFAULT` into direct CPU-to-VRAM writes. | Already validated in our **R38** (`1k–4k: 15 -> 21 FPS`, `ALL 3D: +25%`, `DXGI Shared: -1.25 GB`) and `bcpack-uma-etalon` (`11.37 GB/s` PCIe 3.0 x16). |

---

## 3. Empirical Findings from Round 39 (RTX 5080, ReBAR ON)

Round 39 (`v22_r39_batch_copy_persist_10m`, `0` D3D12 errors, `0` visual flicker) tested two hypotheses and uncovered **two crucial facts** that immediately sharpen the roadmap:

1. **`XMemGetWorkingSetStatistics` Is Startup-Only (NOT a Gameplay Bottleneck):**
   - Lowering the log interval to `asked < 8 || asked % 64 == 0` proved the title called `XMemGetWorkingSetStatistics` **only 8 times during the first 15 ms of boot** (`used_mb = 8,433..8,481` vs `limit_mb = 13,824` — well *under* budget) and **0 times (fewer than 64) during 10 minutes of 3D gameplay**.
   - **Decision:** Deprioritize `XMemGetWorkingSetStatistics` from Phase 1; focus 100% of engineering effort on active per-frame bottlenecks (`copies`, `loose_mb`, `THIN`, `WC_BAR` Commit).
2. **Why `VICTORY_LIST_VIEWS_FRAME=2` Regressed `THIN ms/10k` (`75.1 -> 97.7 ms/10k`, Reverted Cleanly):**
   - Persisting `ListViews::made` across frames retained **texture** entries from earlier lists/frames. On every subsequent draw binding those textures, `make_listed` hit `Some(false)` -> returned `None` -> bypassed `ListViews` completely and fell back to slow uncached `make_at`!
   - Meanwhile, `CopyDescriptors(n, dst, None, n, src, None)` passed `n` scattered 1-descriptor ranges instead of merging contiguous runs.
   - **Decision:** Reverted R39 cleanly (`HEAD = 7c53e52`). Future R43 will (a) keep **only non-texture buffers** in the cross-frame map (storing per-recording textures separately or evicting stale texture entries on miss), and (b) coalesce contiguous descriptor runs into multi-descriptor `CopyDescriptorsSimple(run_len)` calls.

---

## 4. Concrete Optimization Plan: Memory Filtering & Sync Architecture (R40–R45)

```mermaid
flowchart LR
    GuestAlloc["Console XMem Allocation / Guest RAM Write"]

    GuestAlloc -->|"0x181 CPU-Only (2.1 GB)"| Unwatched["RAM Only: MEM_WRITE_WATCH OFF (0 PCIe)"]
    GuestAlloc -->|"0x1404 / 0x8404 GPU-RO"| StaticVRAM["DEFAULT VRAM: Upload Once + Free Shadow"]
    GuestAlloc -->|"0x2404 WC (4.5 GB) / Hot Write-Only"| TierA["ReBAR GPU_UPLOAD (Direct BAR, 0 DMA, 0 Staging)"]
    GuestAlloc -->|"0x22004 Coherent / Hot RW"| TierB["OpenExistingHeapFromAddress -> Async COPY Queue"]
    GuestAlloc -->|"4 MiB Loose Windows (4.1-6.2 GB)"| WindowFilter["Sub-Window Grid (256-512 KiB) + Hot Windows in BAR + Idle LRU Eviction"]

    subgraph FrameSync["Per-Frame Smart Filtering (Inspired by yuzu / shadPS4 / Xenia)"]
        Demand["Demand-Driven Sync (Only Bound Ranges)"]
        HeatMap["60-Frame Hot/Cold Page Classifier"]
        AsyncPipe["Isolated Async Compute (GPU BCPack + Detile)"]
    end

    TierB --> Demand
    WindowFilter --> HeatMap
    StaticVRAM --> AsyncPipe
```

### Round 40 (Immediate — Zero-Code Config A/B on Existing `victory.exe`, ReBAR ON)
- **Goal:** Directly attack the `4.1–6.2 GB` `loose_mb` pool and `42.2 ms` `copies` wall using built-in `shadow.rs` filters that have never been tested together with **ReBAR ON (`BAR1 = 16 GB`)**:
  - Test **`VICTORY_WINDOWS_BAR_MB=512`** (routes hot loose windows directly to `D3D12_HEAP_TYPE_GPU_UPLOAD`, zero CPU copy, safety-capped at `80%` DXGI VRAM budget).
  - Test **`VICTORY_WINDOW_KB=512` + `VICTORY_WINDOW_TAILS=1`** (replaces monolithic `4 MiB` loose windows with `512 KiB` grid + `256 KiB` tail alignment so untouched megabytes are never allocated or copied — cutting `DXGI Shared` and `Commit`).
- **Expected Impact:** `DXGI Shared` `-1.0 to -2.5 GB`, `Commit` `-1.5 to -3.0 GB`, `copies` `-5 to -12 ms`.

### Round 41 (Hot/Cold Dynamic Buffer Classifier — `shadPS4` / `yuzu` Pattern)
- **Design:** Track a 64-bit write-activity bitmask (`last_64_frames_written: u64`) per `Shadow` buffer/window:
  - **Cold (`0` CPU writes in last `32+` frames):** Promote to pure `DEFAULT` VRAM, disable `MEM_WRITE_WATCH` tracking on its pages (until a write fault/remapping occurs), and drop redundant CPU staging/reference mirrors.
  - **Hot Write-Only (`>=4` writes in last `16` frames, `0` GPU->CPU readbacks):** Route directly into **ReBAR `D3D12_HEAP_TYPE_GPU_UPLOAD`** (`0` DMA, `0` staging).
  - **Hot Read-Write (CPU writes + GPU writebacks):** Keep in cached RAM and sync via **`OpenExistingHeapFromAddress` (`ALLOW_CROSS_ADAPTER`) -> Async `COPY` Queue** (`0` CPU `memcpy`).
- **Expected Impact:** Cuts `Commit` by `2–4 GB` on 32 GB hosts and removes cold buffers from per-frame diff/scan loops.

### Round 42 (Low-Commit `VICTORY_WC_BAR=runs` — Reclaim `~935 MB` Commit)
- **Problem:** PR `#1927` (`VICTORY_WC_BAR=runs`) saves `11 ms` of copies and `1.25 GB` DXGI Shared, but allocates a full-size permanent CPU `Reference` buffer (`+955 MB` Commit) to detect changed byte runs without `#553` flicker.
- **Design:** Replace the permanent full-size `Reference` buffer with **4 KiB block SIMD hashing (`xxHash64` / `blake3` or AVX2 256-bit block digest)** or **sparse on-demand page copies** (only caching reference pages for actively dirtied `MEM_WRITE_WATCH` 4 KiB pages and freeing idle reference pages after 30 frames).
- **Expected Impact:** Keeps full R38 speed + `0` `#553` flicker while cutting `Reference` Commit from `955 MB` down to **`< 40 MB`**.

### Round 43 (Clean Cross-Frame `ListViews` + Contiguous `CopyDescriptors` — Fixing R39 Lesson)
- **Design:**
  1. Separate **non-texture buffer cache** (persisted across frames, invalidated strictly on `SHADOW_EPOCH` or 60-frame sweep) from **per-recording texture cache** (so textures NEVER poison the persistent map with `Some(false)` misses!).
  2. In `DescriptorCopyBatch`, merge adjacent `(dst_i + 1 == dst_{i+1} && src_i + 1 == src_{i+1})` runs into `CopyDescriptorsSimple(run_len)` and keep scattered copies minimal.
- **Expected Impact:** Cuts `THIN >=60k` from `53–75 ms/10k` down to **`~35–42 ms/10k`** (`+15–25%` heavy-city FPS).

### Round 44 (Demand-Driven Sync + Isolated Async Compute GPU BCPack / Detile)
- **Design:**
  1. **Demand-driven upload (`yuzu` `FlushUploadBatch` pattern):** Do not upload dirty pages for buffers/windows that are never bound in the current frame's command lists; coalesce multiple writes to the same buffer inside a frame into 1 pre-draw upload.
  2. **Isolated Async Compute Queue:** Execute `bcpack-gpu-hlsl` + `SW_64KB_D` GPU detile on a dedicated `D3D12_COMMAND_LIST_TYPE_COMPUTE` queue + `AsyncCopyQueue` with GPU-side `ID3D12Fence` waits — completely decoupled from Streamline DLSS FG4x on the Direct queue (`VICTORY_GPU_BCPACK=1` safe with FG4x!).
- **Expected Impact:** Cuts `tex` from `15.8 ms` to `< 3 ms`, eliminates texture pop-in (`146×` proven in `bcpack-uma-before-after`), and lowers PCIe waste.

### Round 45 (Native DXR 1.1 `XboxBvhBuilder` Shim + Selectable Readback Policy)
- **Design:**
  1. Map the 7 `XboxBvhBuilder.dll` methods (`GetPrebuildInfo`, `BuildBatched2X`, `RehydrateBatched2X`, `Copy`, `Set64BitMortonCodes`, ctor/dtor) onto native DXR 1.1 (`ID3D12GraphicsCommandList4::BuildRaytracingAccelerationStructure`) running on hardware RTX RT Cores.
  2. Add `shadPS4`/`RPCS3`-style readback policy toggle (`strict` / `relaxed`) for non-critical GPU->CPU writeback buffers to eliminate remaining sync stalls.
- **Expected Impact:** Pushes dense RT city scenes from `18–22 FPS` toward **`28–35+ FPS` native** (`110–140+` with FG4x).

---

## 5. Strict Verification Gate for Every Round

Every round (R40–R45) is only merged/kept if it satisfies ALL four gates:
1. **Zero D3D12 Errors** (`ERROR` count `= 0`).
2. **Zero Visual Regressions** (live screenshots verified free of `#553` flicker, missing geometry, or corrupted textures).
3. **Strict 3D Draw-Bucket Improvement** (`1k–4k`, `4k–7k`, `7k–10k`, `>=10k` + `THIN ms/10k` + `copies` + `DXGI Shared` / `Commit` / `MinRAM`).
4. **Auto-Revert on Regression** (exactly as applied to R39 when `THIN ms/10k` regressed `+30%`).
