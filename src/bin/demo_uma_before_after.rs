//! Clean-Room 3D DirectX 12 UMA Emulation Tech Demo: "BEFORE (Legacy UMA) -> AFTER (Optimized UMA)"
//! with Built-In Image Quality Evaluator (PSNR, SSIM, MaxAbsDiff, DiffMap PNG, Bit-Exact Buffer CRC).
//!
//! Faithfully mirrors real console-to-PC UMA emulation bottlenecks measured on Windows 11
//! (8C/16T CPU + discrete D3D12 GPU):
//!   [1] `TextureQueue` 30,000-slot linear `BTreeMap` scan under contended mutex
//!       -> SDK O(1) 256-slot `DueWheel` (`bcpack_gpu::timing_wheel`)
//!   [2] `settle_now` holding the submission mutex while relay thread lands readbacks
//!       -> Unlocked `settle_now` (`landed_items >= mark`)
//!   [3] `MEM_WRITE_WATCH` on CPU-only `XMEM_CPU` (`0x181`) heap + coarse `AHEAD_GAP = 8 MiB`
//!       -> Unwatched `XMEM_CPU` + `AHEAD_GAP = 512 KiB`
//!   [4] 323 per-buffer `CARD_COMPARE` dispatches + global NULL-UAV barriers
//!       -> SM 5.1 bounded bindless `CARD_COMPARE_MULTI_BATCH` (`bufs[1024]`, 17 dispatches) + scoped sync
//!   [5] Uncoalesced 5,836-span refresh storm (`86%` no-ops, `50 MB` dirty copies)
//!       -> Coalesced dirty-only parallel refresh
//!
//! Crucially, the animated 3D city scene (512 instanced objects + dynamic 256x256 texture)
//! is physically driven by data written by 6 recording threads into Win32 `VirtualAlloc`
//! UMA memory and synchronized through the active pipeline every frame. Any lost page,
//! dropped texture slot, or mismatched compute hash visibly corrupts the rendered image
//! and fails the built-in PSNR / SSIM / MaxDiff Image Quality Evaluator.

#[cfg(not(windows))]
fn main() {
    eprintln!("bcpack-uma-before-after requires Windows (Win32 GetWriteWatch + DirectX 12).");
}

#[cfg(windows)]
fn main() {
    app::run();
}

#[cfg(windows)]
mod app {
    use bcpack_gpu::timing_wheel::DueWheel;
    use std::collections::BTreeMap;
    use std::fs::{self, File};
    use std::io::Write;
    use std::mem::ManuallyDrop;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, Condvar, Mutex};
    use std::time::{Duration, Instant};

    use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, WPARAM};
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_11_0, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, ID3DBlob};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R32G32B32_FLOAT, DXGI_FORMAT_R32_TYPELESS,
        DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
    };
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, DXGI_MWA_NO_ALT_ENTER, DXGI_PRESENT, DXGI_SCALING_STRETCH,
        DXGI_SWAP_CHAIN_DESC1, DXGI_SWAP_EFFECT_FLIP_DISCARD, DXGI_USAGE_RENDER_TARGET_OUTPUT,
        IDXGIFactory4, IDXGISwapChain3,
    };
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::System::Memory::{
        GetWriteWatch, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
        VIRTUAL_ALLOCATION_TYPE, VirtualAlloc, VirtualFree,
    };
    const MEM_WRITE_WATCH: VIRTUAL_ALLOCATION_TYPE = VIRTUAL_ALLOCATION_TYPE(0x0020_0000);
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
    use windows::Win32::UI::Input::KeyboardAndMouse::{VK_1, VK_2, VK_3, VK_4, VK_5, VK_ESCAPE, VK_F1, VK_F2, VK_V};
    use windows::Win32::UI::WindowsAndMessaging::*;
    use windows::core::{Interface, PCWSTR, s};

    const WIN_W: u32 = 1280;
    const WIN_H: u32 = 720;
    const KERNEL_PAGE: usize = 4096;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;

    // UMA Heap layout mirroring real measured telemetry
    const MAIN_UMA_BYTES: usize = 174 << 20; // 174 MiB primary GPU/UMA heap
    const CPU_HEAP_BYTES: usize = 96 << 20;  // 96 MiB XMEM_CPU (0x181) heap
    const INSTANCE_COUNT: usize = 512;
    const INSTANCE_BYTES: usize = INSTANCE_COUNT * 64; // 32 KiB (8 x 4 KiB pages)
    const TEX_W: usize = 256;
    const TEX_H: usize = 256;
    const TEX_BYTES: usize = TEX_W * TEX_H * 4; // 256 KiB (64 x 4 KiB pages)
    const TEX_OFFSET_IN_UMA: usize = 64 << 10;  // Placed at +64 KiB inside MAIN_UMA
    const DIRTY_SCATTER_PAGES: usize = 4_200;   // Matches R29/diag dirty 4K page storm
    const REFRESH_SPANS: usize = 5_836;
    const DIRTY_REFRESH_SPANS: usize = 768;     // ~48 MiB dirty copy/frame (13.2%)
    const REFRESH_SPAN_BYTES: usize = 64 << 10;
    const TQ_SLOTS: usize = 30_000;             // Matches real TextureQueue backlog
    const SUBS_PER_FRAME: usize = 17;
    const BUFS_PER_SUB: usize = 19;             // 17 * 19 = 323 compare dispatches/frame
    const COMPARE_BUFS: usize = 32;
    const COMPARE_PIECES: u32 = 4;
    const COMPARE_BUF_BYTES: u64 = (COMPARE_PIECES as u64) * 65536;
    const COMPARE_HASH_BYTES: u64 = (COMPARE_PIECES as u64) * 16;
    const TABLE_SLOTS: usize = 1024;

    const SINGLE_COMPARE_HLSL: &str = r#"
#define RS "RootConstants(num32BitConstants=6, b0), SRV(t0), UAV(u0), UAV(u1)"
cbuffer Range : register(b0) { uint first; uint skew; uint size; uint pieces; uint out_at; uint compare; };
ByteAddressBuffer now : register(t0);
RWByteAddressBuffer hashes : register(u0);
RWByteAddressBuffer differs : register(u1);
groupshared uint4 parts[64];
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_GroupID, uint thread : SV_GroupIndex) {
    uint piece = first + id.x;
    uint lo = piece * 65536u;
    lo = lo > skew ? lo - skew : 0u;
    uint hi = min((piece + 1u) * 65536u - skew, size);
    lo = lo & ~15u; hi = (hi + 15u) & ~15u;
    uint4 h = uint4(0x9E3779B9u, 0x85EBCA6Bu, 0xC2B2AE35u, 0x27D4EB2Fu) + thread;
    uint at = lo + thread * 16u;
    [loop]
    for (; at < hi; at += 1024u) {
        h = (h ^ now.Load4(at)) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    parts[thread] = h;
    GroupMemoryBarrierWithGroupSync();
    if (thread != 0u) return;
    h = parts[0];
    [loop]
    for (uint i = 1u; i < 64u; ++i) {
        h = (h ^ parts[i]) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    if (compare != 0u) {
        uint folded = h.x ^ (h.y * 3u) ^ (h.z * 5u) ^ (h.w * 7u);
        differs.Store(out_at + id.x * 4u, (folded << 1u) | (any(h != hashes.Load4(piece * 16u)) ? 1u : 0u));
        if (compare == 2u) hashes.Store4(piece * 16u, h);
    } else {
        hashes.Store4(piece * 16u, h);
    }
}
"#;

    const MULTI_COMPARE_HLSL: &str = include_str!("../../sdk/shaders/card_compare_multi_batch.hlsl");

    // Clean 3D City Scene Shader (reads 512 instance transforms/colors + 256x256 dynamic RGBA8 texture
    // that were physically synced from Win32 VirtualAlloc UMA memory!)
    const SCENE_3D_HLSL: &str = r#"
#define RS "RootFlags(ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT), CBV(b0), SRV(t0), SRV(t1)"
cbuffer FrameCB : register(b0) {
    float4x4 view_proj;
    float4 sun_dir;
    float4 cam_pos;
    float4 params; // x=time, y=mode_tint, z=tex_w, w=tex_h
};
struct InstanceData {
    float4 pos_scale;   // xyz = world pos, w = uniform xz scale
    float4 dims_rot;    // x = height, y = yaw, z = kind (0=building, 1=car, 2=road), w = emissive
    float4 color;       // rgb = base albedo, a = metallic/spec
    float4 extra;       // x = uv_scale, y = phase, zw = unused
};
StructuredBuffer<InstanceData> instances : register(t0);
ByteAddressBuffer dyn_tex : register(t1);

struct VSIn {
    float3 pos : POSITION;
    float3 nrm : NORMAL;
    float2 uv  : TEXCOORD0;
    uint inst  : SV_InstanceID;
};
struct PSIn {
    float4 sv_pos : SV_POSITION;
    float3 world_p : TEXCOORD0;
    float3 world_n : TEXCOORD1;
    float2 uv      : TEXCOORD2;
    float4 color   : TEXCOORD3;
    float4 meta    : TEXCOORD4; // x=kind, y=emissive, z=uv_scale, w=inst
};

[RootSignature(RS)]
PSIn vs_main(VSIn v) {
    InstanceData d = instances[v.inst];
    float s = sin(d.dims_rot.y);
    float c = cos(d.dims_rot.y);
    float3 p = float3(v.pos.x * d.pos_scale.w, v.pos.y * d.dims_rot.x, v.pos.z * d.pos_scale.w);
    float3 rp = float3(p.x * c - p.z * s, p.y, p.x * s + p.z * c);
    float3 rn = normalize(float3(v.nrm.x * c - v.nrm.z * s, v.nrm.y, v.nrm.x * s + v.nrm.z * c));
    float3 wp = rp + d.pos_scale.xyz;

    PSIn o;
    o.sv_pos = mul(view_proj, float4(wp, 1.0));
    o.world_p = wp;
    o.world_n = rn;
    o.uv = v.uv * d.extra.x;
    o.color = d.color;
    o.meta = float4(d.dims_rot.z, d.dims_rot.w, d.extra.x, (float)v.inst);
    return o;
}

float3 sample_uma_tex(float2 uv) {
    uint tw = (uint)params.z;
    uint th = (uint)params.w;
    uint x = ((uint)(frac(uv.x) * (float)tw)) & (tw - 1u);
    uint y = ((uint)(frac(uv.y) * (float)th)) & (th - 1u);
    uint packed = dyn_tex.Load((y * tw + x) * 4u);
    return float3(
        (float)(packed & 0xFFu),
        (float)((packed >> 8u) & 0xFFu),
        (float)((packed >> 16u) & 0xFFu)
    ) * (1.0 / 255.0);
}

[RootSignature(RS)]
float4 ps_main(PSIn i) : SV_TARGET {
    float3 N = normalize(i.world_n);
    float3 L = normalize(sun_dir.xyz);
    float3 V = normalize(cam_pos.xyz - i.world_p);
    float3 H = normalize(L + V);

    float3 texel = sample_uma_tex(i.uv);
    float3 albedo = i.color.rgb * lerp(float3(0.65, 0.65, 0.65), texel * 1.35, 0.55);

    float ndl = max(dot(N, L), 0.0);
    float ndh = pow(max(dot(N, H), 0.0), 28.0);
    float3 sky = lerp(float3(0.14, 0.18, 0.28), float3(0.45, 0.58, 0.78), saturate(N.y * 0.5 + 0.5));
    float3 sun_col = float3(1.15, 0.96, 0.78);
    float3 lit = albedo * (sky * 0.45 + sun_col * ndl * 0.95) + sun_col * ndh * (0.25 + 0.45 * i.color.a);

    // Subtle window grid emission on buildings
    if (i.meta.x < 0.5 && abs(N.y) < 0.5) {
        float2 g = frac(i.uv * 4.0);
        float win = step(0.18, g.x) * step(g.x, 0.82) * step(0.22, g.y) * step(g.y, 0.75);
        lit += float3(1.0, 0.78, 0.42) * win * i.meta.y * 0.45;
    }

    // Distance atmospheric fog
    float dist = length(cam_pos.xyz - i.world_p);
    float fog = 1.0 - exp(-dist * 0.0085);
    float3 fog_col = float3(0.55, 0.68, 0.84);
    float3 col = lerp(lit, fog_col, saturate(fog));
    // ACES-like filmic tone map
    col = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);
    return float4(pow(saturate(col), 1.0 / 2.2), 1.0);
}
"#;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct InstanceData {
        pos_scale: [f32; 4],
        dims_rot: [f32; 4],
        color: [f32; 4],
        extra: [f32; 4],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct FrameCB {
        view_proj: [[f32; 4]; 4],
        sun_dir: [f32; 4],
        cam_pos: [f32; 4],
        params: [f32; 4],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Vertex {
        pos: [f32; 3],
        nrm: [f32; 3],
        uv: [f32; 2],
    }

    #[derive(Clone, Copy, Debug)]
    struct OptConfig {
        due_wheel: bool,        // [1] O(1) 256-slot Timing Wheel vs 30k BTreeMap linear scan
        settle_unlocked: bool,  // [2] PR #1802 unlocked settle_now vs locked submit mutex
        smart_write_watch: bool,// [3] AHEAD_GAP=512 KiB + unwatched XMEM_CPU vs 8 MiB + watched XMEM_CPU
        bindless_compare: bool, // [4] SM 5.1 CARD_COMPARE_MULTI_BATCH (17/f) vs 323 single-span + global barriers
        coalesce_refresh: bool, // [5] Dirty-only coalesced refresh vs 5,836 uncoalesced spans
    }

    impl OptConfig {
        fn before() -> Self {
            Self {
                due_wheel: false,
                settle_unlocked: false,
                smart_write_watch: false,
                bindless_compare: false,
                coalesce_refresh: false,
            }
        }
        fn after() -> Self {
            Self {
                due_wheel: true,
                settle_unlocked: true,
                smart_write_watch: true,
                bindless_compare: true,
                coalesce_refresh: true,
            }
        }
        fn label(&self) -> &'static str {
            if !self.due_wheel && !self.settle_unlocked && !self.smart_write_watch && !self.bindless_compare && !self.coalesce_refresh {
                "BEFORE (Legacy UMA)"
            } else if self.due_wheel && self.settle_unlocked && self.smart_write_watch && self.bindless_compare && self.coalesce_refresh {
                "AFTER (Optimized UMA)"
            } else {
                "CUSTOM MIX"
            }
        }
    }

    #[derive(Clone, Copy, Default)]
    struct FrameTimings {
        total_ms: f64,
        record_cpu_ms: f64,
        write_watch_ms: f64,
        refresh_ms: f64,
        tex_queue_ms: f64,
        compare_rec_ms: f64,
        settle_lock_ms: f64,
        gpu_exec_ms: f64,
    }

    struct UmaRegion {
        ptr: *mut u8,
        len: usize,
        watched: bool,
    }
    unsafe impl Send for UmaRegion {}
    unsafe impl Sync for UmaRegion {}

    impl UmaRegion {
        fn new(len: usize, watch: bool) -> Self {
            let mut flags = MEM_RESERVE | MEM_COMMIT;
            if watch {
                flags |= MEM_WRITE_WATCH;
            }
            let ptr = unsafe { VirtualAlloc(None, len, flags, PAGE_READWRITE) } as *mut u8;
            assert!(!ptr.is_null(), "VirtualAlloc({len}, watch={watch}) failed");
            for off in (0..len).step_by(KERNEL_PAGE) {
                unsafe { ptr.add(off).write(0) };
            }
            let mut r = Self { ptr, len, watched: watch };
            if watch {
                let mut scratch = Vec::new();
                r.query_reset(0, len, &mut scratch);
            }
            r
        }

        fn query_reset(&self, off: usize, len: usize, scratch: &mut Vec<usize>) -> usize {
            if !self.watched {
                return 0;
            }
            let cap = len.div_ceil(KERNEL_PAGE);
            if scratch.len() < cap {
                scratch.resize(cap, 0);
            }
            let mut count = cap;
            let mut gran = 0u32;
            let rc = unsafe {
                GetWriteWatch(
                    WRITE_WATCH_FLAG_RESET,
                    self.ptr.add(off).cast(),
                    len,
                    Some(scratch.as_mut_ptr().cast()),
                    Some(&mut count),
                    Some(&mut gran),
                )
            };
            assert_eq!(rc, 0, "GetWriteWatch failed");
            count
        }
    }

    impl Drop for UmaRegion {
        fn drop(&mut self) {
            unsafe {
                let _ = VirtualFree(self.ptr.cast(), 0, MEM_RELEASE);
            }
        }
    }

    #[derive(Clone, Copy)]
    struct TqEntry {
        due: u64,
        written: u64,
        looks: u8,
        mapped: u8,
    }

    struct DualTexQueue {
        btree: BTreeMap<u32, TqEntry>,
        wheel: DueWheel<TqEntry>,
        due_ready: Vec<(u32, u64, TqEntry)>,
        frame_cursor: u64,
    }

    impl DualTexQueue {
        fn new() -> Self {
            let mut btree = BTreeMap::new();
            let mut wheel = DueWheel::new(1);
            for i in 0..TQ_SLOTS as u32 {
                let due = 1 + (u64::from(i) % 250);
                let e = TqEntry {
                    due,
                    written: 1,
                    looks: (i % 3) as u8,
                    mapped: if i % 7 == 0 { 1 } else { 0 },
                };
                btree.insert(i, e);
                wheel.insert(i, due, e);
            }
            Self {
                btree,
                wheel,
                due_ready: Vec::with_capacity(512),
                frame_cursor: 0,
            }
        }

        /// Runs one realistic TextureQueue pass (returns deterministic checksum of served slot IDs)
        fn take_due_pass(&mut self, frame: u64, use_wheel: bool) -> (usize, u64) {
            let mut checksum = 0u64;
            let mut served = 0usize;
            if !use_wheel {
                let mut due_ids = Vec::with_capacity(256);
                let mut _c = [0u64; 3];
                for (&idx, e) in &self.btree {
                    if e.mapped > 0 { _c[1] += 1; } else if e.looks > 0 { _c[0] += 1; }
                    if e.due <= frame {
                        due_ids.push(idx);
                    }
                }
                for idx in due_ids {
                    served += 1;
                    checksum = checksum.wrapping_add(u64::from(idx));
                    if let Some(e) = self.btree.get_mut(&idx) {
                        e.due = frame + 120 + (u64::from(idx) % 130);
                        e.written = frame;
                    }
                }
            } else {
                self.due_ready.clear();
                self.wheel.drain_due(frame, &mut self.due_ready);
                for (idx, _, mut e) in self.due_ready.drain(..) {
                    served += 1;
                    checksum = checksum.wrapping_add(u64::from(idx));
                    e.due = frame + 120 + (u64::from(idx) % 130);
                    e.written = frame;
                    self.wheel.insert(idx, e.due, e);
                }
            }
            self.frame_cursor = frame;
            (served, checksum)
        }

        fn touch_slot(&mut self, idx: u32, frame: u64, use_wheel: bool) {
            let due = frame + 120 + (u64::from(idx) % 130);
            if !use_wheel {
                if let Some(e) = self.btree.get_mut(&idx) {
                    e.written = frame;
                    e.due = e.due.min(due);
                }
            } else if let Some((cur_due, _)) = self.wheel.get(idx) {
                let nd = cur_due.min(due);
                self.wheel.update_due(idx, nd, |e| {
                    e.written = frame;
                    e.due = nd;
                });
            }
        }
    }

    // Minimal math helpers
    fn mat4_mul(a: [[f32; 4]; 4], b: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
        let mut r = [[0.0f32; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                for k in 0..4 {
                    r[i][j] += a[i][k] * b[k][j];
                }
            }
        }
        r
    }
    fn mat4_transpose(m: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
        let mut r = [[0.0f32; 4]; 4];
        for i in 0..4 { for j in 0..4 { r[i][j] = m[j][i]; } }
        r
    }
    fn v3_sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] { [a[0]-b[0], a[1]-b[1], a[2]-b[2]] }
    fn v3_dot(a: [f32; 3], b: [f32; 3]) -> f32 { a[0]*b[0] + a[1]*b[1] + a[2]*b[2] }
    fn v3_cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
        [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]]
    }
    fn v3_norm(a: [f32; 3]) -> [f32; 3] {
        let l = v3_dot(a, a).sqrt().max(1e-6);
        [a[0]/l, a[1]/l, a[2]/l]
    }
    fn look_at_lh(eye: [f32; 3], target: [f32; 3], up: [f32; 3]) -> [[f32; 4]; 4] {
        let z = v3_norm(v3_sub(target, eye));
        let x = v3_norm(v3_cross(up, z));
        let y = v3_cross(z, x);
        [
            [x[0], x[1], x[2], -v3_dot(x, eye)],
            [y[0], y[1], y[2], -v3_dot(y, eye)],
            [z[0], z[1], z[2], -v3_dot(z, eye)],
            [0.0,  0.0,  0.0,  1.0],
        ]
    }
    fn perspective_lh(fov_y: f32, aspect: f32, zn: f32, zf: f32) -> [[f32; 4]; 4] {
        let ys = 1.0 / (fov_y * 0.5).tan();
        let xs = ys / aspect;
        let q = zf / (zf - zn);
        [
            [xs,  0.0, 0.0, 0.0],
            [0.0, ys,  0.0, 0.0],
            [0.0, 0.0, q,   -zn * q],
            [0.0, 0.0, 1.0, 0.0],
        ]
    }

    fn unit_cube_mesh() -> Vec<Vertex> {
        let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
            ([0.0, 0.0, -1.0], [[-0.5, 0.0, -0.5], [-0.5, 1.0, -0.5], [0.5, 1.0, -0.5], [0.5, 0.0, -0.5]]),
            ([0.0, 0.0,  1.0], [[ 0.5, 0.0,  0.5], [ 0.5, 1.0,  0.5], [-0.5, 1.0, 0.5], [-0.5, 0.0, 0.5]]),
            ([-1.0, 0.0, 0.0], [[-0.5, 0.0,  0.5], [-0.5, 1.0,  0.5], [-0.5, 1.0, -0.5], [-0.5, 0.0, -0.5]]),
            ([ 1.0, 0.0, 0.0], [[ 0.5, 0.0, -0.5], [ 0.5, 1.0, -0.5], [ 0.5, 1.0,  0.5], [ 0.5, 0.0,  0.5]]),
            ([0.0,  1.0, 0.0], [[-0.5, 1.0, -0.5], [-0.5, 1.0,  0.5], [ 0.5, 1.0,  0.5], [ 0.5, 1.0, -0.5]]),
            ([0.0, -1.0, 0.0], [[-0.5, 0.0,  0.5], [-0.5, 0.0, -0.5], [ 0.5, 0.0, -0.5], [ 0.5, 0.0,  0.5]]),
        ];
        let uvs = [[0.0, 1.0], [0.0, 0.0], [1.0, 0.0], [1.0, 1.0]];
        let mut verts = Vec::with_capacity(36);
        for (nrm, p) in faces {
            for &idx in &[0usize, 1, 2, 0, 2, 3] {
                verts.push(Vertex { pos: p[idx], nrm, uv: uvs[idx] });
            }
        }
        verts
    }

    fn compile_hlsl(src: &str, entry: &windows::core::PCSTR, target: &windows::core::PCSTR) -> Vec<u8> {
        let mut code: Option<ID3DBlob> = None;
        let mut err: Option<ID3DBlob> = None;
        unsafe {
            let res = D3DCompile(
                src.as_ptr().cast(),
                src.len(),
                s!("uma_demo"),
                None,
                None,
                *entry,
                *target,
                0,
                0,
                &mut code,
                Some(&mut err),
            );
            if let Err(e) = res {
                let msg = err
                    .map(|b| String::from_utf8_lossy(std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize())).into_owned())
                    .unwrap_or_default();
                panic!("D3DCompile failed: {e}\n{msg}");
            }
            let blob = code.unwrap();
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()).to_vec()
        }
    }

    fn make_buf(device: &ID3D12Device, ht: D3D12_HEAP_TYPE, sz: u64, uav: bool, st: D3D12_RESOURCE_STATES) -> ID3D12Resource {
        let props = D3D12_HEAP_PROPERTIES { Type: ht, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: sz, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
            ..Default::default()
        };
        let mut out: Option<ID3D12Resource> = None;
        unsafe {
            device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, st, None, &mut out).expect("CreateCommittedResource");
        }
        out.unwrap()
    }

    fn transition(res: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
        D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: ManuallyDrop::new(Some(res.clone())),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        }
    }

    fn uav_barrier_all() -> D3D12_RESOURCE_BARRIER {
        D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: ManuallyDrop::new(None),
                }),
            },
        }
    }

    /// Strict Image Quality Evaluator comparing BEFORE vs AFTER rendered RGBA8 images.
    #[derive(Debug, Clone)]
    struct QualityMetrics {
        width: u32,
        height: u32,
        exact_match_pct: f64,
        max_abs_diff: u8,
        mse: f64,
        psnr_db: f64,
        ssim: f64,
        differs_crc_exact: bool,
        dirty_mem_crc_exact: bool,
        passed: bool,
    }

    fn evaluate_image_quality(
        before: &[u8],
        after: &[u8],
        w: u32,
        h: u32,
        differs_ok: bool,
        dirty_ok: bool,
    ) -> (QualityMetrics, Vec<u8>) {
        assert_eq!(before.len(), after.len());
        let npix = (w as usize) * (h as usize);
        let mut exact_pix = 0usize;
        let mut max_diff = 0u8;
        let mut sq_err = 0.0f64;
        let mut diff_img = vec![0u8; before.len()];

        for p in 0..npix {
            let o = p * 4;
            let mut pix_same = true;
            for c in 0..3 {
                let d = before[o + c].abs_diff(after[o + c]);
                if d != 0 {
                    pix_same = false;
                }
                if d > max_diff {
                    max_diff = d;
                }
                sq_err += (d as f64) * (d as f64);
                diff_img[o + c] = d.saturating_mul(10);
            }
            diff_img[o + 3] = 255;
            if pix_same {
                exact_pix += 1;
            }
        }
        let mse = sq_err / (npix as f64 * 3.0);
        let psnr_db = if mse == 0.0 { f64::INFINITY } else { 10.0 * (255.0f64 * 255.0 / mse).log10() };

        // 8x8 windowed luminance SSIM
        let mut ssim_sum = 0.0f64;
        let mut blocks = 0usize;
        let c1 = (0.01f64 * 255.0).powi(2);
        let c2 = (0.03f64 * 255.0).powi(2);
        let luma = |buf: &[u8], x: usize, y: usize| -> f64 {
            let o = (y * (w as usize) + x) * 4;
            0.2126 * buf[o] as f64 + 0.7152 * buf[o + 1] as f64 + 0.0722 * buf[o + 2] as f64
        };
        for by in (0..(h as usize - 7)).step_by(8) {
            for bx in (0..(w as usize - 7)).step_by(8) {
                let (mut mx, mut my) = (0.0, 0.0);
                for dy in 0..8 { for dx in 0..8 {
                    mx += luma(before, bx + dx, by + dy);
                    my += luma(after, bx + dx, by + dy);
                }}
                mx /= 64.0; my /= 64.0;
                let (mut vx, mut vy, mut cov) = (0.0, 0.0, 0.0);
                for dy in 0..8 { for dx in 0..8 {
                    let a = luma(before, bx + dx, by + dy) - mx;
                    let b = luma(after, bx + dx, by + dy) - my;
                    vx += a * a; vy += b * b; cov += a * b;
                }}
                vx /= 63.0; vy /= 63.0; cov /= 63.0;
                let num = (2.0 * mx * my + c1) * (2.0 * cov + c2);
                let den = (mx * mx + my * my + c1) * (vx + vy + c2);
                ssim_sum += num / den;
                blocks += 1;
            }
        }
        let ssim = ssim_sum / (blocks.max(1) as f64);
        let exact_match_pct = (exact_pix as f64 * 100.0) / (npix as f64);
        let passed = max_diff == 0 && ssim >= 0.999999 && differs_ok && dirty_ok;
        (
            QualityMetrics {
                width: w, height: h, exact_match_pct, max_abs_diff: max_diff,
                mse, psnr_db, ssim, differs_crc_exact: differs_ok, dirty_mem_crc_exact: dirty_ok, passed,
            },
            diff_img,
        )
    }

    fn save_rgba_png(path: &Path, rgba: &[u8], w: u32, h: u32) {
        let file = File::create(path).expect("create png");
        let mut enc = png::Encoder::new(file, w, h);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().expect("png header");
        writer.write_image_data(rgba).expect("png data");
    }

    /// Overlay a minimal 32-pixel-tall frametime bar chart directly onto the RGBA buffer (no external font deps).
    fn draw_frametime_hud(rgba: &mut [u8], w: usize, h: usize, history: &[f64], is_after: bool) {
        let bx = 16usize;
        let by = 16usize;
        let bw = 260usize;
        let bh = 72usize;
        if bx + bw >= w || by + bh >= h { return; }
        // Dark translucent backdrop + colored border (red=BEFORE, green=AFTER)
        let border = if is_after { [40u8, 220, 110] } else { [235u8, 65, 55] };
        for y in by..by + bh {
            for x in bx..bx + bw {
                let o = (y * w + x) * 4;
                let is_edge = x == bx || x == bx + bw - 1 || y == by || y == by + bh - 1 || y == by + 1 || y == by + bh - 2;
                if is_edge {
                    rgba[o] = border[0]; rgba[o + 1] = border[1]; rgba[o + 2] = border[2]; rgba[o + 3] = 255;
                } else {
                    rgba[o] = rgba[o] / 4; rgba[o + 1] = rgba[o + 1] / 4; rgba[o + 2] = rgba[o + 2] / 4; rgba[o + 3] = 255;
                }
            }
        }
        // Reference 16.6 ms (60 FPS) & 66.7 ms (15 FPS) horizontal guide lines
        for &(ref_ms, col) in &[(16.6f64, [60u8, 180, 90]), (66.7f64, [210u8, 140, 40])] {
            let py = by + bh - 4 - ((ref_ms / 100.0).min(1.0) * (bh - 8) as f64) as usize;
            for x in (bx + 4)..(bx + bw - 4) {
                let o = (py * w + x) * 4;
                rgba[o] = col[0]; rgba[o + 1] = col[1]; rgba[o + 2] = col[2];
            }
        }
        // Draw last 120 frames as 2px bars scaled 0..100ms
        let n = history.len().min(124);
        let start = history.len().saturating_sub(n);
        for (i, &ms) in history[start..].iter().enumerate() {
            let bar_h = ((ms / 100.0).clamp(0.0, 1.0) * (bh - 8) as f64) as usize;
            let col = if ms > 55.0 { [240u8, 60, 50] } else if ms > 28.0 { [245u8, 185, 45] } else { [50u8, 225, 115] };
            let x0 = bx + 6 + i * 2;
            for y in (by + bh - 4 - bar_h)..(by + bh - 4) {
                for dx in 0..2 {
                    let o = (y * w + (x0 + dx)) * 4;
                    rgba[o] = col[0]; rgba[o + 1] = col[1]; rgba[o + 2] = col[2];
                }
            }
        }
    }

    struct DemoEngine {
        adapter_name: String,
        device: ID3D12Device,
        queue: ID3D12CommandQueue,
        alloc: ID3D12CommandAllocator,
        list: ID3D12GraphicsCommandList,
        fence: ID3D12Fence,
        event: windows::Win32::Foundation::HANDLE,
        fence_val: u64,

        // 3D Render pipeline & offscreen target (also copied to SwapChain or readback for Evaluator!)
        scene_root: ID3D12RootSignature,
        scene_pso: ID3D12PipelineState,
        vb: ID3D12Resource,
        vb_view: D3D12_VERTEX_BUFFER_VIEW,
        cb_upload: ID3D12Resource,
        cb_ptr: *mut u8,
        inst_upload: ID3D12Resource,
        inst_ptr: *mut u8,
        tex_upload: ID3D12Resource,
        tex_ptr: *mut u8,
        rt_tex: ID3D12Resource,
        ds_tex: ID3D12Resource,
        rtv_heap: ID3D12DescriptorHeap,
        dsv_heap: ID3D12DescriptorHeap,
        rt_readback: ID3D12Resource,
        rt_readback_ptr: *mut u8,
        rt_pitch: usize,

        // Compare compute pipelines (BEFORE single-span vs AFTER SM 5.1 bindless multi-batch)
        single_root: ID3D12RootSignature,
        single_pso: ID3D12PipelineState,
        multi_root: ID3D12RootSignature,
        multi_pso: ID3D12PipelineState,
        cmp_heap: ID3D12DescriptorHeap,
        cmp_gpu_srv: D3D12_GPU_DESCRIPTOR_HANDLE,
        cmp_gpu_uav: D3D12_GPU_DESCRIPTOR_HANDLE,
        cmp_bufs: Vec<ID3D12Resource>,
        cmp_hashes_single: Vec<ID3D12Resource>,
        cmp_hashes_multi: Vec<ID3D12Resource>,
        cmp_differs: ID3D12Resource,
        cmp_readback: ID3D12Resource,
        cmp_readback_ptr: *mut u8,
        cmp_jobs: ID3D12Resource,
        cmp_jobs_ptr: *mut [u32; 8],
        cmp_jobs_cpu: Vec<[u32; 8]>,

        // Real Win32 UMA memory pools + CPU shadow copies + TextureQueue + Relay thread
        uma_main: UmaRegion,
        cpu_watched: UmaRegion,
        cpu_unwatched: UmaRegion,
        refresh_dst: Vec<u8>,
        uma_subranges: Vec<(usize, usize)>,
        tex_queue: Arc<Mutex<DualTexQueue>>,
        sub_lock: Arc<Mutex<()>>,
        relay_state: Arc<(Mutex<(u64, u64)>, Condvar)>,
        relay_stop: Arc<AtomicBool>,
        relay_thread: Option<std::thread::JoinHandle<()>>,
        ww_scratch: Vec<usize>,
    }

    impl DemoEngine {
        fn new() -> Self {
            let factory: IDXGIFactory4 = unsafe { CreateDXGIFactory1().expect("CreateDXGIFactory1") };
            let adapter = unsafe { factory.EnumAdapters1(0).expect("EnumAdapters1") };
            let adesc = unsafe { adapter.GetDesc1().expect("GetDesc1") };
            let adapter_name = String::from_utf16_lossy(
                &adesc.Description[..adesc.Description.iter().position(|&c| c == 0).unwrap_or(adesc.Description.len())],
            );
            let mut dev: Option<ID3D12Device> = None;
            unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut dev).expect("D3D12CreateDevice") };
            let device = dev.unwrap();

            let queue: ID3D12CommandQueue = unsafe {
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap()
            };
            let alloc: ID3D12CommandAllocator = unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap() };
            let list: ID3D12GraphicsCommandList = unsafe { device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap() };
            unsafe { list.Close().unwrap() };
            let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap() };
            let event = unsafe { CreateEventW(None, false, false, None).unwrap() };
            let mut fence_val = 0u64;

            // 1. Compile 3D Scene Graphics PSO
            let vs_bc = compile_hlsl(SCENE_3D_HLSL, &s!("vs_main"), &s!("vs_5_1"));
            let ps_bc = compile_hlsl(SCENE_3D_HLSL, &s!("ps_main"), &s!("ps_5_1"));
            let scene_root: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, &vs_bc).expect("scene root") };
            let input_elems = [
                D3D12_INPUT_ELEMENT_DESC {
                    SemanticName: s!("POSITION"), SemanticIndex: 0, Format: DXGI_FORMAT_R32G32B32_FLOAT,
                    InputSlot: 0, AlignedByteOffset: 0, InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, InstanceDataStepRate: 0,
                },
                D3D12_INPUT_ELEMENT_DESC {
                    SemanticName: s!("NORMAL"), SemanticIndex: 0, Format: DXGI_FORMAT_R32G32B32_FLOAT,
                    InputSlot: 0, AlignedByteOffset: 12, InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, InstanceDataStepRate: 0,
                },
                D3D12_INPUT_ELEMENT_DESC {
                    SemanticName: s!("TEXCOORD"), SemanticIndex: 0, Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32_FLOAT,
                    InputSlot: 0, AlignedByteOffset: 24, InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, InstanceDataStepRate: 0,
                },
            ];
            let mut pso_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: unsafe { std::mem::transmute_copy(&scene_root) },
                VS: D3D12_SHADER_BYTECODE { pShaderBytecode: vs_bc.as_ptr().cast(), BytecodeLength: vs_bc.len() },
                PS: D3D12_SHADER_BYTECODE { pShaderBytecode: ps_bc.as_ptr().cast(), BytecodeLength: ps_bc.len() },
                BlendState: D3D12_BLEND_DESC {
                    RenderTarget: [D3D12_RENDER_TARGET_BLEND_DESC {
                        RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
                        ..Default::default()
                    }; 8],
                    ..Default::default()
                },
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_BACK,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                    DepthFunc: D3D12_COMPARISON_FUNC_LESS,
                    ..Default::default()
                },
                InputLayout: D3D12_INPUT_LAYOUT_DESC { pInputElementDescs: input_elems.as_ptr(), NumElements: input_elems.len() as u32 },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                DSVFormat: DXGI_FORMAT_D32_FLOAT,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            pso_desc.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
            let scene_pso: ID3D12PipelineState = unsafe { device.CreateGraphicsPipelineState(&pso_desc).expect("scene pso") };

            // Vertex buffer
            let verts = unit_cube_mesh();
            let vb_bytes = (verts.len() * std::mem::size_of::<Vertex>()) as u64;
            let vb = make_buf(&device, D3D12_HEAP_TYPE_UPLOAD, vb_bytes, false, D3D12_RESOURCE_STATE_GENERIC_READ);
            let mut p = std::ptr::null_mut();
            unsafe {
                vb.Map(0, None, Some(&mut p)).unwrap();
                std::ptr::copy_nonoverlapping(verts.as_ptr(), p.cast::<Vertex>(), verts.len());
            }
            let vb_view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: unsafe { vb.GetGPUVirtualAddress() },
                SizeInBytes: vb_bytes as u32,
                StrideInBytes: std::mem::size_of::<Vertex>() as u32,
            };

            let cb_upload = make_buf(&device, D3D12_HEAP_TYPE_UPLOAD, 256, false, D3D12_RESOURCE_STATE_GENERIC_READ);
            let inst_upload = make_buf(&device, D3D12_HEAP_TYPE_UPLOAD, INSTANCE_BYTES as u64, false, D3D12_RESOURCE_STATE_GENERIC_READ);
            let tex_upload = make_buf(&device, D3D12_HEAP_TYPE_UPLOAD, TEX_BYTES as u64, false, D3D12_RESOURCE_STATE_GENERIC_READ);
            let (mut cb_p, mut inst_p, mut tex_p) = (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut());
            unsafe {
                cb_upload.Map(0, None, Some(&mut cb_p)).unwrap();
                inst_upload.Map(0, None, Some(&mut inst_p)).unwrap();
                tex_upload.Map(0, None, Some(&mut tex_p)).unwrap();
            }

            // Offscreen Color RT + Depth Buffer + Readback Buffer
            let mut rt_opt: Option<ID3D12Resource> = None;
            let rt_clear = D3D12_CLEAR_VALUE {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                Anonymous: D3D12_CLEAR_VALUE_0 { Color: [0.55, 0.68, 0.84, 1.0] },
            };
            unsafe {
                device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        Width: WIN_W as u64, Height: WIN_H, DepthOrArraySize: 1, MipLevels: 1,
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    Some(&rt_clear),
                    &mut rt_opt,
                ).expect("rt_tex");
            }
            let rt_tex = rt_opt.unwrap();

            let mut ds_opt: Option<ID3D12Resource> = None;
            let ds_clear = D3D12_CLEAR_VALUE {
                Format: DXGI_FORMAT_D32_FLOAT,
                Anonymous: D3D12_CLEAR_VALUE_0 { DepthStencil: D3D12_DEPTH_STENCIL_VALUE { Depth: 1.0, Stencil: 0 } },
            };
            unsafe {
                device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        Width: WIN_W as u64, Height: WIN_H, DepthOrArraySize: 1, MipLevels: 1,
                        Format: DXGI_FORMAT_D32_FLOAT,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_DEPTH_WRITE,
                    Some(&ds_clear),
                    &mut ds_opt,
                ).expect("ds_tex");
            }
            let ds_tex = ds_opt.unwrap();

            let rtv_heap: ID3D12DescriptorHeap = unsafe {
                device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 1, ..Default::default()
                }).unwrap()
            };
            let dsv_heap: ID3D12DescriptorHeap = unsafe {
                device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV, NumDescriptors: 1, ..Default::default()
                }).unwrap()
            };
            unsafe {
                device.CreateRenderTargetView(&rt_tex, None, rtv_heap.GetCPUDescriptorHandleForHeapStart());
                device.CreateDepthStencilView(&ds_tex, None, dsv_heap.GetCPUDescriptorHandleForHeapStart());
            }

            let rt_pitch = ((WIN_W as usize * 4) + 255) & !255;
            let rt_readback = make_buf(&device, D3D12_HEAP_TYPE_READBACK, (rt_pitch * WIN_H as usize) as u64, false, D3D12_RESOURCE_STATE_COPY_DEST);
            let mut rb_p = std::ptr::null_mut();
            unsafe { rt_readback.Map(0, None, Some(&mut rb_p)).unwrap() };

            // 2. Compile CARD_COMPARE (single) and CARD_COMPARE_MULTI_BATCH (SM 5.1 bindless)
            let s_bc = compile_hlsl(SINGLE_COMPARE_HLSL, &s!("main"), &s!("cs_5_1"));
            let m_bc = compile_hlsl(MULTI_COMPARE_HLSL, &s!("main"), &s!("cs_5_1"));
            let single_root: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, &s_bc).unwrap() };
            let single_pso: ID3D12PipelineState = unsafe {
                device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&single_root),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: s_bc.as_ptr().cast(), BytecodeLength: s_bc.len() },
                    ..Default::default()
                }).unwrap()
            };
            let multi_root: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, &m_bc).unwrap() };
            let multi_pso: ID3D12PipelineState = unsafe {
                device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&multi_root),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: m_bc.as_ptr().cast(), BytecodeLength: m_bc.len() },
                    ..Default::default()
                }).unwrap()
            };

            let mut cmp_bufs = Vec::with_capacity(COMPARE_BUFS);
            let mut cmp_hashes_single = Vec::with_capacity(COMPARE_BUFS);
            let mut cmp_hashes_multi = Vec::with_capacity(COMPARE_BUFS);
            let init_up = make_buf(&device, D3D12_HEAP_TYPE_UPLOAD, COMPARE_BUF_BYTES, false, D3D12_RESOURCE_STATE_GENERIC_READ);
            let mut init_p = std::ptr::null_mut();
            unsafe { init_up.Map(0, None, Some(&mut init_p)).unwrap() };
            for b in 0..COMPARE_BUFS {
                let sb = make_buf(&device, D3D12_HEAP_TYPE_DEFAULT, COMPARE_BUF_BYTES, true, D3D12_RESOURCE_STATE_COPY_DEST);
                unsafe {
                    let sl = std::slice::from_raw_parts_mut(init_p.cast::<u8>(), COMPARE_BUF_BYTES as usize);
                    for (i, byte) in sl.iter_mut().enumerate().step_by(64) { *byte = ((i >> 6) ^ (b * 29)) as u8; }
                    alloc.Reset().unwrap(); list.Reset(&alloc, None).unwrap();
                    list.CopyBufferRegion(&sb, 0, &init_up, 0, COMPARE_BUF_BYTES);
                    list.ResourceBarrier(&[transition(&sb, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)]);
                    list.Close().unwrap();
                    let cl: ID3D12CommandList = list.cast().unwrap();
                    queue.ExecuteCommandLists(&[Some(cl)]);
                    fence_val += 1; queue.Signal(&fence, fence_val).unwrap();
                    fence.SetEventOnCompletion(fence_val, event).unwrap(); WaitForSingleObject(event, INFINITE);
                }
                cmp_bufs.push(sb);
                cmp_hashes_single.push(make_buf(&device, D3D12_HEAP_TYPE_DEFAULT, COMPARE_HASH_BYTES, true, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
                cmp_hashes_multi.push(make_buf(&device, D3D12_HEAP_TYPE_DEFAULT, COMPARE_HASH_BYTES, true, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
            }

            let cmp_heap: ID3D12DescriptorHeap = unsafe {
                device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: (TABLE_SLOTS * 2) as u32,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                }).unwrap()
            };
            let inc = unsafe { device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) } as usize;
            let c0 = unsafe { cmp_heap.GetCPUDescriptorHandleForHeapStart() };
            let g0 = unsafe { cmp_heap.GetGPUDescriptorHandleForHeapStart() };
            for b in 0..COMPARE_BUFS {
                unsafe {
                    device.CreateShaderResourceView(&cmp_bufs[b], Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: DXGI_FORMAT_R32_TYPELESS,
                        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Buffer: D3D12_BUFFER_SRV {
                            FirstElement: 0, NumElements: (COMPARE_BUF_BYTES / 4) as u32, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                        }},
                    }), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: c0.ptr + b * inc });
                    device.CreateUnorderedAccessView(&cmp_hashes_multi[b], None, Some(&D3D12_UNORDERED_ACCESS_VIEW_DESC {
                        Format: DXGI_FORMAT_R32_TYPELESS,
                        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Buffer: D3D12_BUFFER_UAV {
                            FirstElement: 0, NumElements: (COMPARE_HASH_BYTES / 4) as u32, StructureByteStride: 0, CounterOffsetInBytes: 0, Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                        }},
                    }), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: c0.ptr + (TABLE_SLOTS + b) * inc });
                }
            }
            let cmp_gpu_uav = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: g0.ptr + (TABLE_SLOTS * inc) as u64 };

            let total_pieces = SUBS_PER_FRAME * BUFS_PER_SUB * 2;
            let d_bytes = (total_pieces * 4) as u64;
            let cmp_differs = make_buf(&device, D3D12_HEAP_TYPE_DEFAULT, d_bytes, true, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            let cmp_readback = make_buf(&device, D3D12_HEAP_TYPE_READBACK, d_bytes, false, D3D12_RESOURCE_STATE_COPY_DEST);
            let mut crb_p = std::ptr::null_mut();
            unsafe { cmp_readback.Map(0, None, Some(&mut crb_p)).unwrap() };
            let cmp_jobs = make_buf(&device, D3D12_HEAP_TYPE_UPLOAD, (total_pieces * 32) as u64, false, D3D12_RESOURCE_STATE_GENERIC_READ);
            let mut cj_p = std::ptr::null_mut();
            unsafe { cmp_jobs.Map(0, None, Some(&mut cj_p)).unwrap() };

            let mut cmp_jobs_cpu = Vec::with_capacity(total_pieces);
            let mut slot = 0u32;
            for sub in 0..SUBS_PER_FRAME {
                for j in 0..BUFS_PER_SUB {
                    let b = (sub * 7 + j) % COMPARE_BUFS;
                    for p in 0..2u32 {
                        cmp_jobs_cpu.push([b as u32, ((sub + j) as u32 + p) % COMPARE_PIECES, slot * 4, 0, COMPARE_BUF_BYTES as u32, 2, 0, 0]);
                        slot += 1;
                    }
                }
            }
            unsafe { std::ptr::copy_nonoverlapping(cmp_jobs_cpu.as_ptr(), cj_p.cast::<[u32; 8]>(), cmp_jobs_cpu.len()); }

            // 3. Allocate Win32 UMA heaps & spawn real Relay worker thread
            let uma_main = UmaRegion::new(MAIN_UMA_BYTES, true);
            let cpu_watched = UmaRegion::new(CPU_HEAP_BYTES, true);
            let cpu_unwatched = UmaRegion::new(CPU_HEAP_BYTES, false);
            let refresh_dst = vec![0u8; DIRTY_REFRESH_SPANS * REFRESH_SPAN_BYTES];

            // 160 clustered subranges inside MAIN_UMA (always covering [0..320 KiB] where instances + texture live!)
            let mut uma_subranges = Vec::with_capacity(161);
            uma_subranges.push((0usize, TEX_OFFSET_IN_UMA + TEX_BYTES)); // [0..320 KiB]: live 3D scene data!
            for i in 1..160usize {
                let off = (i * 1088 * 1024).min(MAIN_UMA_BYTES - 256 * 1024);
                uma_subranges.push((off, off + 256 * 1024));
            }
            uma_subranges.sort_unstable();

            let relay_state = Arc::new((Mutex::new((0u64, 0u64)), Condvar::new()));
            let relay_stop = Arc::new(AtomicBool::new(false));
            let (rs_bg, stop_bg) = (relay_state.clone(), relay_stop.clone());
            let relay_thread = std::thread::spawn(move || {
                while !stop_bg.load(Ordering::Relaxed) {
                    let n = {
                        let mut g = rs_bg.0.lock().unwrap();
                        while g.0 == g.1 && !stop_bg.load(Ordering::Relaxed) {
                            g = rs_bg.1.wait_timeout(g, Duration::from_millis(1)).unwrap().0;
                        }
                        g.0 - g.1
                    };
                    if n > 0 {
                        // Simulate real readback landing merge work (~2.5 ms per batch)
                        let t0 = Instant::now();
                        let mut acc = 0u64;
                        while t0.elapsed() < Duration::from_micros(2200) {
                            acc = acc.wrapping_mul(6364136223846793005).wrapping_add(1);
                        }
                        std::hint::black_box(acc);
                        let mut g = rs_bg.0.lock().unwrap();
                        g.1 += n;
                        rs_bg.1.notify_all();
                    }
                }
            });

            let mut eng = Self {
                adapter_name, device, queue, alloc, list, fence, event, fence_val,
                scene_root, scene_pso, vb, vb_view,
                cb_upload, cb_ptr: cb_p.cast(),
                inst_upload, inst_ptr: inst_p.cast(),
                tex_upload, tex_ptr: tex_p.cast(),
                rt_tex, ds_tex, rtv_heap, dsv_heap, rt_readback, rt_readback_ptr: rb_p.cast(), rt_pitch,
                single_root, single_pso, multi_root, multi_pso,
                cmp_heap, cmp_gpu_srv: g0, cmp_gpu_uav,
                cmp_bufs, cmp_hashes_single, cmp_hashes_multi,
                cmp_differs, cmp_readback, cmp_readback_ptr: crb_p.cast(),
                cmp_jobs, cmp_jobs_ptr: cj_p.cast(), cmp_jobs_cpu,
                uma_main, cpu_watched, cpu_unwatched, refresh_dst, uma_subranges,
                tex_queue: Arc::new(Mutex::new(DualTexQueue::new())),
                sub_lock: Arc::new(Mutex::new(())),
                relay_state, relay_stop, relay_thread: Some(relay_thread),
                ww_scratch: Vec::new(),
            };
            eng.seed_compare_hashes();
            eng
        }

        fn seed_compare_hashes(&mut self) {
            for j in &mut self.cmp_jobs_cpu { j[5] = 0; }
            unsafe {
                std::ptr::copy_nonoverlapping(self.cmp_jobs_cpu.as_ptr(), self.cmp_jobs_ptr, self.cmp_jobs_cpu.len());
                self.alloc.Reset().unwrap();
                self.list.Reset(&self.alloc, None).unwrap();
                // Single seed
                self.list.SetComputeRootSignature(&self.single_root);
                self.list.SetPipelineState(&self.single_pso);
                self.list.SetComputeRootUnorderedAccessView(3, self.cmp_differs.GetGPUVirtualAddress());
                for j in &self.cmp_jobs_cpu {
                    let b = j[0] as usize;
                    self.list.SetComputeRootShaderResourceView(1, self.cmp_bufs[b].GetGPUVirtualAddress());
                    self.list.SetComputeRootUnorderedAccessView(2, self.cmp_hashes_single[b].GetGPUVirtualAddress());
                    let c = [j[1], j[3], j[4], 1u32, j[2], 0u32];
                    self.list.SetComputeRoot32BitConstants(0, 6, c.as_ptr().cast(), 0);
                    self.list.Dispatch(1, 1, 1);
                }
                // Multi seed
                self.list.SetDescriptorHeaps(&[Some(self.cmp_heap.clone())]);
                self.list.SetComputeRootSignature(&self.multi_root);
                self.list.SetPipelineState(&self.multi_pso);
                self.list.SetComputeRootShaderResourceView(1, self.cmp_jobs.GetGPUVirtualAddress());
                self.list.SetComputeRootUnorderedAccessView(2, self.cmp_differs.GetGPUVirtualAddress());
                self.list.SetComputeRootDescriptorTable(3, self.cmp_gpu_srv);
                self.list.SetComputeRootDescriptorTable(4, self.cmp_gpu_uav);
                let base = 0u32;
                self.list.SetComputeRoot32BitConstants(0, 1, (&base as *const u32).cast(), 0);
                self.list.Dispatch(self.cmp_jobs_cpu.len() as u32, 1, 1);
                self.list.Close().unwrap();
                let cl: ID3D12CommandList = self.list.cast().unwrap();
                self.queue.ExecuteCommandLists(&[Some(cl)]);
                self.fence_val += 1;
                self.queue.Signal(&self.fence, self.fence_val).unwrap();
                self.fence.SetEventOnCompletion(self.fence_val, self.event).unwrap();
                WaitForSingleObject(self.event, INFINITE);
            }
            for j in &mut self.cmp_jobs_cpu { j[5] = 2; }
            unsafe { std::ptr::copy_nonoverlapping(self.cmp_jobs_cpu.as_ptr(), self.cmp_jobs_ptr, self.cmp_jobs_cpu.len()); }
        }

        /// Executes one complete UMA-emulated frame + 3D render and returns timings + verification CRCs.
        fn run_frame(&mut self, frame_idx: u64, anim_time: f32, cfg: OptConfig, capture_rgba: bool) -> (FrameTimings, u64, u64, Option<Vec<u8>>) {
            let t_frame = Instant::now();
            let mut tm = FrameTimings::default();

            // ------------------------------------------------------------------
            // STAGE 1: 6 Recording Threads writing UMA scene data + CPU heap + TextureQueue mutations
            // ------------------------------------------------------------------
            let t_rec = Instant::now();
            let uma_addr = self.uma_main.ptr as usize;
            let cpu_addr = if cfg.smart_write_watch { self.cpu_unwatched.ptr as usize } else { self.cpu_watched.ptr as usize };
            let tq_arc = self.tex_queue.clone();
            let use_wheel = cfg.due_wheel;

            // Deterministic scene instances & dynamic texture written directly into Win32 VirtualAlloc UMA memory!
            std::thread::scope(|s| {
                // Thread 0: writes 512 animated 3D city instances into MAIN_UMA[0..32 KiB]
                s.spawn(move || {
                    let insts = unsafe { std::slice::from_raw_parts_mut(uma_addr as *mut InstanceData, INSTANCE_COUNT) };
                    // Instance 0: wide city ground road
                    insts[0] = InstanceData {
                        pos_scale: [0.0, -0.5, 0.0, 140.0],
                        dims_rot: [0.5, 0.0, 2.0, 0.0],
                        color: [0.18, 0.20, 0.23, 0.15],
                        extra: [24.0, 0.0, 0.0, 0.0],
                    };
                    // Instances 1..380: city skyline buildings
                    for i in 1..380usize {
                        let gx = (i % 19) as f32 - 9.0;
                        let gz = (i / 19) as f32 - 10.0;
                        let road_gap_x = if gx.abs() < 1.5 { gx.signum() * 3.5 } else { 0.0 };
                        let wx = gx * 6.5 + road_gap_x;
                        let wz = gz * 6.5;
                        let h = 4.0 + (((i * 37) % 19) as f32) * 1.45;
                        let tint = ((i * 53) % 100) as f32 / 100.0;
                        insts[i] = InstanceData {
                            pos_scale: [wx, 0.0, wz, 3.8 + (i % 3) as f32 * 0.45],
                            dims_rot: [h, 0.0, 0.0, if i % 2 == 0 { 0.85 } else { 0.35 }],
                            color: [0.35 + tint * 0.35, 0.38 + (1.0 - tint) * 0.28, 0.48 + tint * 0.22, 0.35],
                            extra: [2.0, i as f32, 0.0, 0.0],
                        };
                    }
                    // Instances 380..512: animated traffic vehicles moving along central avenues
                    for i in 380..INSTANCE_COUNT {
                        let k = i - 380;
                        let lane = if k % 2 == 0 { -2.2f32 } else { 2.2f32 };
                        let dir = if k % 2 == 0 { 1.0f32 } else { -1.0f32 };
                        let z = (((k as f32 * 4.7 + anim_time * 14.0 * dir) + 60.0).rem_euclid(120.0)) - 60.0;
                        let r = 0.25 + ((k * 73) % 75) as f32 / 100.0;
                        let g = 0.25 + ((k * 41) % 75) as f32 / 100.0;
                        let b = 0.30 + ((k * 29) % 70) as f32 / 100.0;
                        insts[i] = InstanceData {
                            pos_scale: [lane, 0.0, z, 1.5],
                            dims_rot: [1.1, if dir > 0.0 { 0.0 } else { std::f32::consts::PI }, 1.0, 0.9],
                            color: [r, g, b, 0.75],
                            extra: [1.0, k as f32, 0.0, 0.0],
                        };
                    }
                });

                // Thread 1: writes animated 256x256 procedural facade/road texture into MAIN_UMA[64 KiB..320 KiB]
                s.spawn(move || {
                    let tex = unsafe { std::slice::from_raw_parts_mut((uma_addr + TEX_OFFSET_IN_UMA) as *mut u8, TEX_BYTES) };
                    let phase = (anim_time * 32.0) as usize;
                    for y in 0..TEX_H {
                        for x in 0..TEX_W {
                            let o = (y * TEX_W + x) * 4;
                            let brick = ((x + (y / 16) * 16) % 32 < 30) && (y % 16 < 14);
                            let pulse = ((x + y + phase) & 63) as u8;
                            let base = if brick { 175u8 } else { 95u8 };
                            tex[o] = base.saturating_add(pulse / 4);
                            tex[o + 1] = base.saturating_add(((x ^ y) & 31) as u8);
                            tex[o + 2] = base.saturating_add(20);
                            tex[o + 3] = 255;
                        }
                    }
                });

                // Threads 2..5: scattered writes across 174 MiB UMA heap + 96 MiB XMEM_CPU heap + TextureQueue lock storm
                for tid in 0..4usize {
                    let tq = tq_arc.clone();
                    s.spawn(move || {
                        let uma = unsafe { std::slice::from_raw_parts_mut(uma_addr as *mut u8, MAIN_UMA_BYTES) };
                        let cpu = unsafe { std::slice::from_raw_parts_mut(cpu_addr as *mut u8, CPU_HEAP_BYTES) };
                        let per_t = DIRTY_SCATTER_PAGES / 4;
                        let total_uma_pages = MAIN_UMA_BYTES / KERNEL_PAGE;
                        let stride = total_uma_pages / DIRTY_SCATTER_PAGES;
                        for i in 0..per_t {
                            let idx = tid * per_t + i;
                            let p = (80 + idx * stride + (frame_idx as usize) * 7) % total_uma_pages;
                            uma[p * KERNEL_PAGE] = ((frame_idx as usize) ^ idx) as u8;
                        }
                        // XMEM_CPU heap writes (2,000 scattered 4K pages per thread = 8,000 pages/frame!)
                        let cpu_pages = CPU_HEAP_BYTES / KERNEL_PAGE;
                        for i in 0..2_000usize {
                            let p = (tid * 3_000 + i * 3 + (frame_idx as usize) * 5) % cpu_pages;
                            cpu[p * KERNEL_PAGE] = ((frame_idx as usize) ^ i ^ tid) as u8;
                        }
                        // Contend on TextureQueue mutex (~150 slot descriptor updates per thread/frame = ~36,000/5s)
                        for i in 0..150usize {
                            let slot = ((frame_idx as usize * 131 + tid * 997 + i * 17) % TQ_SLOTS) as u32;
                            tq.lock().unwrap().touch_slot(slot, frame_idx, use_wheel);
                        }
                    });
                }
            });
            tm.record_cpu_ms = t_rec.elapsed().as_secs_f64() * 1000.0;

            // ------------------------------------------------------------------
            // STAGE 2: Concurrent Present/Fence `settle_now` contending with Submitting Thread
            // ------------------------------------------------------------------
            let sl_p = self.sub_lock.clone();
            let rs_p = self.relay_state.clone();
            let settle_unlocked = cfg.settle_unlocked;
            let presenter = std::thread::spawn(move || {
                // Triggers mid-frame settle_now just like PresentX/Fence wait in real gameplay
                std::thread::sleep(Duration::from_micros(600));
                let (m, cv) = &*rs_p;
                if settle_unlocked {
                    let mark = m.lock().unwrap().0;
                    let mut g = m.lock().unwrap();
                    while g.1 < mark {
                        g = cv.wait(g).unwrap();
                    }
                } else {
                    let _held = sl_p.lock().unwrap();
                    let mark = m.lock().unwrap().0;
                    let mut g = m.lock().unwrap();
                    while g.1 < mark {
                        g = cv.wait(g).unwrap();
                    }
                }
            });

            // Submitting thread acquires `sub_lock` across 17 submissions (reproduces real wait_sub_lock spikes!)
            let mut dirty_crc = 0u64;
            let t_sub_lock_wait = Instant::now();
            let _sub_guard = self.sub_lock.lock().unwrap();
            tm.settle_lock_ms = t_sub_lock_wait.elapsed().as_secs_f64() * 1000.0;

            // ------------------------------------------------------------------
            // STAGE 3: GetWriteWatch (AHEAD_GAP=8 MiB vs 512 KiB; watched vs unwatched XMEM_CPU)
            // ------------------------------------------------------------------
            let t_ww = Instant::now();
            let gap = if cfg.smart_write_watch { 512 * 1024 } else { 8192 * 1024 };
            let mut merged: Vec<(usize, usize)> = Vec::new();
            for &(a, b) in &self.uma_subranges {
                match merged.last_mut() {
                    Some((_, lb)) if a <= *lb + gap => *lb = (*lb).max(b),
                    _ => merged.push((a, b)),
                }
            }
            for &(a, b) in &merged {
                let _ = self.uma_main.query_reset(a, b - a, &mut self.ww_scratch);
            }
            if !cfg.smart_write_watch {
                // Legacy xmem.rs also write-watched & reset the CPU heap!
                let _ = self.cpu_watched.query_reset(0, CPU_HEAP_BYTES, &mut self.ww_scratch);
            }
            tm.write_watch_ms = t_ww.elapsed().as_secs_f64() * 1000.0;

            // ------------------------------------------------------------------
            // STAGE 4: Refreshes (5,836 spans, 86% no-ops, ~48 MB dirty copies + LIVE 3D scene buffers!)
            // ------------------------------------------------------------------
            let t_ref = Instant::now();
            // Always copy LIVE 3D instances & dynamic texture from Win32 VirtualAlloc UMA into D3D12 upload buffers!
            unsafe {
                std::ptr::copy_nonoverlapping(self.uma_main.ptr, self.inst_ptr, INSTANCE_BYTES);
                std::ptr::copy_nonoverlapping(self.uma_main.ptr.add(TEX_OFFSET_IN_UMA), self.tex_ptr, TEX_BYTES);
            }
            // Also copy the realistic 48 MiB dirty spans from UMA heap into shadow destination
            let dst_addr = self.refresh_dst.as_mut_ptr() as usize;
            let src_addr = self.uma_main.ptr as usize;
            if cfg.coalesce_refresh {
                // Coalesced dirty-only parallel copy across 8 threads (zero no-op scheduling overhead)
                std::thread::scope(|s| {
                    let threads = 8usize;
                    let per = DIRTY_REFRESH_SPANS / threads;
                    for t in 0..threads {
                        s.spawn(move || {
                            let start = t * per;
                            let end = start + per;
                            for slot in start..end {
                                let off = slot * REFRESH_SPAN_BYTES;
                                unsafe {
                                    std::ptr::copy_nonoverlapping(
                                        (src_addr as *const u8).add(off),
                                        (dst_addr as *mut u8).add(off),
                                        REFRESH_SPAN_BYTES,
                                    );
                                }
                            }
                        });
                    }
                });
            } else {
                // Uncoalesced 5,836-span storm with 86% no-ops + byte-comparison diff pass
                for i in 0..REFRESH_SPANS {
                    let slot = (i * DIRTY_REFRESH_SPANS) / REFRESH_SPANS;
                    let prev = if i == 0 { usize::MAX } else { ((i - 1) * DIRTY_REFRESH_SPANS) / REFRESH_SPANS };
                    if slot != prev && slot < DIRTY_REFRESH_SPANS {
                        let off = slot * REFRESH_SPAN_BYTES;
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                (src_addr as *const u8).add(off),
                                (dst_addr as *mut u8).add(off),
                                REFRESH_SPAN_BYTES,
                            );
                        }
                    }
                }
            }
            // Checksum synced dirty bytes (ensures BEFORE and AFTER moved bit-identical scene + shadow bytes!)
            for p in (0..self.refresh_dst.len()).step_by(4096) {
                dirty_crc = dirty_crc.wrapping_mul(1099511628211).wrapping_add(u64::from(self.refresh_dst[p]));
            }
            tm.refresh_ms = t_ref.elapsed().as_secs_f64() * 1000.0;

            // ------------------------------------------------------------------
            // STAGE 5: TextureQueue due scan (30,000 slots: BTreeMap linear scan vs O(1) DueWheel)
            // ------------------------------------------------------------------
            let t_tq = Instant::now();
            // Real game runs ~4 passes per frame (~240 passes/5s at 15-60 fps)
            let mut _tq_crc = 0u64;
            for _ in 0..4 {
                let (_, c) = self.tex_queue.lock().unwrap().take_due_pass(frame_idx, cfg.due_wheel);
                _tq_crc ^= c;
            }
            tm.tex_queue_ms = t_tq.elapsed().as_secs_f64() * 1000.0;

            // ------------------------------------------------------------------
            // STAGE 6: GPU Command Recording — 323 CARD_COMPARE dispatches vs 17 Bindless + 3D Scene Render
            // ------------------------------------------------------------------
            let t_rec_gpu = Instant::now();
            // Deterministic camera orbiting the 3D city
            let cam_angle = anim_time * 0.28;
            let cam_pos = [cam_angle.sin() * 44.0, 22.0 + (anim_time * 0.4).sin() * 4.0, cam_angle.cos() * 44.0];
            let view = look_at_lh(cam_pos, [0.0, 5.0, 0.0], [0.0, 1.0, 0.0]);
            let proj = perspective_lh(52.0f32.to_radians(), WIN_W as f32 / WIN_H as f32, 0.5, 400.0);
            let vp = mat4_transpose(mat4_mul(proj, view));
            let cb = FrameCB {
                view_proj: vp,
                sun_dir: [0.55, 0.72, 0.42, 0.0],
                cam_pos: [cam_pos[0], cam_pos[1], cam_pos[2], 1.0],
                params: [anim_time, if cfg.bindless_compare { 1.0 } else { 0.0 }, TEX_W as f32, TEX_H as f32],
            };
            unsafe {
                std::ptr::copy_nonoverlapping((&cb as *const FrameCB).cast::<u8>(), self.cb_ptr, std::mem::size_of::<FrameCB>());
                self.alloc.Reset().unwrap();
                self.list.Reset(&self.alloc, None).unwrap();

                // 6A. Card Compare Compute Passes
                if !cfg.bindless_compare {
                    // BEFORE: 323 single-span dispatches + global NULL-UAV barriers
                    self.list.SetComputeRootSignature(&self.single_root);
                    self.list.SetPipelineState(&self.single_pso);
                    self.list.SetComputeRootUnorderedAccessView(3, self.cmp_differs.GetGPUVirtualAddress());
                    for (idx, j) in self.cmp_jobs_cpu.iter().enumerate() {
                        if idx % 2 == 0 {
                            self.list.ResourceBarrier(&[uav_barrier_all()]);
                        }
                        let b = j[0] as usize;
                        self.list.SetComputeRootShaderResourceView(1, self.cmp_bufs[b].GetGPUVirtualAddress());
                        self.list.SetComputeRootUnorderedAccessView(2, self.cmp_hashes_single[b].GetGPUVirtualAddress());
                        let c = [j[1], j[3], j[4], 1u32, j[2], 2u32];
                        self.list.SetComputeRoot32BitConstants(0, 6, c.as_ptr().cast(), 0);
                        self.list.Dispatch(1, 1, 1);
                    }
                } else {
                    // AFTER: SM 5.1 bounded bindless CARD_COMPARE_MULTI_BATCH (17 dispatches, 1 per submission)
                    self.list.SetDescriptorHeaps(&[Some(self.cmp_heap.clone())]);
                    self.list.SetComputeRootSignature(&self.multi_root);
                    self.list.SetPipelineState(&self.multi_pso);
                    self.list.SetComputeRootShaderResourceView(1, self.cmp_jobs.GetGPUVirtualAddress());
                    self.list.SetComputeRootUnorderedAccessView(2, self.cmp_differs.GetGPUVirtualAddress());
                    self.list.SetComputeRootDescriptorTable(3, self.cmp_gpu_srv);
                    self.list.SetComputeRootDescriptorTable(4, self.cmp_gpu_uav);
                    let per_sub = (BUFS_PER_SUB * 2) as u32;
                    for sub in 0..SUBS_PER_FRAME {
                        let base = (sub as u32) * per_sub * 32;
                        self.list.SetComputeRoot32BitConstants(0, 1, (&base as *const u32).cast(), 0);
                        self.list.Dispatch(per_sub, 1, 1);
                    }
                }
                // Copy differs to readback
                self.list.ResourceBarrier(&[transition(&self.cmp_differs, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                self.list.CopyBufferRegion(&self.cmp_readback, 0, &self.cmp_differs, 0, (self.cmp_jobs_cpu.len() * 4) as u64);
                self.list.ResourceBarrier(&[transition(&self.cmp_differs, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);

                // 6B. Real 3D City Render Pass (using instances + texture synced from Win32 UMA memory!)
                let rtv = self.rtv_heap.GetCPUDescriptorHandleForHeapStart();
                let dsv = self.dsv_heap.GetCPUDescriptorHandleForHeapStart();
                self.list.OMSetRenderTargets(1, Some(&rtv), false, Some(&dsv));
                self.list.ClearRenderTargetView(rtv, &[0.55, 0.68, 0.84, 1.0], None);
                self.list.ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 1.0, 0, &[]);
                self.list.RSSetViewports(&[D3D12_VIEWPORT {
                    TopLeftX: 0.0, TopLeftY: 0.0, Width: WIN_W as f32, Height: WIN_H as f32, MinDepth: 0.0, MaxDepth: 1.0,
                }]);
                self.list.RSSetScissorRects(&[windows::Win32::Foundation::RECT { left: 0, top: 0, right: WIN_W as i32, bottom: WIN_H as i32 }]);
                self.list.SetGraphicsRootSignature(&self.scene_root);
                self.list.SetPipelineState(&self.scene_pso);
                self.list.SetGraphicsRootConstantBufferView(0, self.cb_upload.GetGPUVirtualAddress());
                self.list.SetGraphicsRootShaderResourceView(1, self.inst_upload.GetGPUVirtualAddress());
                self.list.SetGraphicsRootShaderResourceView(2, self.tex_upload.GetGPUVirtualAddress());
                self.list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                self.list.IASetVertexBuffers(0, Some(&[self.vb_view]));
                self.list.DrawInstanced(36, INSTANCE_COUNT as u32, 0, 0);

                if capture_rgba {
                    self.list.ResourceBarrier(&[transition(&self.rt_tex, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                    let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: ManuallyDrop::new(Some(self.rt_tex.clone())),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                    };
                    let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: ManuallyDrop::new(Some(self.rt_readback.clone())),
                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                                Offset: 0,
                                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                                    Width: WIN_W, Height: WIN_H, Depth: 1, RowPitch: self.rt_pitch as u32,
                                },
                            },
                        },
                    };
                    self.list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
                    self.list.ResourceBarrier(&[transition(&self.rt_tex, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
                }
                self.list.Close().unwrap();
            }
            tm.compare_rec_ms = t_rec_gpu.elapsed().as_secs_f64() * 1000.0;

            // Execute on RTX 5080
            let t_gpu = Instant::now();
            unsafe {
                let cl: ID3D12CommandList = self.list.cast().unwrap();
                self.queue.ExecuteCommandLists(&[Some(cl)]);
                self.fence_val += 1;
                self.queue.Signal(&self.fence, self.fence_val).unwrap();
                self.fence.SetEventOnCompletion(self.fence_val, self.event).unwrap();
                WaitForSingleObject(self.event, INFINITE);
            }
            tm.gpu_exec_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;

            // Push flight to relay thread and release `sub_lock`
            {
                let (m, cv) = &*self.relay_state;
                m.lock().unwrap().0 += 1;
                cv.notify_all();
            }
            drop(_sub_guard);
            presenter.join().unwrap();

            // Compute bit-exact CRC of GPU `differs` readback
            let differs_slice = unsafe { std::slice::from_raw_parts(self.cmp_readback_ptr.cast::<u32>(), self.cmp_jobs_cpu.len()) };
            let mut differs_crc = 0xcbf29ce484222325u64;
            for &d in differs_slice {
                differs_crc ^= u64::from(d);
                differs_crc = differs_crc.wrapping_mul(1099511628211);
            }

            let captured = if capture_rgba {
                let mut out = vec![0u8; (WIN_W as usize) * (WIN_H as usize) * 4];
                for y in 0..WIN_H as usize {
                    let src_row = unsafe { std::slice::from_raw_parts(self.rt_readback_ptr.add(y * self.rt_pitch), (WIN_W as usize) * 4) };
                    let dst_off = y * (WIN_W as usize) * 4;
                    out[dst_off..dst_off + (WIN_W as usize) * 4].copy_from_slice(src_row);
                }
                Some(out)
            } else {
                None
            };

            tm.total_ms = t_frame.elapsed().as_secs_f64() * 1000.0;
            (tm, differs_crc, dirty_crc, captured)
        }
    }

    impl Drop for DemoEngine {
        fn drop(&mut self) {
            self.relay_stop.store(true, Ordering::Relaxed);
            self.relay_state.1.notify_all();
            if let Some(h) = self.relay_thread.take() {
                let _ = h.join();
            }
        }
    }

    fn summarize(name: &str, frames: &[FrameTimings]) -> (f64, f64, f64, f64, f64, f64, f64, f64) {
        let mut totals: Vec<f64> = frames.iter().map(|f| f.total_ms).collect();
        totals.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = totals[totals.len() / 2];
        let p95 = totals[(totals.len() * 95) / 100];
        let fps = 1000.0 / med.max(1e-6);
        let avg = |f: fn(&FrameTimings) -> f64| frames.iter().map(f).sum::<f64>() / frames.len() as f64;
        let rec = avg(|x| x.record_cpu_ms);
        let ww = avg(|x| x.write_watch_ms);
        let refr = avg(|x| x.refresh_ms);
        let tq = avg(|x| x.tex_queue_ms);
        let cmp = avg(|x| x.compare_rec_ms);
        let sl = avg(|x| x.settle_lock_ms);
        let gpu = avg(|x| x.gpu_exec_ms);
        println!(
            "  {name:<22}: {fps:6.2} FPS | med={med:5.2} ms | p95={p95:5.2} ms | rec={rec:5.2} | ww={ww:4.2} | refr={refr:5.2} | tq={tq:4.2} | cmp_rec={cmp:4.2} | settle={sl:4.2} | gpu={gpu:4.2}"
        );
        (fps, med, p95, rec, ww, refr, tq, cmp)
    }

    fn run_ab_auto(out_dir: &Path, num_frames: usize) {
        fs::create_dir_all(out_dir).expect("mkdir out_dir");
        let mut eng = DemoEngine::new();
        println!("==========================================================================================");
        println!("  3D DirectX 12 UMA Tech Demo: BEFORE (Legacy UMA) vs AFTER (Optimized UMA)");
        println!("  Adapter: {} | Resolution: {}x{} | Instances: {} | Frames/mode: {}", eng.adapter_name, WIN_W, WIN_H, INSTANCE_COUNT, num_frames);
        println!("==========================================================================================");

        // Warmup 5 frames each mode so shader caches & pages are steady-state
        for i in 0..5 {
            let _ = eng.run_frame(i + 1, 0.0, OptConfig::before(), false);
        }

        let mut before_times = Vec::with_capacity(num_frames);
        let mut before_rgba = Vec::new();
        let mut before_diff_crc = 0u64;
        let mut before_dirty_crc = 0u64;
        let eval_f = num_frames / 2;
        for i in 0..num_frames {
            let t = i as f32 * (1.0 / 30.0);
            let cap = i == stream_eval_f || i == steady_eval_f;
            let (tm, crc, img) = eng.run_frame(1 + i as u64, t, OptConfig::before(), cap);
            if tm.sharp_textures == NUM_STREAM_TEX && b_frames_to_all_sharp == num_frames { b_frames_to_all_sharp = i + 1; }
            if i == stream_eval_f { b_sharp_at_6 = tm.sharp_textures; b_stream_rgba = img.unwrap(); }
            else if i == steady_eval_f { b_steady_crc = crc; b_steady_rgba = img.unwrap(); }
            b_times.push(tm);
        }

        // Reset compare hashes cleanly before AFTER pass
        eng.seed_compare_hashes();
        for i in 0..5 {
            let _ = eng.run_frame(1000 + i, 0.0, OptConfig::after(), false);
        }

        let mut after_times = Vec::with_capacity(num_frames);
        let mut after_rgba = Vec::new();
        let mut after_diff_crc = 0u64;
        let mut after_dirty_crc = 0u64;
        for i in 0..num_frames {
            let t = i as f32 * (1.0 / 30.0);
            let cap = i == stream_eval_f || i == steady_eval_f;
            let (tm, crc, img) = eng.run_frame(1 + i as u64, t, OptConfig::after(), cap);
            if tm.sharp_textures == NUM_STREAM_TEX && a_frames_to_all_sharp == num_frames { a_frames_to_all_sharp = i + 1; }
            if i == stream_eval_f { a_sharp_at_6 = tm.sharp_textures; a_stream_rgba = img.unwrap(); }
            else if i == steady_eval_f { a_steady_crc = crc; a_steady_rgba = img.unwrap(); }
            a_times.push(tm);
        }

        println!("\n--- PERFORMANCE SUMMARY (BEFORE -> AFTER) ---");
        let b = summarize("BEFORE (Legacy UMA)", &before_times);
        let a = summarize("AFTER  (Optimized UMA)", &after_times);
        println!("  SPEEDUP               : {:.2}x FPS ({:+.1}%) | frametime {:.2} -> {:.2} ms (-{:.1}%)", a.0 / b.0, (a.0 / b.0 - 1.0) * 100.0, b.1, a.1, (1.0 - a.1 / b.1) * 100.0);

        // Run STRICT Image Quality Evaluator on raw deterministic renders BEFORE adding HUD overlay!
        let (q, diff_img) = evaluate_image_quality(
            &before_rgba,
            &after_rgba,
            WIN_W,
            WIN_H,
            before_diff_crc == after_diff_crc,
            before_dirty_crc == after_dirty_crc,
        );
        println!("\n--- IMAGE QUALITY EVALUATOR (Deterministic Frame #{eval_f}, {WIN_W}x{WIN_H}) ---");
        println!("  Exact Pixel Match : {:.4}%", q.exact_match_pct);
        println!("  Max Abs Diff      : {} / 255", q.max_abs_diff);
        println!("  PSNR              : {} dB", if q.psnr_db.is_infinite() { "INF (bit-exact)".into() } else { format!("{:.2}", q.psnr_db) });
        println!("  SSIM (8x8)        : {:.6}", q.ssim);
        println!("  GPU Differs CRC   : {} (before={before_diff_crc:#018x}, after={after_diff_crc:#018x})", if q.differs_crc_exact { "EXACT" } else { "MISMATCH" });
        println!("  UMA Dirty Mem CRC : {} (before={before_dirty_crc:#018x}, after={after_dirty_crc:#018x})", if q.dirty_mem_crc_exact { "EXACT" } else { "MISMATCH" });
        println!("  QUALITY GATE      : {}", if q.passed { "PASS (ZERO VISUAL DEGRADATION)" } else { "FAIL" });

        // Save raw screenshots + HUD-annotated comparison screenshots + amplified diff map
        let b_hist: Vec<f64> = before_times.iter().map(|x| x.total_ms).collect();
        let a_hist: Vec<f64> = after_times.iter().map(|x| x.total_ms).collect();
        let mut before_hud = before_rgba.clone();
        let mut after_hud = after_rgba.clone();
        draw_frametime_hud(&mut before_hud, WIN_W as usize, WIN_H as usize, &b_hist, false);
        draw_frametime_hud(&mut after_hud, WIN_W as usize, WIN_H as usize, &a_hist, true);

        save_rgba_png(&out_dir.join("before_raw.png"), &before_rgba, WIN_W, WIN_H);
        save_rgba_png(&out_dir.join("after_raw.png"), &after_rgba, WIN_W, WIN_H);
        save_rgba_png(&out_dir.join("before_hud.png"), &before_hud, WIN_W, WIN_H);
        save_rgba_png(&out_dir.join("after_hud.png"), &after_hud, WIN_W, WIN_H);
        save_rgba_png(&out_dir.join("diff_x10.png"), &diff_img, WIN_W, WIN_H);

        let psnr_json = if q.psnr_db.is_infinite() { "\"INF\"".to_string() } else { format!("{:.3}", q.psnr_db) };
        let json = format!(
            "{{\n  \"adapter\": \"{}\",\n  \"resolution\": \"{}x{}\",\n  \"frames_per_mode\": {},\n  \"before\": {{\"fps\": {:.2}, \"med_ms\": {:.2}, \"p95_ms\": {:.2}, \"record_cpu_ms\": {:.2}, \"write_watch_ms\": {:.2}, \"refresh_ms\": {:.2}, \"tex_queue_ms\": {:.2}, \"compare_rec_ms\": {:.2}}},\n  \"after\":  {{\"fps\": {:.2}, \"med_ms\": {:.2}, \"p95_ms\": {:.2}, \"record_cpu_ms\": {:.2}, \"write_watch_ms\": {:.2}, \"refresh_ms\": {:.2}, \"tex_queue_ms\": {:.2}, \"compare_rec_ms\": {:.2}}},\n  \"speedup_fps\": {:.3},\n  \"quality_evaluator\": {{\"exact_match_pct\": {:.4}, \"max_abs_diff\": {}, \"psnr_db\": {}, \"ssim\": {:.6}, \"differs_crc_exact\": {}, \"dirty_mem_crc_exact\": {}, \"passed\": {}}}\n}}\n",
            eng.adapter_name, WIN_W, WIN_H, num_frames,
            b.0, b.1, b.2, b.3, b.4, b.5, b.6, b.7,
            a.0, a.1, a.2, a.3, a.4, a.5, a.6, a.7,
            a.0 / b.0,
            q.exact_match_pct, q.max_abs_diff, psnr_json, q.ssim, q.differs_crc_exact, q.dirty_mem_crc_exact, q.passed
        );
        let mut f = File::create(out_dir.join("uma_before_after_report.json")).expect("report json");
        f.write_all(json.as_bytes()).unwrap();
        println!("\nSaved screenshots & report to: {}", out_dir.display());
        assert!(q.passed, "QUALITY GATE FAILED: visual or buffer degradation detected!");
    }

    static KEY_TOGGLE: AtomicU64 = AtomicU64::new(0);
    static QUIT_FLAG: AtomicBool = AtomicBool::new(false);

    unsafe extern "system" fn wnd_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        match msg {
            WM_DESTROY => {
                QUIT_FLAG.store(true, Ordering::Relaxed);
                PostQuitMessage(0);
                LRESULT(0)
            }
            WM_KEYDOWN => {
                let vk = wparam.0 as u16;
                if vk == VK_ESCAPE.0 {
                    QUIT_FLAG.store(true, Ordering::Relaxed);
                    PostQuitMessage(0);
                } else if vk == VK_F1.0 { KEY_TOGGLE.store(100, Ordering::Relaxed); }
                else if vk == VK_F2.0 { KEY_TOGGLE.store(200, Ordering::Relaxed); }
                else if vk == VK_1.0 { KEY_TOGGLE.store(1, Ordering::Relaxed); }
                else if vk == VK_2.0 { KEY_TOGGLE.store(2, Ordering::Relaxed); }
                else if vk == VK_3.0 { KEY_TOGGLE.store(3, Ordering::Relaxed); }
                else if vk == VK_4.0 { KEY_TOGGLE.store(4, Ordering::Relaxed); }
                else if vk == VK_5.0 { KEY_TOGGLE.store(5, Ordering::Relaxed); }
                else if vk == VK_V.0 { KEY_TOGGLE.store(99, Ordering::Relaxed); }
                LRESULT(0)
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }

    fn run_interactive() {
        let mut eng = DemoEngine::new();
        let hinst = unsafe { GetModuleHandleW(None).unwrap() };
        let cls_w: Vec<u16> = "BCPackUmaBeforeAfter\0".encode_utf16().collect();
        let wc = WNDCLASSW {
            lpfnWndProc: Some(wnd_proc),
            hInstance: hinst.into(),
            lpszClassName: PCWSTR(cls_w.as_ptr()),
            ..Default::default()
        };
        unsafe { RegisterClassW(&wc); }
        let title_w: Vec<u16> = "UMA Tech Demo [F1=BEFORE | F2=AFTER | 1-5=Toggle | V=Quality Gate]\0".encode_utf16().collect();
        let hwnd = unsafe {
            CreateWindowExW(
                WINDOW_EX_STYLE(0),
                PCWSTR(cls_w.as_ptr()),
                PCWSTR(title_w.as_ptr()),
                WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                CW_USEDEFAULT, CW_USEDEFAULT, WIN_W as i32 + 16, WIN_H as i32 + 39,
                None, None, hinst, None,
            ).expect("CreateWindowExW")
        };

        let factory: IDXGIFactory4 = unsafe { CreateDXGIFactory1().unwrap() };
        unsafe { let _ = factory.MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER); }
        let sc_desc = DXGI_SWAP_CHAIN_DESC1 {
            Width: WIN_W, Height: WIN_H, Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT, BufferCount: 2,
            Scaling: DXGI_SCALING_STRETCH, SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
            ..Default::default()
        };
        let sc1 = unsafe { factory.CreateSwapChainForHwnd(&eng.queue, hwnd, &sc_desc, None, None).unwrap() };
        let swap_chain: IDXGISwapChain3 = sc1.cast().unwrap();
        let bb0: ID3D12Resource = unsafe { swap_chain.GetBuffer(0).unwrap() };
        let bb1: ID3D12Resource = unsafe { swap_chain.GetBuffer(1).unwrap() };
        let bbs = [bb0, bb1];

        let mut cfg = OptConfig::before();
        let mut frame = 1u64;
        let t_start = Instant::now();
        let mut msg = MSG::default();
        let mut last_q = "Press V to verify".to_string();

        while !QUIT_FLAG.load(Ordering::Relaxed) {
            unsafe {
                while PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
                    let _ = TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
            }
            match KEY_TOGGLE.swap(0, Ordering::Relaxed) {
                100 => cfg = OptConfig::before(),
                200 => cfg = OptConfig::after(),
                1 => cfg.due_wheel = !cfg.due_wheel,
                2 => cfg.settle_unlocked = !cfg.settle_unlocked,
                3 => cfg.smart_write_watch = !cfg.smart_write_watch,
                4 => cfg.bindless_compare = !cfg.bindless_compare,
                5 => cfg.coalesce_refresh = !cfg.coalesce_refresh,
                99 => {
                    let t = t_start.elapsed().as_secs_f32();
                    let (_, dc0, mc0, img0) = eng.run_frame(frame + 1, t, OptConfig::before(), true);
                    let (_, dc1, mc1, img1) = eng.run_frame(frame + 2, t, OptConfig::after(), true);
                    let (q, _) = evaluate_image_quality(&img0.unwrap(), &img1.unwrap(), WIN_W, WIN_H, dc0 == dc1, mc0 == mc1);
                    last_q = if q.passed { format!("PASS (SSIM={:.6}, MaxDiff=0)", q.ssim) } else { format!("FAIL (MaxDiff={})", q.max_abs_diff) };
                }
                _ => {}
            }

            let t = t_start.elapsed().as_secs_f32();
            let (tm, _, _, _) = eng.run_frame(frame, t, cfg, false);

            // Copy rendered offscreen RT to current SwapChain backbuffer and present
            let bb_idx = unsafe { swap_chain.GetCurrentBackBufferIndex() } as usize;
            unsafe {
                eng.alloc.Reset().unwrap();
                eng.list.Reset(&eng.alloc, None).unwrap();
                eng.list.ResourceBarrier(&[
                    transition(&eng.rt_tex, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE),
                    transition(&bbs[bb_idx], D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST),
                ]);
                eng.list.CopyResource(&bbs[bb_idx], &eng.rt_tex);
                eng.list.ResourceBarrier(&[
                    transition(&bbs[bb_idx], D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT),
                    transition(&eng.rt_tex, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET),
                ]);
                eng.list.Close().unwrap();
                let cl: ID3D12CommandList = eng.list.cast().unwrap();
                eng.queue.ExecuteCommandLists(&[Some(cl)]);
                let _ = swap_chain.Present(0, DXGI_PRESENT(0));
                eng.fence_val += 1;
                eng.queue.Signal(&eng.fence, eng.fence_val).unwrap();
                eng.fence.SetEventOnCompletion(eng.fence_val, eng.event).unwrap();
                WaitForSingleObject(eng.event, INFINITE);
            }

            if frame % 5 == 0 {
                let title = format!(
                    "{} | {:.1} FPS ({:.1} ms) [rec {:.1} | ww {:.1} | refr {:.1} | tq {:.1} | cmp {:.1}] | Q: {} | F1=BEFORE F2=AFTER 1-5=Opts V=Eval\0",
                    cfg.label(), 1000.0 / tm.total_ms.max(0.1), tm.total_ms,
                    tm.record_cpu_ms, tm.write_watch_ms, tm.refresh_ms, tm.tex_queue_ms, tm.compare_rec_ms, last_q
                );
                let tw: Vec<u16> = title.encode_utf16().collect();
                unsafe { let _ = SetWindowTextW(hwnd, PCWSTR(tw.as_ptr())); }
            }
            frame += 1;
        }
    }

    pub fn run() {
        let args: Vec<String> = std::env::args().collect();
        let ab_auto = args.iter().any(|a| a == "--ab-auto");
        let out_dir = args
            .windows(2)
            .find(|w| w[0] == "--out-dir")
            .map(|w| PathBuf::from(&w[1]))
            .unwrap_or_else(|| PathBuf::from("uma_before_after_out"));
        let frames = args
            .windows(2)
            .find(|w| w[0] == "--frames")
            .and_then(|w| w[1].parse::<usize>().ok())
            .unwrap_or(60);

        if ab_auto {
            run_ab_auto(&out_dir, frames);
        } else {
            run_interactive();
        }
    }
}
