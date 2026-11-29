# Real-Time Ray Tracing & Path Tracing Denoiser Research (2023–2026)

Survey of 20 verified GitHub repositories for real-time ray/path tracing denoising, ranked and evaluated for browser WebGPU (`magma-ray-query-shim`) and native DXR/Vulkan pipelines.

---

## Top Recommendations

### (a) Best for WebGPU / WGSL Browser Real-Time Ray Tracing (`magma-ray-query-shim`)
**Winner: Pure-WGSL SVGF / À-Trous Spatiotemporal Denoiser**  
*Reference implementations:* [`JamesRandall/webgpu-doom-pathtracer`](https://github.com/JamesRandall/webgpu-doom-pathtracer) (browser WGSL compute) & [`Patryk27/strolle`](https://github.com/Patryk27/strolle) (`wgpu`/WGSL SVGF + ReSTIR)

- **Why it wins for `magma-ray-query-shim`:**
  - **Dual-backend parity:** Uses pure WGSL compute shaders and standard storage textures, running identically on both Magma's `"hardware"` DXR 1.1 backend and the `"software-bvh"` compute fallback across Chrome/Firefox/Edge/Safari.
  - **Real-time 60 FPS budget:** Temporal reprojection + 3–5 edge-avoiding À-Trous wavelet iterations (~1–3 ms) easily outperforms browser neural U-Nets (`oidn-webgpu` / ONNX) at 1 spp interactive frame rates and avoids temporal flickering.
  - **Zero runtime weight/SDK bloat:** No external ONNX runtime or multi-megabyte neural weights required.
  - **Upgrade path:** Start with albedo demodulation + temporal variance accumulation + À-Trous spatial passes; add A-SVGF gradient estimation or FidelityFX-style tile classification if shadows/reflections are split.

### (b) Best for Native DXR / High-End GPU Path Tracing
**Winner: NVIDIA Real-Time Denoisers — [`NVIDIA-RTX/NRD`](https://github.com/NVIDIA-RTX/NRD) (REBLUR + RELAX + SIGMA)**  
*Reference integration:* [`NVIDIA-RTX/RTXPT`](https://github.com/NVIDIA-RTX/RTXPT)

- **Why it wins for Native DXR / Vulkan:**
  - **Purpose-built for 0.5–1 spp path tracing & ReSTIR:** **REBLUR** (recurrent blur for diffuse/specular/occlusion with hit-distance disocclusion) and **RELAX** (À-Trous wavelet with anti-firefly handling tailored for ReSTIR/RTXDI) plus **SIGMA** (12-tap shadow denoiser).
  - **Cross-vendor & actively maintained (2024–2026):** Pure shader pipeline (Slang/HLSL/GLSL) running on DX12 and Vulkan across NVIDIA, AMD, and Intel GPUs—unlike Tensor-Core-locked DLSS-RR—while supporting Spherical Harmonics (SH) / Spherical Gaussians (SG) and quad intrinsics.
  - **Drop-in neural upgrade compatibility:** Shares the G-buffer/path-space guide layout (normals, roughness, linear depth, motion vectors, hit distance) needed if optionally enabling DLSS Ray Reconstruction on RTX hardware.

---

## Ranked Summary by Use Case

| Rank | Use Case | Top Pick | Runner-Up |
| :--- | :--- | :--- | :--- |
| **1** | **Browser WebGPU / WGSL (`magma-ray-query-shim`)** | Pure-WGSL SVGF / À-Trous (`JamesRandall/webgpu-doom-pathtracer`, `Patryk27/strolle`) | `pmndrs/denoiser` (FidelityFX WGSL ports + optional OIDN ONNX) |
| **2** | **Native DXR / Vulkan Real-Time Path Tracing** | `NVIDIA-RTX/NRD` (REBLUR / RELAX / SIGMA) | `GPUOpen-LibrariesAndSDKs/FidelityFX-SDK` (Shadow/Reflection + Ray Regeneration) |
| **3** | **Progressive / Preview WebGPU Path Tracing** | `pissang/oidn-webgpu` (via `gkjohnson/three-gpu-pathtracer`) | `pmndrs/denoiser` (`fp16` ONNX WebGPU) |
| **4** | **Native Neural / Interactive Research** | `NVIDIA-RTX/RTXPT` (NRD + DLSS-RR + SHaRC) | `CGLab-GIST/cross-denoiser` (SIGGRAPH Asia 2024) |

---

## 20 Verified GitHub Repositories (2023–2026)

### A. Native Production & Reference Denoisers (DXR / Vulkan)

| # | Repository | Recency | Algorithm / Approach | Language / API | Pros & Cons |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | [`NVIDIA-RTX/NRD`](https://github.com/NVIDIA-RTX/NRD) | 2024–2026 | **REBLUR** (recurrent blur), **RELAX** (À-Trous for ReSTIR), **SIGMA** (12-tap shadows); SH/SG modes | HLSL, GLSL, Slang / DX12, Vulkan | **Pros:** Industry standard for 1 spp real-time PT; vendor-agnostic; active 2026 updates (motion bias, ARM64, quad intrinsics). **Cons:** Strict G-buffer/hit-distance contract; heavy integration surface. |
| 2 | [`NVIDIA-RTX/RTXPT`](https://github.com/NVIDIA-RTX/RTXPT) | 2024–2026 | Unified PT with **NRD (REBLUR/RELAX)**, **DLSS-RR**, **ReSTIR DI/GI/PT**, **SHaRC** | C++, Slang / DX12, Vulkan | **Pros:** Best end-to-end reference for path-space decomposition + denoising + caching. **Cons:** Complex codebase; heavy NVIDIA ecosystem coupling. |
| 3 | [`NVIDIA-RTX/NRD-Sample`](https://github.com/NVIDIA-RTX/NRD-Sample) | 2024–2026 | NRD sandbox (**REBLUR**, **RELAX**, **SIGMA**) vs **DLSS-RR**; SH/SG & transparency | C++, HLSL / DX12, Vulkan (NRI) | **Pros:** Direct A/B benchmark between analytic NRD and neural DLSS-RR; clean NRI integration. **Cons:** Sample harness only, not a standalone library. |
| 4 | [`nvpro-samples/vk_denoise_nrd`](https://github.com/nvpro-samples/vk_denoise_nrd) | 2023–2025 | Vulkan **NRD** spatiotemporal integration sample | C++, GLSL / Vulkan | **Pros:** Minimal, focused reference for wiring NRD passes into Vulkan ray tracing. **Cons:** Vulkan-only; inherits NRD buffer requirements. |
| 5 | [`nvpro-samples/vk_gltf_renderer`](https://github.com/nvpro-samples/vk_gltf_renderer) | 2024–2026 | Vulkan RTX path tracer with **DLSS-RR**, **OptiX**, and **OIDN (`vk_oidn`)** | C++, Slang / Vulkan (`nvpro_core2`) | **Pros:** Production-grade PBR glTF 2.0 PT comparing three major AI denoisers. **Cons:** Desktop Vulkan RTX only; AI denoisers require vendor/CUDA runtimes. |
| 6 | [`NVIDIAGameWorks/Falcor`](https://github.com/NVIDIAGameWorks/Falcor) | 2023–2026 | Canonical **SVGF**, **NRD**, and **ReSTIR** render passes in modular render graph | C++, Slang / DX12, Vulkan | **Pros:** Gold-standard research testbed; clean Slang shader passes for SVGF/ReSTIR. **Cons:** Large framework footprint; overkill for shipping engines. |
| 7 | [`GPUOpen-LibrariesAndSDKs/FidelityFX-SDK`](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK) | 2023–2026 | **FidelityFX Shadow/Reflection Denoisers** + ML **FSR Ray Regeneration** | C++, HLSL, GLSL / DX12, Vulkan | **Pros:** Tile-classified fast analytic shaders plus modern ML Ray Regeneration path. **Cons:** Analytic denoisers cover shadows/reflections rather than full diffuse GI. |
| 8 | [`GPUOpen-Effects/FidelityFX-Denoiser`](https://github.com/GPUOpen-Effects/FidelityFX-Denoiser) | 2023–2024 | Spatiotemporal **Shadow** (tile classifier) & roughness-aware **Reflection** filters | HLSL, GLSL / DX12, Vulkan | **Pros:** MIT-licensed, self-contained compute shaders easily portable to WGSL. **Cons:** Legacy standalone repo (superseded by FidelityFX-SDK); no GI denoiser. |

### B. WebGPU / WGSL & Rust (`wgpu`) Real-Time Denoisers

| # | Repository | Recency | Algorithm / Approach | Language / API | Pros & Cons |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 9 | [`JamesRandall/webgpu-doom-pathtracer`](https://github.com/JamesRandall/webgpu-doom-pathtracer) | 2024–2025 | **SVGF-style** `temporal.wgsl` + `denoise.wgsl` (À-Trous wavelet, median, adaptive) | TypeScript, WGSL / WebGPU | **Pros:** 60 FPS in browser without RT cores; pure WGSL compute; directly adaptable to `magma-ray-query-shim`. **Cons:** Tuned for Doom/voxelized geometry; needs motion-vector care for dynamic meshes. |
| 10 | [`Patryk27/strolle`](https://github.com/Patryk27/strolle) | 2023–2024 | **SVGF** + **ReSTIR DI/GI** dynamic global illumination renderer | Rust, WGSL / `wgpu` (Bevy) | **Pros:** Rare full WGSL implementation pairing ReSTIR GI with SVGF on consumer GPUs. **Cons:** Archived/author moved on; tightly coupled to older Bevy/wgpu versions. |
| 11 | [`pmndrs/denoiser`](https://github.com/pmndrs/denoiser) | 2024–2025 | **OIDN U-Net** (`fp16` ONNX/WebGPU) + WGSL **FidelityFX** shadow/reflection ports | TypeScript, WGSL / WebGPU, ONNX | **Pros:** Best off-the-shelf WebGPU denoiser package; supports auxiliary albedo/normal buffers. **Cons:** Neural OIDN mode is heavy for 60 FPS 1 spp; FidelityFX ports only cover shadows/reflections. |
| 12 | [`pissang/oidn-webgpu`](https://github.com/pissang/oidn-webgpu) | 2024–2025 | **OIDN** pre-trained U-Net (`rt_hdr_alb_nrm.tza`) executed via WebGPU compute | TypeScript, WGSL / WebGPU, `wgpu` | **Pros:** Native-quality spatial AI denoising directly in browser or `wgpu` without ONNX Runtime. **Cons:** Spatial-only (flickers on 1 spp motion) and too slow per-frame for 60 FPS on mid-range GPUs. |
| 13 | [`gkjohnson/three-gpu-pathtracer`](https://github.com/gkjohnson/three-gpu-pathtracer) | 2024–2026 | Progressive Three.js PT integrating **`oidn-webgpu`** (`WebGPUPathTracer.setDenoiser`) | JavaScript, GLSL, WGSL / WebGL, WebGPU | **Pros:** Production-ready WebGPU auxiliary buffer setup (albedo/normal) + OIDN hookup. **Cons:** Designed for progressive/converged rendering rather than 60 FPS temporal denoising. |
| 14 | [`GoldwinXS/three-realtime-rt`](https://github.com/GoldwinXS/three-realtime-rt) | 2024–2025 | G-buffer edge-avoiding **À-Trous wavelet** + temporal accumulation + **TAA** | TypeScript, GLSL / Three.js | **Pros:** Clean SVGF-lite + TAA pipeline for real-time shadows and GI in browser. **Cons:** Built on WebGL2 deferred pipeline rather than WebGPU WGSL compute. |
| 15 | [`DanielPettersson/solstrale-rust`](https://github.com/DanielPettersson/solstrale-rust) | 2023–2025 | Variance-guided edge-avoiding **À-Trous wavelet** denoiser | Rust, WGSL / `wgpu` | **Pros:** Clean, lightweight `wgpu`/WGSL compute implementation of variance-guided À-Trous filtering. **Cons:** Lacks temporal reprojection / motion vectors (progressive/static focus). |

### C. Neural, Statistical & SVGF/A-SVGF Research Implementations

| # | Repository | Recency | Algorithm / Approach | Language / API | Pros & Cons |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 16 | [`RenderKit/oidn`](https://github.com/RenderKit/oidn) | 2023–2025 | Multi-vendor GPU **U-Net** denoiser (`v2.3+` adds `OIDN_QUALITY_FAST`) | C++ / SYCL, CUDA, HIP, Metal | **Pros:** Academy Award-winning quality; `FAST` mode enables interactive preview; cross-vendor GPU. **Cons:** Spatial-only (no temporal history); unsuitable alone for 1 spp dynamic 60 FPS games. |
| 17 | [`CGLab-GIST/cross-denoiser`](https://github.com/CGLab-GIST/cross-denoiser) | 2024–2025 | **Online Neural Denoising with Cross-Regression** (SIGGRAPH Asia 2024) | Python, C++ / PyTorch, LibTorch, Falcor | **Pros:** Adapts online per-scene via cross-regression; avoids offline generalization artifacts. **Cons:** Research code (LibTorch/Falcor dependency); not WebGPU/shipping-ready. |
| 18 | [`cg-tuwien/StatMC`](https://github.com/cg-tuwien/StatMC) | 2024–2025 | **Statistical Monte Carlo Denoising** & **StatER** (SIGGRAPH Asia 2024/2025) | C++, CUDA / `pbrt-v3` | **Pros:** Rigorous variance/error estimation & adaptive sampling (ACRR/SMIS). **Cons:** Built on `pbrt-v3` + CUDA; aimed at offline/interactive research rather than real-time DXR. |
| 19 | [`vga-group/tauray`](https://github.com/vga-group/tauray) | 2023–2025 | **SVGF**, **BMFR** (Blockwise Multi-order Feature Regression), **ReSTIR**, Radiance Cascades | C++17, GLSL / Vulkan | **Pros:** Lets you benchmark SVGF vs. BMFR side-by-side with ReSTIR in Vulkan. **Cons:** Research/VR multi-view architecture adds complexity. |
| 20 | [`sultim-t/RayTracedGL1`](https://github.com/sultim-t/RayTracedGL1) | 2023–2025 | **A-SVGF** (gradient-guided adaptive temporal filtering) + **ReSTIR DI/GI** | C++, GLSL / Vulkan RT | **Pros:** Battle-tested real-time A-SVGF handling disocclusions and fast lighting changes in classic games. **Cons:** Vulkan-only; tailored for retro-engine geometry replacement. |

---

## Integration Notes for `magma-ray-query-shim`

To pair a **Pure-WGSL SVGF / À-Trous** denoiser cleanly with `enable magma_ray_query;`:
1. **Separate Primary G-Buffer + Ray-Query Shading:** Output world/view normals, linear depth, motion vectors, and surface albedo alongside raw 1 spp direct/indirect radiance (demodulated by albedo).
2. **Temporal Reprojection Pass (`temporal.wgsl`):** Reproject prior color, moments ($1\text{st}$ and $2\text{nd}$ luminance moments), and history length using motion vectors; reject disocclusions via normal/depth thresholds and clamp history length (e.g., $\le 32$).
3. **Variance Estimation + 3–5 À-Trous Wavelet Passes (`atrous.wgsl`):** Compute spatial variance for low-history pixels, run step sizes $2^0, 2^1, 2^2, 2^3$ with depth/normal/luminance edge-stopping weights, then remodulate albedo.
4. **Optional Neural Capture Mode:** For still/turntable inspection in browser, optionally expose a progressive hook to `pissang/oidn-webgpu` (`rt_hdr_alb_nrm`) once camera motion stops.
