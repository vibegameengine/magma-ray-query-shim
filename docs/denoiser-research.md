# Modern Neural Ray Tracing Denoisers Survey (2024–2026)

Focused survey of **20 verified 2024–2026 GitHub repositories** for **neural / AI Monte Carlo & real-time ray tracing denoising** (excluding legacy analytic SVGF/bilateral-only filters), evaluated for immediate integration into **(a) WebGPU/WGSL** and **(b) Native DXR 1.1 / Vulkan (Magma / MegaBrowser)**.

---

## Concrete Integration Picks: What Can We Ship TODAY?

### (a) WebGPU / WGSL (`magma-ray-query-shim` in Browser)
**Ship Today:** **[`pmndrs/denoiser`](https://github.com/pmndrs/denoiser)** (using `fp16` OIDN U-Net weights from `pmndrs/denoiser-weights` via WGSL compute or `onnxruntime-web` WebGPU EP) — or **[`pissang/oidn-webgpu`](https://github.com/pissang/oidn-webgpu)** if you want zero ONNX runtime dependency.

- **Why it works today:** Operates directly on WebGPU `GPUTexture`/`GPUBuffer` resources on the shared `GPUDevice` with **zero CPU readback**. Requires only 3 textures from `magma_ray_query`: noisy `color`, `albedo`, and `normal`.
- **Practical latency reality:** WebGPU currently lacks Cooperative Vectors / Tensor Core matrix intrinsics, so full-res OIDN U-Net inference is spatial-only and typically ~15–60+ ms at 1080p depending on GPU.
  - **Actionable setup:** Run **`pmndrs/denoiser` (`fp16` ONNX/WGSL)** for progressive path tracing, still/turntable inspection, or half-res (`0.5x`) interactive preview; pair with temporal reprojection (or `pmndrs/denoiser`'s `denoiser/ffx` WGSL passes) during active camera motion so frames stay responsive until camera settle triggers full-res neural denoising.

### (b) Native DXR 1.1 / Vulkan (Magma / MegaBrowser)
Three concrete neural paths ready to integrate today depending on vendor scope:

1. **Best Cross-Vendor Open-Source Neural Denoiser (Zero Proprietary Blobs): [`nvpro-samples/vk_oidn`](https://github.com/nvpro-samples/vk_oidn)** (or upstream **[`RenderKit/oidn`](https://github.com/RenderKit/oidn) v2.3+** with `OIDN_QUALITY_FAST`)
   - **Why integrate today:** `vk_oidn` implements OIDN's U-Net directly in **Slang shaders** using `VK_KHR_cooperative_matrix` (Tensor Core / matrix-core acceleration across NVIDIA/AMD/Intel Vulkan GPUs) behind a **DLSS-style C++ API** (`color`, `albedo`, `normal`). Upstream `oidn` v2.3+ also adds `OIDN_QUALITY_FAST` (1.5×–2× faster, lower VRAM) over SYCL/HIP/CUDA/Metal.
2. **Best 60 FPS Temporal Neural Ray Reconstruction (Shipping Production Quality):**
   - **NVIDIA RTX:** **DLSS Ray Reconstruction (DLSS-RR)** via **[`nvpro-samples/vk_denoise_dlssrr`](https://github.com/nvpro-samples/vk_denoise_dlssrr)** / **[`NVIDIA-RTX/RTXPT`](https://github.com/NVIDIA-RTX/RTXPT)** (unified temporal neural denoiser + upscaler + TAA; requires `color`, `albedo`, `specularAlbedo`, `normalRoughness`, `linearDepth`, `motionVectors`, `hitDistance`).
   - **AMD / Cross-Vendor DX12:** **FSR Ray Regeneration** via **[`GPUOpen-LibrariesAndSDKs/FidelityFX-SDK`](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK)** (or translated from DLSS-RR inputs via **[`LordRhysJones/OptiRR`](https://github.com/LordRhysJones/OptiRR)**).
3. **Best Custom In-Shader Neural Pipeline (2025–2026 Cooperative Vectors): [`NVIDIA-RTX/RTXNS`](https://github.com/NVIDIA-RTX/RTXNS) + [`shader-slang/neural-shading-s25`](https://github.com/shader-slang/neural-shading-s25)**
   - **Why it matters for Magma:** Enables fused tiny neural networks (e.g., online cross-regression [`CGLab-GIST/cross-denoiser`](https://github.com/CGLab-GIST/cross-denoiser) or Neural Incident Radiance Caching [`Mishok43/IVD_NIRC`](https://github.com/Mishok43/IVD_NIRC)) inside DX12 SM 6.9 (`_sm_6_9`) / Vulkan Cooperative Vectors (`spvCooperativeVectorNV`) without external inference runtimes.

---

## 20 Verified Neural Ray Tracing Denoisers & Reconstruction Repos (2024–2026)

### A. Native Real-Time Shader & Hardware-ML Neural Denoisers (DX12 / Vulkan / Slang)

| # | Repository | Year / Venue | Architecture / Technique | Stack / API | Integration Notes |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | [`nvpro-samples/vk_oidn`](https://github.com/nvpro-samples/vk_oidn) | 2024–2026 | Fused **U-Net** in Slang + `VK_KHR_cooperative_matrix` | Slang, C++ / Vulkan | DLSS-style API; Tensor Core accelerated open-source OIDN for Vulkan. Spatial-only (pair with temporal pass for 1 spp motion). |
| 2 | [`nvpro-samples/vk_denoise_dlssrr`](https://github.com/nvpro-samples/vk_denoise_dlssrr) | 2024–2026 | **DLSS Ray Reconstruction** (temporal neural ray reconstruction + upscaling) | C++ / Vulkan, NGX | Gold-standard 60 FPS temporal neural denoiser for 0.5–1 spp PT; requires NVIDIA RTX + proprietary NGX DLLs. |
| 3 | [`NVIDIA-RTX/RTXPT`](https://github.com/NVIDIA-RTX/RTXPT) | 2024–2026 | Path-space decomposition + **DLSS-RR** + **SHaRC** radiance cache | C++, Slang / DX12, Vulkan | Complete reference showing how to feed diffuse/specular hit distance, G-buffers, and cached multi-bounce GI into DLSS-RR. |
| 4 | [`GPUOpen-LibrariesAndSDKs/FidelityFX-SDK`](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK) | 2024–2026 | ML **FSR Ray Regeneration** + **Neural Radiance Caching** (FSR Redstone) | C++, HLSL, GLSL / DX12, Vulkan | Official AMD SDK housing ML-based ray regeneration and neural radiance caching integration paths. |
| 5 | [`NVIDIA-RTX/RTXNS`](https://github.com/NVIDIA-RTX/RTXNS) | 2025–2026 | In-shader **Cooperative Vector MLPs** (RTX Neural Shading SDK) | Slang, HLSL / DX12 SM 6.9, Vulkan | Train and execute lightweight neural networks directly inside ray/compute shaders via hardware cooperative vectors. |
| 6 | [`shader-slang/neural-shading-s25`](https://github.com/shader-slang/neural-shading-s25) | SIGGRAPH 2025–2026 | **Slang Cooperative Vectors** (`spvCooperativeVectorNV`, `_sm_6_9`) + autodiff | Slang, `slangpy`, Python / DX12, Vulkan | Hands-on pipeline for compiling PyTorch/Slang neural networks into fused GPU shader inference/training passes. |
| 7 | [`arm/ai-ml-sdk-for-vulkan`](https://github.com/arm/ai-ml-sdk-for-vulkan) | 2024–2026 | Quantized temporal **Neural Super Sampling (NSS)** + `VK_ARM_tensors` / `VK_ARM_data_graph` | C++, Python / Vulkan | Open-source ML SDK + compute emulation layer (`ai-ml-emulation-layer-for-vulkan`) and model gym for Vulkan neural reconstruction. |
| 8 | [`maanHimself/OpenDLSS-NR`](https://github.com/maanHimself/OpenDLSS-NR) | 2025–2026 | **Shifted-Window Transformer U-Net** (Vulkan Neural Rendering) | C++ / Vulkan | Open-source Vulkan reimplementation of DLSS Neural Rendering's shifted-window transformer U-Net architecture. |
| 9 | [`LordRhysJones/OptiRR`](https://github.com/LordRhysJones/OptiRR) | 2025–2026 | **DLSS-RR → FSR Ray Regeneration** runtime bridge | C++ / DX12, Vulkan | OptiScaler fork translating DLSS-RR guide buffers to AMD's ML FSR Ray Regeneration for broader GPU support. |

### B. WebGPU / WGSL / ONNX Browser & Cross-Vendor U-Net Denoisers

| # | Repository | Year / Release | Architecture / Technique | Stack / API | Integration Notes |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 10 | [`pmndrs/denoiser`](https://github.com/pmndrs/denoiser) | 2024–2026 | **OIDN U-Net** (`fp16`/`fp32` via `pmndrs/denoiser-weights`) + FFX WGSL | TypeScript, WGSL / WebGPU, ONNX, WebNN | Best ready-to-ship WebGPU ML denoiser; zero CPU readback; interchangeable WGSL / `onnxruntime-web` / WebNN backends. |
| 11 | [`pissang/oidn-webgpu`](https://github.com/pissang/oidn-webgpu) | 2024–2025 | **OIDN U-Net** (`.tza` weights) in pure WGSL compute | TypeScript, WGSL / WebGPU, `wgpu` | Runs OIDN weights natively in browser WebGPU or Rust `wgpu` without ONNX Runtime; used by `three-gpu-pathtracer`. |
| 12 | [`RenderKit/oidn`](https://github.com/RenderKit/oidn) | 2024–2026 (v2.3–v2.5) | Cross-vendor GPU **U-Net** (`OIDN_QUALITY_FAST` mode) | C++ / SYCL, CUDA, HIP, Metal | v2.3+ added `OIDN_QUALITY_FAST` (1.5×–2× faster) for interactive preview; canonical weight source for WebGPU/Vulkan ports. |

### C. Academic Neural Denoisers & Neural MC Variance Reduction (2024–2026)

| # | Repository | Year / Venue | Architecture / Technique | Stack / API | Integration Notes |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 13 | [`CGLab-GIST/cross-denoiser`](https://github.com/CGLab-GIST/cross-denoiser) | SIGGRAPH Asia 2024 | **Online Neural Denoising with Cross-Regression** | Python, C++ / PyTorch, LibTorch, Falcor | Adapts online per-scene at runtime to avoid offline generalization failure; includes interactive C++ `falcor` branch. |
| 14 | [`CzzzzH/MLTD`](https://github.com/CzzzzH/MLTD) | SIGGRAPH 2024 | **Recurrent Transformer Blocks** (Restormer + KPCN components) | Python / PyTorch | Temporally stable denoising for difficult Metropolis Light Transport / specular sequences using recurrent transformer blocks. |
| 15 | [`balintio/fssa`](https://github.com/balintio/fssa) | SIGGRAPH 2026 | **Learned Adaptive Sampling + Gather-Pyramidal Neural Filter** | Python / PyTorch | *Forget Superresolution, Sample Adaptively* — targets sub-1-spp real-time PT via stochastic adaptive placement + perceptual loss. |
| 16 | [`Mishok43/IVD_NIRC`](https://github.com/Mishok43/IVD_NIRC) | Eurographics 2025 (Hon. Mention) | **Fully-Fused Tiny Neural Incident Radiance Cache (NIRC) + Two-Level MC** | C++, CUDA / Falcor | Online-trained tiny neural cache reducing GI variance without bias before image-space filtering. |
| 17 | [`pedrovfigueiredo/guiding-df`](https://github.com/pedrovfigueiredo/guiding-df) | EGSR 2025 | **Neural Path Guiding** via Factorized 1D PDFs | Python, C++ | Lightweight neural distribution factorization cutting raw MC path noise upstream of the denoiser. |
| 18 | [`bgyss/nrp`](https://github.com/bgyss/nrp) | EGSR 2026 | **Neural Render Proxies** (Multiresolution Hash-Grid Gathering) | Python / PyTorch | Decouples light-agnostic path caching from neural emission gathering using hashgrid encoding. |
| 19 | [`vibe007/denoising-monte-carlo-renders-with-diffusion-models`](https://github.com/vibe007/denoising-monte-carlo-renders-with-diffusion-models) | 3DV 2025 | **Conditional Pixel-Space Diffusion Model** | Python / PyTorch | Conditions pixel-space diffusion on G-buffers (albedo/normal/noisy PT) to remove heavy-tail fireflies (offline/research). |
| 20 | [`CGLab-GIST/joint-self-attetion`](https://github.com/CGLab-GIST/joint-self-attetion) | CGI 2024 | **Dual/Joint Self-Attention Transformer** | Python / PyTorch | Separate self-attention branches over noisy radiance and auxiliary G-buffers (note repo spelling `attetion`). |

---

## Minimal G-Buffer Contract for Neural Integration

To support both **(a) WebGPU `pmndrs/denoiser`** and **(b) Native `vk_oidn` / DLSS-RR / FSR-RR**, `magma-ray-query-shim` should expose:
- **Required now (Spatial Neural U-Nets — `pmndrs/denoiser`, `vk_oidn`, `oidn`):** `color` (1 spp HDR radiance), `albedo` (diffuse+specular reflectance), `normal` (world/view-space shading normal).
- **Required for 60 FPS Temporal Neural Ray Reconstruction (DLSS-RR / FSR-RR / Online Cross-Regression):** `motionVectors` (screen-space velocity), `linearDepth`, `roughness`, `specularAlbedo`, and `hitDistance` (diffuse/specular ray length).
