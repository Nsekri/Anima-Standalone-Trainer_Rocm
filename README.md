> [!IMPORTANT]
> **Anima 2B (28-layer) & 2.9B (40-layer) LoRA / Full Finetune training are fully supported on both AMD ROCm 10.2 (Windows, RDNA 4 `gfx1201`) and NVIDIA CUDA (Windows & Linux).**

# Anima Standalone Trainer (ROCm Edition)

A lightweight, self-contained training environment for circlestone-labs' Anima model, adapted and deeply optimized for **Windows AMD ROCm 10.2 / RDNA 4 (`gfx1201`, e.g., Radeon RX 9070 / RX 9070 XT)** while maintaining 100% backward compatibility with NVIDIA CUDA.

Forked from [gazingstars123/Anima-Standalone-Trainer](https://github.com/gazingstars123/Anima-Standalone-Trainer) and built upon [sd-scripts](https://github.com/kohya-ss/sd-scripts).

<img width="2554" height="1234" alt="image" src="https://github.com/user-attachments/assets/cb5ff930-ce8c-49d6-a77a-3da393fe719d" />

---

## Key ROCm 10.2 / AMD GPU Optimizations

All optimizations apply seamlessly to both **Anima 2B (28 layers)** and **Anima 2.9B (40 layers)** (as well as other DiT sizes):

- **Native ROCm Flash SDPA (`AOTriton`)**: Automatically routes `--flash_attn` on ROCm to PyTorch's zero-copy 4D Flash SDPA (`rocm_sdpa_flash`) with `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`, avoiding the ~10× slower third-party `flash_attn` Triton fallback on Windows ROCm.
- **Pure-BF16 Lossless Speedups**:
  - **Fused `RMSNorm` (`F.rms_norm`)**, single-pass top-level **3D RoPE `(cos, sin)` precomputation**, zero-`einops` native tensor views, async `masked_fill` (eliminating per-step `nonzero` GPU-CPU sync), and pinned `DataLoader` + `non_blocking=True` H2D transfers.
  - **Frozen `LLMAdapter` Auto `no_grad`**: Automatically skips redundant backward pass and activation storage through the 6-layer `llm_adapter` when frozen (`llm_adapter_lr = 0` and no LoRA attached).
  - **Zero-VRAM Frozen Attention Fusion (`Fused QKV / KV`)**: Merges frozen Self-Attn `Q/K/V` (`[3D, D]`) and Cross-Attn `K/V` (`[2D, C]`) base projections into single contiguous GEMMs via view slicing (**+0.00 MB** net VRAM, `cos=0.999993`, identical LoRA keys & `state_dict`).
  - **Fused `AdamW` Default**: Enables `fused=True` automatically on ROCm/CUDA (`~1.99 ms/step` vs `38.6 ms` loop), with safe fallback warning when legacy `bitsandbytes` 8-bit/Paged optimizers are configured on ROCm.
  - **Selective Gradient Checkpointing (`--gradient_checkpointing_ratio`)**: Evenly checkpoints a configurable fraction of DiT blocks (`100% / 75% / 50% / 25%`) to trade spare VRAM for +15% lossless throughput.
- **Per-Block `torch.compile` (`Inductor`)**:
  - Compiles each DiT `Block` in-place (`dynamic=True`) for multi-aspect-ratio bucketing with clean `state_dict` keys.
  - Auto-discovers Visual Studio MSVC (`cl.exe` via `vswhere.exe`) outside Developer Command Prompt.
  - Disables noisy Windows WDDM `triton.autotune_pointwise` (cutting 28-layer cold compile from 3–5+ min down to **~55 s**, warm restart **~6.8 s**, with live `[ROCm Compile]` progress logs).
  - Redirects all TorchInductor / Triton / TunableOp caches into the self-contained trainer directory `.Temp/rocm/` (never leaking to system `%TEMP%` or parent directories).
- **RDNA 4 Native OCP FP8 Frozen Backbone (`--fp8_base_unet --fp8_scaled`)**:
  - Graph-break-free `torch._scaled_mm(..., use_fast_accum=True, bias=...)` acceleration fully compatible with Per-Block `torch.compile`, excluding high-precision layers (`x_embedder`, `t_embedder`, `final_layer`, `llm_adapter`, `adaln_modulation`, norms), keeping all LoRA weights/optimizer states in full FP32/BF16.
  - Optional `--fp8_bwd` (`OCP E5M2 × E4M3FN`) hardware backward `dX` acceleration.
- **ROCm `TunableOp` + Offline Pre-Tuning**: Supports capped online tuning, `wildcard_fallback_enable(True)`, and offline GEMM pre-tuning via `tools/rocm_pretune_gemm.py` (+8%–15% lossless BLAS GEMM speedup).
- **Web UI AMD ADL2 Telemetry**: Zero-PyTorch, zero-VRAM persistent Windows AMD GPU monitor (`training-ui/lib/amd_gpu_stats.py` via system `atiadlxx.dll`) reporting live utilization, VRAM, temperature, and real Total Board Power (TBP).

---

## Verified Benchmarks (RX 9070 XT 16 GB, Windows 11, PyTorch `2.15.0+rocm10.2.0`)

### Real 28-Layer Anima 2B LoRA (`448 LoRA r=16`, `768×1024`, Pure BF16)

| Configuration | Step Time | Throughput | Trainer Peak VRAM | Notes |
| :--- | :---: | :---: | :---: | :--- |
| BF16 + Per-Block Compile + `GC 100%` | `684.6 ms` | `1.46 img/s` | `4.94 GB` | Cold compile ~55 s, warm restart **6.8 s** |
| **BF16 + Per-Block Compile + `GC 50%`** | **`594.4 ms`** | **`1.68 img/s` (+15.2%)** | **`8.92 GB`** | **Recommended 16 GB Pure-BF16 sweet spot** |
| **+ v3 Fused QKV/KV + Frozen `LLMAdapter` `no_grad` (with 6L Adapter)** | **`598.1 ms`** | **`1.67 img/s`** | **`9.15 GB`** | Zero accuracy loss (`cos=0.999993`), +0.00 MB weight VRAM |

### Single Anima 2B/2.9B Block (`dim=2048, S=4096, 10 LoRA r=16`)

| Execution Path | Time / Block | vs BF16 Eager | Weight VRAM / Block |
| :--- | :---: | :---: | :---: |
| BF16 Eager (`F.rms_norm` + ROCm Flash SDPA + RoPE + zero-einops) | `46.56 ms` | `1.00×` | `133.6 MB` |
| BF16 + Per-Block Compile (`dynamic=True`) | `40.75 ms` | `1.14×` | `133.6 MB` |
| **RDNA 4 FP8 FwdOnly (`e4m3fn + use_fast_accum`) + Compile** | **`38.96 ms`** | **`1.20×`** | **`73.6 MB` (-44.9%)** |
| **RDNA 4 FP8 Dual (`Fwd e4m3fn + Bwd e5m2`) + Compile** | **`36.32 ms`** | **`1.28×`** | **`73.6 MB` (-44.9%)** |

---

## Prerequisites

### AMD ROCm 10.2 (Windows — Recommended for RX 9070 / RDNA 4)
- **Windows 11 x86_64** with recent AMD Radeon driver (HIP runtime included)
- **Python 3.12** or **`uv`** (`setup_env_rocm.bat` installs Python 3.12 automatically when `uv` is present)
- **Node.js 18+** (Required for the Web UI)
- **Visual Studio 2022 Community / Build Tools (C++ Desktop / MSVC `cl.exe`)** — required if enabling `Torch Compile` (`triton-windows` / Inductor)

### NVIDIA CUDA (Windows & Linux)
- **Python 3.10+** (Python 3.12 recommended)
- **Node.js 18+**
- **CUDA 12.7+**

---

## Installation

### 1. Clone the repository
```bash
git clone https://github.com/Nsekri/Anima-Standalone-Trainer_Rocm.git
cd Anima-Standalone-Trainer_Rocm
```

### 2. Set up the environment

**AMD ROCm 10.2 (Windows):**
```powershell
.\setup_env_rocm.bat
```
- Automatically reads your active Windows system proxy for the session if enabled.
- Creates a local `venv` and installs `torch[device-gfx1201]==2.15.0+rocm10.2.0`, `torchvision[device-gfx1201]==0.29.2+rocm10.2.0`, `triton-windows`, trainer requirements (`requirements_rocm.txt`), and Web UI `node_modules`.
- For non-`gfx1201` AMD GPUs, override the architecture target before running:
  ```powershell
  $env:ROCM_ARCH="gfx1100"; .\setup_env_rocm.bat
  ```

**NVIDIA CUDA (Windows / Linux):**
```powershell
# Windows
.\setup_env.bat

# Linux
./setup_env.sh
```

---

## Launching the UI

**Windows:**
```cmd
.\training-ui\start_training_ui_anima.bat
```
*(Automatically pre-injects ROCm runtime variables `HIP_FORCE_DEV_KERNARG=1`, `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`, `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True`, and `SAFETENSORS_FAST_GPU=1`; ignored safely on CUDA.)*

**Linux:**
```bash
./training-ui/start_linux.sh
```

Once launched, open your browser to: `http://localhost:3000`

---

## First Time Setup

1. Click **Global Settings** (gear icon) in the bottom-left corner.
2. Configure model paths:
   - **DiT Model Path** — Anima DiT safetensors file (2B 28L or 2.9B 40L)
   - **VAE Path** — WanVAE / Qwen Image VAE safetensors file
   - **TE Path** — Qwen3 0.6B text encoder safetensors file
   - **Venv Path** — Leave blank to use the local `venv` automatically
3. Click **Save**.

---

## Recommended Settings for RX 9070 XT (16 GB VRAM)

- **Highest Quality (Pure BF16, Anima 2B 28L, `768×1024`–`1024×1024`)**:
  - `Mixed Precision = bf16`, `Optimizer = AdamW` (auto `fused=True`), `Flash Attention = ON`, `Torch Compile (Per-Block) = ON`
  - `Gradient Checkpointing = ON` with **`Gradient Checkpointing Ratio = 50%`** (`~8.9 GB` trainer VRAM, +15% lossless speedup)
  - `DataLoader Workers = 0` or `2` when disk latent/text caching is enabled (saves ~30 s Windows `spawn` startup overhead)
- **High Resolution (`1088×1472`–`1536px`) or Anima 2.9B (40L)**:
  - Keep `Gradient Checkpointing Ratio = 75%`–`100%`, or enable **`FP8 Base DiT (RDNA 4 Scaled FP8)`** (saves ~1.7–2.4 GB VRAM with near-identical visual quality; optionally check `FP8 Backward dX` for maximum throughput).
- **Windows WDDM VRAM Tip**: Because Windows desktop/browsers reserve ~4.5–5.5 GB of dedicated VRAM, keep trainer VRAM under ~10 GB on 16 GB cards. Crossing the dedicated limit triggers silent WDDM paging to system RAM over PCIe (2.5×–3.5× slowdown).

### Optional: Offline `TunableOp` GEMM Pre-Tuning (+8%–15% Pure-BF16 GEMM Speedup)

Run once before training to scan optimal `hipBLASLt` kernels for your dataset's bucket resolutions (supports incremental appending; shared between 2B and 2.9B):
```powershell
.\venv\Scripts\python.exe tools\rocm_pretune_gemm.py --resolutions 768x1024,1024x1024,1088x1472,1472x1088
```
Then enable **`ROCm TunableOp (GEMM Auto-Tuning)`** under `Training -> Performance` in the Web UI. Results are cached in `.Temp/rocm/tunableop/tunableop_gfx1201.csv`.

---

## Multi-GPU

Tested on upstream CUDA setups (`torch 2.7+cu128` / `torch 2.10+cu130` with [PyTorch PR #175316](https://github.com/pytorch/pytorch/pull/175316) for Windows `libuv`). Multi-GPU inference and TP/SP modes remain intact.

<img width="1052" height="848" alt="image" src="https://github.com/user-attachments/assets/54192c8f-1501-4a38-b745-3b26499aca5f" />

---

## Update & Redistribution Notes

To update:
```cmd
git pull
```

- All runtime caches (`inductor_cache`, `triton_cache`, `tunableop`) are stored strictly inside the trainer root under `.Temp/rocm/` (ignored by `.gitignore`).
- When packaging/redistributing manually, exclude `venv/`, `training-ui/node_modules/`, `training-ui/global_config.toml`, `training-ui/jobs/`, and `.Temp/` so recipients rebuild a clean local environment via `setup_env_rocm.bat`.

---

## Verified Environments

- **AMD ROCm**: Windows 11 x86_64, AMD Radeon RX 9070 XT 16 GB (`gfx1201`), Python 3.12.13, PyTorch `2.15.0+rocm10.2.0` (`HIP 7.17.26434`), TorchVision `0.29.2+rocm10.2.0`, Triton `3.9.0`.
- **NVIDIA CUDA (Upstream)**: Windows 11, RTX 5080 + RTX 3090, Python 3.12.1, CUDA 13.1, PyTorch 2.10.
