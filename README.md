> [!IMPORTANT]
> **Supports Anima 2B (28L) & 2.9B (40L) LoRA training on Windows AMD ROCm 10.2 (RDNA 4 `gfx1201`) and NVIDIA CUDA (Windows & Linux).**

# Anima Standalone Trainer (ROCm Edition)

A lightweight, self-contained trainer for circlestone-labs' Anima model, adapted for **Windows AMD ROCm 10.2 / RDNA 4 (RX 9070 / RX 9070 XT)** while staying 100% compatible with NVIDIA CUDA.

Forked from [gazingstars123/Anima-Standalone-Trainer](https://github.com/gazingstars123/Anima-Standalone-Trainer) and built upon [sd-scripts](https://github.com/kohya-ss/sd-scripts).

<img width="2554" height="1234" alt="image" src="https://github.com/user-attachments/assets/cb5ff930-ce8c-49d6-a77a-3da393fe719d" />

## What's Added for AMD ROCm

- **Native Flash Attention**: Automatically uses PyTorch ROCm Flash SDPA (`AOTriton`) when `--flash_attn` is enabled.
- **Lossless BF16 Speedups**: Fused `RMSNorm`, precomputed 3D RoPE, fused frozen Attention QKV/KV projections, auto `no_grad` for frozen `LLMAdapter`, fused `AdamW`, and selective Gradient Checkpointing (`--gradient_checkpointing_ratio`).
- **Per-Block `torch.compile`**: Dynamic-shape per-block compilation with auto MSVC discovery and persistent cache under `.Temp/rocm/`.
- **RDNA 4 Native FP8 (`--fp8_base_unet --fp8_scaled`)**: Hardware FP8 acceleration for frozen DiT weights (optional `--fp8_bwd` for backward `dX`), saving ~45% DiT weight VRAM.
- **ROCm `TunableOp` Support**: Optional BLAS GEMM tuning with an offline pre-tuning script (`tools/rocm_pretune_gemm.py`).
- **AMD GPU Monitoring in Web UI**: Live VRAM, utilization, temperature, and board power via Windows ADL2 (zero VRAM overhead).

## Prerequisites

- **AMD ROCm (Windows)**: Windows 11 x64, recent AMD Radeon driver, Python 3.12 (or `uv`), Node.js 18+, and Visual Studio 2022 C++ Build Tools (needed only if enabling `Torch Compile`).
- **NVIDIA CUDA (Windows / Linux)**: Python 3.10+ (3.12 recommended), Node.js 18+, CUDA 12.7+.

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
Creates a local `venv` with PyTorch ROCm 10.2 (`gfx1201` by default), Triton, Python dependencies, and Web UI packages. For other AMD GPUs, set `$env:ROCM_ARCH="gfx1100"` (or your target arch) before running.

**NVIDIA CUDA:**
```powershell
# Windows
.\setup_env.bat

# Linux
./setup_env.sh
```

## Launching the UI

**Windows:**
```cmd
.\training-ui\start_training_ui_anima.bat
```

**Linux:**
```bash
./training-ui/start_linux.sh
```

Open your browser to `http://localhost:3000`.

## First Time Setup

1. Click **Global Settings** (gear icon, bottom-left).
2. Set your **DiT Model Path** (2B or 2.9B), **VAE Path**, and **TE Path** (leave **Venv Path** blank to use the local `venv`).
3. Click **Save**.

## Recommended Settings (RX 9070 XT 16 GB)

- **BF16 Quality Mode** (`768×1024`–`1024×1024`, Anima 2B): `bf16` + `AdamW` + `Flash Attention` + `Torch Compile (Per-Block)` + `GC 50%` (~8.9 GB VRAM, ~1.67 img/s).
- **High-Res (`1088×1472`+) or Anima 2.9B**: Use `GC 75%`–`100%`, or enable `FP8 Base DiT` to keep trainer VRAM under ~10 GB (Windows WDDM spills to system RAM above ~10 GB on 16 GB cards).
- **Optional `TunableOp` Pre-Tuning**: If you want to enable `ROCm TunableOp`, pre-tune your bucket resolutions offline first to avoid long pauses during step 0:
  ```powershell
  .\venv\Scripts\python.exe tools\rocm_pretune_gemm.py --resolutions 768x1024,1024x1024,1088x1472
  ```

## Multi-GPU

Tested on upstream CUDA setups (`torch 2.7+cu128` / `torch 2.10+cu130` with [PyTorch PR #175316](https://github.com/pytorch/pytorch/pull/175316) for Windows `libuv`). Multi-GPU inference and TP/SP modes remain supported.

<img width="1052" height="848" alt="image" src="https://github.com/user-attachments/assets/54192c8f-1501-4a38-b745-3b26499aca5f" />

## Update

```cmd
git pull
```

All runtime caches are kept inside `.Temp/rocm/` (gitignored).

## Tested Environments

- **AMD ROCm**: Windows 11, RX 9070 XT 16 GB (`gfx1201`), Python 3.12, PyTorch `2.15.0+rocm10.2.0`.
- **NVIDIA CUDA (Upstream)**: Windows 11, RTX 5080 + RTX 3090, Python 3.12, CUDA 13.1, PyTorch 2.10.
