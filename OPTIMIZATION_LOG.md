# Optimization Log

This file tracks the TP/SP and LoRA optimizations we have applied so far.
When we add more, append a new entry here and keep the commit hash up to date.

## Current Branch
- `main` (`https://github.com/Nsekri/Anima-Standalone-Trainer_Rocm`)

## Applied Optimizations

### 1. Fused QKV/KV TP-SP training path
- Commit: `0eac5a5` (`add fused qkv tp-sp lora path`)
- What changed:
  - Added internal fusion for Anima attention projections before TP sharding.
  - Packed self-attention as `qkv_proj` and cross-attention as `kv_proj`.
  - Added LoRA save/load mapping so checkpoints still use standard `q_proj/k_proj/v_proj` names.
  - Added `--no_fuse_qkv` for debugging.
  - Added the TP/SP UI toggle so the option only appears in TP/SP mode.

### 2. Shared TP/SP communication for LoRA wrappers
- Commit: `1eb9246` (`trim tp-sp diagnostics and share lora comms`)
- What changed:
  - Removed per-step TP debug work from the hot path by gating it behind `--tp_debug`.
  - Sampled expensive diagnostics instead of running them every step.
  - Changed TP-aware LoRA wrappers so they share the same transformed input/output tensors as the base TP/SP layer instead of replaying extra gather/scatter work.
  - This reduced duplicated SP communication in the column-parallel and row-parallel LoRA paths.

### 3. Packed QKV LoRA matmul fusion
- Commit: `7aded71` (`fuse packed qkv lora matmuls`)
- What changed:
  - Kept the packed LoRA parameter layout unchanged for checkpoint compatibility.
  - Replaced the three separate packed `lora_down` matmuls with one fused packed down projection.
  - Replaced the three separate packed `lora_up` matmuls with one fused batched up projection.
  - Verified the fused packed path matches the old per-part math on CPU.

### 4. Replicated-context no-input-grad fast path
- Commit: `trainer repo commit; requires local companion changes in wd_parallel`
- What changed:
  - Added a detached replicated-input TP path for column-parallel layers that consume frozen context.
  - Marks only cross-attention K/V replicated-input TP layers, and only when the text encoder is frozen.
  - Updates TP-aware LoRA wrappers to honor the same skip-input-grad flag so the base path and LoRA path stay consistent.
  - Intended to remove the backward `all_reduce` on replicated frozen conditioning branches when gradient checkpointing would otherwise force those tensors to require grad.

### 5. Async cross-attention Q-gather overlap
- Commit: `uncommitted`
- What changed:
  - Added async SP gather support in `wd_parallel` via a pending-handle helper that preserves autograd.
  - Exposed `prepare_input_async()` / `forward_from_prepared_input()` on column-parallel layers so callers can launch the gather, do independent work, then finish the projection later.
  - Taught TP-aware LoRA column wrappers to participate in the same prepared-input path, so overlap does not bypass LoRA math.
  - Added a conservative `--tp_async_overlap` trainer flag that overlaps cross-attention Q gather with local K/V projection work in the main DiT and the LLM adapter.
  - Left the default path unchanged and kept self-attention / row-parallel output reductions on the synchronous reference path for now.

### 6. Windows ROCm 10.2 & RDNA 4 (`gfx1201`) full-stack adaptation
- Commit: `bf2f49c` (`feat(rocm): adapt Anima trainer for Windows ROCm 10.2 and RDNA 4 (gfx1201)`)
- What changed:
  - Added `library/rocm_utils.py` for ROCm/RDNA 4 detection, `expandable_segments:True` allocator setup (`_accelerator_setAllocatorSettings`), Windows MSVC (`vswhere.exe`/`vcvars64.bat`) auto-injection for Inductor/Triton, self-contained `.Temp/rocm/` cache redirection, Windows `triton.autotune_pointwise=False` (reducing 28-layer cold compile from 3–5+ min to ~55 s and warm restart to ~6.8 s), and `TunableOp` tuning caps + `wildcard_fallback_enable(True)`.
  - Routed ROCm `--flash_attn` in `library/anima_models.py` to native PyTorch AOTriton Flash SDPA (`rocm_sdpa_flash`, zero-copy 4D `transpose(1, 2)`), fused `RMSNorm` via `F.rms_norm`, precomputed 3D RoPE `(cos, sin)` once per forward, replaced hot-path `einops.rearrange` with native views and `[~mask] = 0` with async `masked_fill`, upgraded `UnslothOffloadedGradientCheckpointer` to pinned async transfers, and added `--gradient_checkpointing_ratio` + Per-Block `compile_blocks()`.
  - Added graph-break-free OCP FP8 frozen backbone linear acceleration (`library/rocm_fp8.py`) using `torch._scaled_mm(..., use_fast_accum=True, bias=...)` with optional `--fp8_bwd` (`e5m2 × e4m3fn`), fully compatible with Per-Block `torch.compile`.
  - Enabled `AdamW(fused=True)` default with ROCm 8-bit/Paged optimizer fallback, pinned `DataLoader` + `non_blocking=True` transfers, and non-NVML `StepProfiler` VRAM reporting.
  - Added `setup_env_rocm.ps1/.bat`, `requirements_rocm.txt`, `tools/rocm_pretune_gemm.py`, and Web UI AMD ADL2 monitoring (`training-ui/lib/amd_gpu_stats.py`) + ROCm UI controls.

### 7. Fix AMD ADL2 power telemetry sensor ID
- Commit: `d5929b3` (`fix(ui): use official ADL_PMLOG_BOARD_POWER sensor ID (73) instead of BUS_LANES (41)`)
- What changed:
  - Corrected `ADL_PMLOG_SENSORS` power enum constants in `training-ui/lib/amd_gpu_stats.py` against AMD `adl_defines.h` (`BOARD_POWER=73`, `ASIC_POWER=23`, `GFX_POWER=30`, `SOC_POWER=17`), fixing the Web UI previously reading PCIe `BUS_LANES` (41 = 16 lanes) as a static `16W`.

### 8. Pure-BF16 lossless attention projection fusion & frozen `LLMAdapter` `no_grad`
- Commit: `9a74d92` (`perf(bf16): fuse frozen attention QKV/KV projections and skip frozen LLMAdapter backward`)
- What changed:
  - Automatically runs `MiniTrainDIT.llm_adapter` under `torch.no_grad()` when `llm_adapter` has no trainable parameters, no patched LoRA modules, and upstream `crossattn_emb.grad_fn is None` (saving ~6.6 ms/step and 6 layers of activation memory while preserving full gradients whenever trainable).
  - Added `MiniTrainDIT.fuse_frozen_attention_projections()` for pure BF16/FP16 LoRA training to fuse frozen Self-Attn `Q/K/V` (`[3D, D]`) and Cross-Attn `K/V` (`[2D, C]`) base projections into single contiguous GEMMs via view slicing (+0.00 MB net VRAM, `cos=0.999993`, LoRA grad `cos=0.999976`, unchanged `state_dict` and LoRA checkpoint keys; auto-skipped under FP8 / block swap / full finetune).
  - Updated `tools/rocm_pretune_gemm.py` to include fused QKV (`2048×6144`) and Cross-Attn KV (`1024×4096`) shapes, and fixed `training-ui/public/js/app.js` integer `1` vs `"1.0"` dropdown echo for `gradient_checkpointing_ratio`.

## Notes
- The current implementation is still compatible with existing save/load behavior.
- The log should be updated whenever we add another TP/SP, LoRA, or trainer-side optimization.
- If a change is only in the working tree and not yet committed, note it here as `uncommitted` until it is committed.
