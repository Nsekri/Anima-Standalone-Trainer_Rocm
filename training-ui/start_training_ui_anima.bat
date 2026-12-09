@echo off
chcp 65001 >nul
cd /d "%~dp0"
rem 预注入 AMD ROCm 10.2 官方推荐运行时环境变量（NVIDIA CUDA 环境自动忽略，无副作用）
if not defined HIP_FORCE_DEV_KERNARG set "HIP_FORCE_DEV_KERNARG=1"
if not defined TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL set "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1"
if not defined PYTORCH_HIP_ALLOC_CONF set "PYTORCH_HIP_ALLOC_CONF=expandable_segments:True"
if not defined SAFETENSORS_FAST_GPU set "SAFETENSORS_FAST_GPU=1"
echo Starting Anima Training UI...
call npm start
echo.
echo Application exited (check for errors above).
pause
