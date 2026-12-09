# AMD ROCm 10.2 / RDNA 4 (gfx1201) 运行时检测与加速配置工具

import logging
import os
import shutil
import subprocess
from typing import Dict, Optional

import torch

logger = logging.getLogger(__name__)

_ROCM_INITIALIZED = False
_ROCM_SUMMARY_LOGGED = False


def is_rocm() -> bool:
    """判断当前 PyTorch 运行环境是否为 AMD ROCm/HIP 后端。"""
    try:
        return bool(torch.cuda.is_available() and getattr(torch.version, "hip", None) is not None)
    except Exception:
        return False


def get_rocm_arch(device_index: int = 0) -> str:
    """获取指定 AMD GPU 的基础架构名（如 gfx1201），自动剥离特性后缀。"""
    if not is_rocm():
        return ""
    try:
        props = torch.cuda.get_device_properties(device_index)
        raw_arch = getattr(props, "gcnArchName", "") or ""
        # 剥离类似 gfx1201:sramecc+:xnack- 的后缀，仅保留主架构标识
        return raw_arch.split(":")[0].strip()
    except Exception:
        return ""


def is_rdna4(device_index: int = 0) -> bool:
    """判断指定显卡是否为 AMD RDNA 4 架构（gfx12xx，例如 RX 9070 / 9070 XT）。"""
    return get_rocm_arch(device_index).startswith("gfx12")


def supports_native_fp8_e4m3fn(device_index: int = 0) -> bool:
    """检测当前 GPU 是否支持原生 OCP float8_e4m3fn 与 torch._scaled_mm 硬件加速。"""
    if not torch.cuda.is_available():
        return False
    if not hasattr(torch, "float8_e4m3fn") or not hasattr(torch, "_scaled_mm"):
        return False
    if is_rocm():
        # RDNA 4 (gfx12xx) 原生支持 OCP E4M3FN WMMA；CDNA3 (gfx942) 使用 fnuz，此处精准匹配 gfx12xx / gfx950
        arch = get_rocm_arch(device_index)
        return arch.startswith("gfx12") or arch.startswith("gfx95")
    # NVIDIA 端保留 SM 8.9+（Ada / Hopper / Blackwell）支持
    try:
        major, minor = torch.cuda.get_device_capability(device_index)
        return (major, minor) >= (8, 9)
    except Exception:
        return False


def get_rocm_device_info(device_index: int = 0) -> Dict[str, object]:
    """收集当前 ROCm GPU 的硬件与能力摘要信息，便于启动日志输出。"""
    info: Dict[str, object] = {
        "is_rocm": is_rocm(),
        "torch_version": torch.__version__,
        "hip_version": getattr(torch.version, "hip", None),
        "device_name": "",
        "arch": "",
        "vram_gb": 0.0,
        "bf16": False,
        "fp8_e4m3fn_wmma": False,
    }
    if not info["is_rocm"]:
        return info
    try:
        props = torch.cuda.get_device_properties(device_index)
        info["device_name"] = props.name
        info["arch"] = get_rocm_arch(device_index)
        info["vram_gb"] = round(props.total_memory / (1024 ** 3), 2)
        info["bf16"] = bool(torch.cuda.is_bf16_supported())
        info["fp8_e4m3fn_wmma"] = supports_native_fp8_e4m3fn(device_index)
    except Exception:
        pass
    return info


def get_rocm_temp_dir(subdir: str = "") -> str:
    """获取 ROCm 运行时缓存目录，始终保存在训练器本体目录 Anima-Standalone-Trainer/.Temp/rocm/ 下。"""
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    base_dir = os.path.join(repo_root, ".Temp", "rocm")
    target = os.path.join(base_dir, subdir) if subdir else base_dir
    os.makedirs(target, exist_ok=True)
    return target


def ensure_windows_msvc_env() -> bool:
    """在 Windows 下为 torch.compile (Inductor) 与 triton-windows 自动探测并注入 MSVC (cl.exe) 环境。

    若当前进程 PATH 中尚未包含 cl.exe，则通过 vswhere.exe 定位 Visual Studio 的 vcvars64.bat，
    在当前进程内临时注入 PATH / INCLUDE / LIB 等编译变量，无需手动打开 VS 开发者命令行。
    """
    if os.name != "nt":
        return True
    if shutil.which("cl"):
        return True

    pf86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    vswhere = os.path.join(pf86, "Microsoft Visual Studio", "Installer", "vswhere.exe")
    if not os.path.isfile(vswhere):
        return False

    try:
        vs_path = subprocess.check_output(
            [
                vswhere,
                "-latest",
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property",
                "installationPath",
            ],
            text=True,
            encoding="utf-8",
            errors="ignore",
            timeout=10,
        ).strip()
        if not vs_path:
            return False
        vcvars = os.path.join(vs_path, "VC", "Auxiliary", "Build", "vcvars64.bat")
        if not os.path.isfile(vcvars):
            return False

        # 一次性捕获 vcvars64.bat 导出的环境变量并合并回当前进程
        out = subprocess.check_output(
            f'cmd /c ""{vcvars}" >nul 2>&1 && set"',
            shell=True,
            text=True,
            encoding="utf-8",
            errors="ignore",
            timeout=30,
        )
        # 仅合并编译必需的环境变量，不覆盖用户的代理或 Python 虚拟环境路径
        keep_keys = {
            "INCLUDE",
            "LIB",
            "LIBPATH",
            "VCTOOLSINSTALLDIR",
            "WINDOWSSDKDIR",
            "WINDOWSSDKVERSION",
            "UCRTVERSION",
            "UNIVERSALCRTSDKDIR",
        }
        for line in out.splitlines():
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            ku = k.upper()
            if ku == "PATH":
                # 将 MSVC 路径追加到现有 PATH 尾部，避免覆盖 venv/Scripts 的 python 优先级
                existing_path = os.environ.get("PATH", "")
                extra_parts = [p for p in v.split(";") if p and p.lower() not in existing_path.lower()]
                if extra_parts:
                    os.environ["PATH"] = existing_path + ";" + ";".join(extra_parts)
            elif ku in keep_keys:
                os.environ[k] = v

        ok = shutil.which("cl") is not None
        if ok:
            logger.info(f"[ROCm] 已自动注入 MSVC 编译环境用于 Inductor/Triton: {shutil.which('cl')}")
        return ok
    except Exception as e:
        logger.warning(f"[ROCm] 自动探测 MSVC 编译环境失败: {e}")
        return False


def _log_rocm_summary_once() -> None:
    """在 logging 初始化完成后输出一次 ROCm 设备与加速能力摘要。"""
    global _ROCM_SUMMARY_LOGGED
    if _ROCM_SUMMARY_LOGGED or not is_rocm():
        return
    # 仅在根日志器已配置 handler 时打印，避免 import 早期被丢弃
    root_logger = logging.getLogger()
    if not root_logger.handlers and not logger.handlers:
        return
    info = get_rocm_device_info(0)
    logger.info(
        f"[ROCm] 检测到 AMD GPU: {info['device_name']} ({info['arch']}), "
        f"VRAM={info['vram_gb']} GB, PyTorch={info['torch_version']}, HIP={info['hip_version']}, "
        f"BF16={info['bf16']}, NativeFP8={info['fp8_e4m3fn_wmma']}"
    )
    _ROCM_SUMMARY_LOGGED = True


def init_rocm() -> bool:
    """初始化 AMD ROCm 运行时加速配置（幂等，非 ROCm 环境自动空操作）。"""
    global _ROCM_INITIALIZED
    if _ROCM_INITIALIZED:
        _log_rocm_summary_once()
        return is_rocm()

    if not is_rocm():
        _ROCM_INITIALIZED = True
        return False

    # 1. 启用可扩展分段显存分配器，减少动态分桶训练时的显存碎片化 OOM
    #    同步设置环境变量并直接调用 PyTorch 底层 Allocator API，确保 CLI 直接运行时也能即时生效
    if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ and "PYTORCH_HIP_ALLOC_CONF" not in os.environ:
        os.environ["PYTORCH_HIP_ALLOC_CONF"] = "expandable_segments:True"
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    try:
        alloc_conf = os.environ.get("PYTORCH_HIP_ALLOC_CONF") or os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
        if alloc_conf and hasattr(torch, "_C") and hasattr(torch._C, "_accelerator_setAllocatorSettings"):
            torch._C._accelerator_setAllocatorSettings(alloc_conf)
    except Exception as e:
        logger.debug(f"通过底层 API 设置 ROCm Allocator 参数时出现非致命异常: {e}")

    # 2. 注入 AMD ROCm 官方推荐运行时加速环境变量（不覆盖用户手动配置）
    #    - TRITON_DEFAULT_FP_FUSION=1: 兼容 Triton 3.9+ 并消除启动告警
    #    - TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1: 解锁 AOTriton 融合注意力新核（实测 Self/Cross-Attn 再降约 2.5%）
    #    - HIP_FORCE_DEV_KERNARG=1: 内核参数直存显存降低派发延迟（供子进程继承；主进程由启动脚本预注入）
    #    - SAFETENSORS_FAST_GPU=1: 加速大模型 safetensors 权重直载 GPU
    os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
    os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
    os.environ.setdefault("HIP_FORCE_DEV_KERNARG", "1")
    os.environ.setdefault("SAFETENSORS_FAST_GPU", "1")
    # 提前将 Inductor / Triton 缓存定向至 .Temp，避免 accelerate 提前导入 inductor 将缓存写进系统 %TEMP%
    _ensure_rocm_compile_cache_dirs(log=False)

    # 3. 显式确保 PyTorch 原生 ROCm SDPA (AOTriton/CK Flash & MemEfficient) 开启
    try:
        if hasattr(torch.backends.cuda, "enable_flash_sdp"):
            torch.backends.cuda.enable_flash_sdp(True)
        if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
            torch.backends.cuda.enable_mem_efficient_sdp(True)
        if hasattr(torch.backends.cuda, "enable_math_sdp"):
            torch.backends.cuda.enable_math_sdp(True)
    except Exception as e:
        logger.debug(f"设置 ROCm SDPA 后端开关时出现非致命异常: {e}")

    # 4. 设置浮点矩阵乘精度偏好（高吞吐且保持精度）
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    _ROCM_INITIALIZED = True
    _log_rocm_summary_once()
    return True


def _ensure_rocm_compile_cache_dirs(log: bool = False) -> str:
    """将 TorchInductor 与 Triton 编译缓存统一重定向至训练器本体 .Temp/rocm/ 目录。

    PyTorch/accelerate 提前导入 inductor 时可能已把系统 %TEMP%/torchinductor_* 写入
    TORCHINDUCTOR_CACHE_DIR，此处识别并安全覆写为训练器本体 .Temp 持久化目录。
    """
    inductor_dir = get_rocm_temp_dir("inductor_cache")
    triton_dir = get_rocm_temp_dir("triton_cache")

    cur_inductor = os.environ.get("TORCHINDUCTOR_CACHE_DIR", "")
    sys_temp = os.path.abspath(os.environ.get("TEMP") or os.environ.get("TMP") or "")
    is_default_sys_temp = bool(
        cur_inductor
        and (
            "torchinductor_" in os.path.basename(cur_inductor).lower()
            or (sys_temp and os.path.abspath(cur_inductor).lower().startswith(sys_temp.lower()))
        )
    )
    if (not cur_inductor) or is_default_sys_temp:
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = inductor_dir
    if not os.environ.get("TRITON_CACHE_DIR"):
        os.environ["TRITON_CACHE_DIR"] = triton_dir

    if log:
        logger.info(f"[ROCm] Inductor FX 图持久化缓存目录: {os.environ['TORCHINDUCTOR_CACHE_DIR']}")
    return os.environ["TORCHINDUCTOR_CACHE_DIR"]


def configure_rocm_inductor_options() -> None:
    """应用经 Windows ROCm 10.2 实机验证的 TorchInductor 优化选项。

    Windows WDDM 下 triton.autotune_pointwise=True 会把每个小融合核重复编译 5 遍且
    hipEventElapsedTime 对小核存在计时抖动，导致首步 0/3000 静默卡顿 3~5 分钟。
    关闭后首步 28 层冷编译由 3~5 分钟直降至约 55 秒，热重启仅约 8 秒，稳态速度不变。
    """
    if not is_rocm():
        return
    try:
        import torch._inductor.config as inductor_cfg
        if os.name == "nt":
            inductor_cfg.triton.autotune_pointwise = False
        inductor_cfg.fx_graph_cache = True
    except Exception as e:
        logger.debug(f"配置 ROCm Inductor 选项时出现非致命异常: {e}")


def configure_rocm_runtime(args: Optional[object] = None) -> None:
    """根据训练命令行参数配置 Inductor 持久化缓存与可选 ROCm TunableOp。"""
    if not is_rocm():
        return

    init_rocm()
    if args is None:
        return

    # 1. 开启 torch.compile / compile_blocks 时，自动启用 FX 图持久化缓存并补齐 Windows MSVC 环境
    if getattr(args, "torch_compile", False) or getattr(args, "compile_blocks", False):
        ensure_windows_msvc_env()
        os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
        _ensure_rocm_compile_cache_dirs(log=True)
        configure_rocm_inductor_options()

    # 2. 可选启用 PyTorch ROCm TunableOp GEMM 自动调优，并持久化 CSV 复用结果
    #    支持单形状时间/候选数上限与通配符回退，防止多分辨率分桶训练在首次遇新形状时长时间卡顿
    if getattr(args, "rocm_tunable_op", False) and hasattr(torch.cuda, "tunable"):
        arch = get_rocm_arch(0) or "rocm"
        tunable_file = getattr(args, "rocm_tunable_op_file", None)
        if not tunable_file:
            tunable_dir = get_rocm_temp_dir("tunableop")
            tunable_file = os.path.join(tunable_dir, f"tunableop_{arch}.csv")
        else:
            parent = os.path.dirname(os.path.abspath(tunable_file))
            if parent:
                os.makedirs(parent, exist_ok=True)
        try:
            max_dur_ms = int(getattr(args, "rocm_tunable_op_max_duration", 25) or 25)
            offline_only = bool(getattr(args, "rocm_tunable_op_offline_only", False))
            torch.cuda.tunable.enable(True)
            torch.cuda.tunable.set_filename(tunable_file)
            if hasattr(torch.cuda.tunable, "set_max_tuning_duration"):
                torch.cuda.tunable.set_max_tuning_duration(max_dur_ms)
            if hasattr(torch.cuda.tunable, "set_max_tuning_iterations"):
                torch.cuda.tunable.set_max_tuning_iterations(10)
            if hasattr(torch.cuda.tunable, "set_cublaslt_requested_algo_count"):
                torch.cuda.tunable.set_cublaslt_requested_algo_count(32)
            if hasattr(torch.cuda.tunable, "wildcard_fallback_enable"):
                torch.cuda.tunable.wildcard_fallback_enable(True)

            has_cache = os.path.isfile(tunable_file)
            if has_cache:
                torch.cuda.tunable.read_file(tunable_file)

            if offline_only and has_cache:
                torch.cuda.tunable.tuning_enable(False)
                logger.info(f"[ROCm] 已以只读离线缓存模式加载 TunableOp（零在线等待）: {tunable_file}")
            else:
                torch.cuda.tunable.tuning_enable(True)
                if has_cache:
                    logger.info(
                        f"[ROCm] 已加载 TunableOp 调优缓存（增量上限={max_dur_ms}ms，已开启通配符回退）: {tunable_file}"
                    )
                else:
                    logger.info(
                        f"[ROCm] 已启用 TunableOp 在线 GEMM 调优（单核上限={max_dur_ms}ms，支持通配符回退，缓存至 {tunable_file}；"
                        f"亦可用 tools/rocm_pretune_gemm.py 提前离线预扫）"
                    )
        except Exception as e:
            logger.warning(f"[ROCm] 启用 TunableOp 失败，将回退默认 BLAS 路径: {e}")
