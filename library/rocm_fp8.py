# RDNA 4 (gfx1201) / SM89+ 原生 OCP FP8 (float8_e4m3fn / float8_e5m2) 冻结线性层加速模块
# 专为 Anima DiT LoRA 训练设计：
# - 冻结主干大线性层以 OCP float8_e4m3fn 存储（主干显存减半）
# - 前向走无图断裂的硬件 WMMA torch._scaled_mm(..., use_fast_accum=True, bias=...)
#   可与 Per-Block torch.compile(backend="inductor", dynamic=True) 无缝融合，将动态量化多核折叠为单 Triton 核
# - 反向默认采用精确 BF16 反量化计算 dX（cos_sim≈0.9997），并支持 --fp8_bwd 启用 OCP e5m2 x e4m3fn 硬件反向加速

import logging
from typing import Iterable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from library.rocm_utils import supports_native_fp8_e4m3fn

logger = logging.getLogger(__name__)

# Anima DiT 中必须保持高精度（禁止 FP8 量化）的模块关键词
ANIMA_FP8_EXCLUDE_KEYWORDS: Tuple[str, ...] = (
    "x_embedder",
    "t_embedder",
    "t_embedding_norm",
    "final_layer",
    "llm_adapter",
    "adaln_modulation",
    "norm",
    "embed",
)

# OCP FP8 最大可表示有限值：前向 e4m3fn=448.0，反向梯度 e5m2=57344.0
_FP8_E4M3_MAX = 448.0
_FP8_E4M3_INV_MAX = 1.0 / _FP8_E4M3_MAX
_FP8_E5M2_MAX = 57344.0
_FP8_E5M2_INV_MAX = 1.0 / _FP8_E5M2_MAX


def _dequant_linear(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
) -> torch.Tensor:
    """回退路径：按张量 scale 将 FP8 权重反量化为输入计算精度后执行 F.linear。"""
    calc_dtype = x.dtype if x.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
    w_deq = w_fp8.to(calc_dtype) * w_scale.to(calc_dtype)
    b = bias.to(calc_dtype) if bias is not None and bias.dtype != calc_dtype else bias
    out = F.linear(x.to(calc_dtype), w_deq, b)
    return out if out.dtype == x.dtype else out.to(x.dtype)


class _ROCmFP8DequantFn(torch.autograd.Function):
    """非对齐形状或非硬件 FP8 设备的纯反量化 autograd 回退路径（无图断裂）。"""

    @staticmethod
    def forward(
        ctx,
        inp: torch.Tensor,
        w_fp8: torch.Tensor,
        w_scale: torch.Tensor,
        bias: Optional[torch.Tensor],
    ) -> torch.Tensor:
        ctx.save_for_backward(w_fp8, w_scale)
        return _dequant_linear(inp, w_fp8, w_scale, bias)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        w_fp8, w_scale = ctx.saved_tensors
        orig_shape = grad_out.shape
        g2d = grad_out.reshape(-1, orig_shape[-1])
        calc_dtype = g2d.dtype if g2d.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
        w_deq = w_fp8.to(calc_dtype) * w_scale.to(calc_dtype)
        dx = torch.matmul(g2d.to(calc_dtype), w_deq)
        if dx.dtype != grad_out.dtype:
            dx = dx.to(grad_out.dtype)
        return dx.reshape(*orig_shape[:-1], w_fp8.shape[1]), None, None, None


class _ROCmFP8ScaledMMFwdOnlyFn(torch.autograd.Function):
    """Inductor 友好（无 try/except、无运行时图断裂）的硬件 FP8 前向 + 精确 BF16 反向算子。

    前向：动态量化激活为 OCP float8_e4m3fn，调用 hipBLASLt/WMMA torch._scaled_mm(..., use_fast_accum=True)，
         并直接融合 bias epilogue。
    反向：仅在需要输入梯度时反量化权重执行 BF16 matmul，兼顾速度与近无损梯度精度（cos_sim≈0.9997）。
    """

    @staticmethod
    def forward(
        ctx,
        inp: torch.Tensor,
        w_fp8: torch.Tensor,
        w_scale: torch.Tensor,
        bias: Optional[torch.Tensor],
    ) -> torch.Tensor:
        ctx.save_for_backward(w_fp8, w_scale)
        orig_shape = inp.shape
        x2d = inp.reshape(-1, orig_shape[-1])
        mm_out_dtype = inp.dtype if inp.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16

        # 采用乘法倒数缩放以便 Inductor 将 abs/amax/mul/clamp/cast 折叠为单个融合 Triton 核
        sx = (x2d.abs().amax().float() * _FP8_E4M3_INV_MAX).clamp(min=1e-12)
        inv_sx = (1.0 / sx).to(x2d.dtype)
        xq = (x2d * inv_sx).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)

        # w_fp8 为 [out, in] 行优先，.t() 后为 [in, out] 列优先，直接满足 _scaled_mm 内存布局要求
        bias_arg = bias.to(mm_out_dtype) if (bias is not None and bias.dtype != mm_out_dtype) else bias
        out = torch._scaled_mm(
            xq,
            w_fp8.t(),
            scale_a=sx,
            scale_b=w_scale,
            bias=bias_arg,
            out_dtype=mm_out_dtype,
            use_fast_accum=True,
        )
        if out.dtype != inp.dtype:
            out = out.to(inp.dtype)
        return out.reshape(*orig_shape[:-1], w_fp8.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        w_fp8, w_scale = ctx.saved_tensors
        orig_shape = grad_out.shape
        g2d = grad_out.reshape(-1, orig_shape[-1])
        calc_dtype = g2d.dtype if g2d.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
        w_deq = w_fp8.to(calc_dtype) * w_scale.to(calc_dtype)
        dx = torch.matmul(g2d.to(calc_dtype), w_deq)
        if dx.dtype != grad_out.dtype:
            dx = dx.to(grad_out.dtype)
        return dx.reshape(*orig_shape[:-1], w_fp8.shape[1]), None, None, None


class _ROCmFP8ScaledMMDualFn(torch.autograd.Function):
    """Inductor 友好的双向硬件 FP8 算子（前向 e4m3fn x e4m3fn，反向 dX 走 e5m2 x e4m3fn）。

    反向使用宽动态范围的 OCP float8_e5m2 量化梯度 dY，并在显存内按需轻量转置 8-bit 权重，
    不额外占用持久化权重显存，配合 Per-Block torch.compile 在 RX 9070 XT 上较 BF16+compile 提速约 1.22x。
    """

    @staticmethod
    def forward(
        ctx,
        inp: torch.Tensor,
        w_fp8: torch.Tensor,
        w_scale: torch.Tensor,
        bias: Optional[torch.Tensor],
    ) -> torch.Tensor:
        ctx.save_for_backward(w_fp8, w_scale)
        orig_shape = inp.shape
        x2d = inp.reshape(-1, orig_shape[-1])
        mm_out_dtype = inp.dtype if inp.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16

        sx = (x2d.abs().amax().float() * _FP8_E4M3_INV_MAX).clamp(min=1e-12)
        inv_sx = (1.0 / sx).to(x2d.dtype)
        xq = (x2d * inv_sx).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)

        bias_arg = bias.to(mm_out_dtype) if (bias is not None and bias.dtype != mm_out_dtype) else bias
        out = torch._scaled_mm(
            xq,
            w_fp8.t(),
            scale_a=sx,
            scale_b=w_scale,
            bias=bias_arg,
            out_dtype=mm_out_dtype,
            use_fast_accum=True,
        )
        if out.dtype != inp.dtype:
            out = out.to(inp.dtype)
        return out.reshape(*orig_shape[:-1], w_fp8.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        w_fp8, w_scale = ctx.saved_tensors
        orig_shape = grad_out.shape
        g2d = grad_out.reshape(-1, orig_shape[-1])
        mm_out_dtype = g2d.dtype if g2d.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16

        s_dy = (g2d.abs().amax().float() * _FP8_E5M2_INV_MAX).clamp(min=1e-12)
        inv_s_dy = (1.0 / s_dy).to(g2d.dtype)
        dy_q = (g2d * inv_s_dy).clamp(-_FP8_E5M2_MAX, _FP8_E5M2_MAX).to(torch.float8_e5m2)

        # w_fp8 为 [out, in] 行优先，通过 8-bit 轻量转置构造 [out, in] 列优先视图满足 _scaled_mm 约束
        w_col = w_fp8.t().contiguous().t()
        dx = torch._scaled_mm(
            dy_q,
            w_col,
            scale_a=s_dy,
            scale_b=w_scale,
            out_dtype=mm_out_dtype,
            use_fast_accum=True,
        )
        if dx.dtype != grad_out.dtype:
            dx = dx.to(grad_out.dtype)
        return dx.reshape(*orig_shape[:-1], w_fp8.shape[1]), None, None, None


# 向后兼容别名，避免外部测试脚本直接引用旧类名时报错
_ROCmFP8FrozenLinearFn = _ROCmFP8ScaledMMFwdOnlyFn


def _rocm_fp8_linear_forward(self: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    """绑定到被量化 nn.Linear 实例上的前向方法，LoRA 封装将自动包覆此方法。"""
    use_scaled = bool(getattr(self, "_use_rocm_scaled_mm", False))
    if use_scaled and x.is_cuda:
        in_features = x.shape[-1]
        m_rows = x.numel() // in_features if in_features > 0 else 0
        # 仅当行数为非零且 16 对齐时走硬件 _scaled_mm（维度已在量化阶段保证 16 对齐）
        if m_rows > 0 and (m_rows % 16 == 0):
            if getattr(self, "_use_rocm_fp8_bwd", False):
                return _ROCmFP8ScaledMMDualFn.apply(x, self.weight, self.fp8_scale, self.bias)
            return _ROCmFP8ScaledMMFwdOnlyFn.apply(x, self.weight, self.fp8_scale, self.bias)
    return _ROCmFP8DequantFn.apply(x, self.weight, self.fp8_scale, self.bias)


def apply_anima_fp8_scaled(
    model: nn.Module,
    compute_dtype: torch.dtype = torch.bfloat16,
    use_scaled_mm: Optional[bool] = None,
    use_fp8_bwd: bool = False,
    min_features: int = 1024,
    exclude_keywords: Optional[Iterable[str]] = None,
) -> int:
    """对 Anima DiT 冻结主干的大线性层应用按张量缩放的 OCP FP8 (float8_e4m3fn) 量化。

    必须在 network.apply_to(...) 之前调用，从而让 LoRAModule 包装 FP8 加速后的 org_forward，
    且 LoRA 自身的 lora_down / lora_up 仍保持完整 BF16/FP32 精度。

    Args:
        model: Anima MiniTrainDIT 模型实例。
        compute_dtype: 非量化层与高精度层保留的数据类型（默认 bfloat16）。
        use_scaled_mm: 是否启用硬件 torch._scaled_mm；为 None 时自动按硬件能力探测。
        use_fp8_bwd: 是否同时对反向输入梯度 dX 启用 OCP float8_e5m2 硬件 _scaled_mm（默认关闭，
                     开启后配合 Per-Block torch.compile 可进一步提速）。
        min_features: 仅量化输入与输出维度均 >= min_features 的大线性层。
        exclude_keywords: 额外需要跳过量化的模块名子串。

    Returns:
        成功量化为 FP8 的 Linear 层数量。
    """
    if not hasattr(torch, "float8_e4m3fn"):
        raise RuntimeError("当前 PyTorch 版本不支持 torch.float8_e4m3fn，无法启用 FP8 主干量化。")

    if use_scaled_mm is None:
        use_scaled_mm = supports_native_fp8_e4m3fn()
    elif use_scaled_mm and not supports_native_fp8_e4m3fn():
        logger.warning("[ROCm FP8] 当前设备不支持原生 OCP FP8 _scaled_mm，将自动回退为带缩放反量化路径。")
        use_scaled_mm = False

    if use_fp8_bwd and (not use_scaled_mm or not hasattr(torch, "float8_e5m2")):
        logger.warning("[ROCm FP8] 当前环境不支持双向 FP8 (e5m2) _scaled_mm，反向将保持 BF16 反量化路径。")
        use_fp8_bwd = False

    excludes = tuple(exclude_keywords) if exclude_keywords is not None else ANIMA_FP8_EXCLUDE_KEYWORDS
    quantized_layers = 0
    saved_bytes = 0

    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if any(kw in name for kw in excludes):
            continue
        weight = module.weight
        if weight is None or weight.ndim != 2:
            continue
        out_f, in_f = weight.shape
        if out_f < min_features or in_f < min_features:
            continue
        if (out_f % 16 != 0) or (in_f % 16 != 0):
            continue

        orig_bytes = weight.numel() * weight.element_size()
        with torch.no_grad():
            w_fp32 = weight.data.float()
            scale = (w_fp32.abs().amax() / _FP8_E4M3_MAX).clamp(min=1e-12)
            w_fp8 = (w_fp32 / scale).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
            module.weight.data = w_fp8
            module.weight.requires_grad_(False)
            if module.bias is not None:
                module.bias.data = module.bias.data.to(compute_dtype)
                module.bias.requires_grad_(False)
            # 注册 float32 缩放因子为 buffer，随模型 .to(device) 自动迁移设备，但需保持 float32 精度
            module.register_buffer("fp8_scale", scale.to(device=w_fp8.device, dtype=torch.float32))
            module._use_rocm_scaled_mm = bool(use_scaled_mm)
            module._use_rocm_fp8_bwd = bool(use_fp8_bwd)
            module.forward = _rocm_fp8_linear_forward.__get__(module, nn.Linear)

        saved_bytes += max(0, orig_bytes - w_fp8.numel() * w_fp8.element_size())
        quantized_layers += 1

    # 覆盖 _apply 拦截纯 dtype 转换，防止后续 model.to(dtype=...) 误把 fp8_scale 或 FP8 权重刷坏
    _protect_fp8_buffers_on_cast(model)
    model._anima_fp8_applied = True
    model._anima_fp8_scaled_mm = bool(use_scaled_mm)
    model._anima_fp8_bwd = bool(use_fp8_bwd)

    saved_mb = saved_bytes / (1024 ** 2)
    if use_scaled_mm and use_fp8_bwd:
        mode_str = "RDNA4/SM89+ 双向硬件 _scaled_mm (Fwd e4m3fn + Bwd e5m2, use_fast_accum)"
    elif use_scaled_mm:
        mode_str = "RDNA4/SM89+ 硬件 _scaled_mm (Fwd e4m3fn + use_fast_accum, Bwd BF16)"
    else:
        mode_str = "带缩放反量化"
    logger.info(
        f"[ROCm FP8] 已对 Anima DiT {quantized_layers} 个冻结大线性层启用 OCP FP8 ({mode_str})，"
        f"预计节省主干显存约 {saved_mb:.1f} MB。"
    )
    return quantized_layers


def _protect_fp8_buffers_on_cast(model: nn.Module) -> None:
    """为已量化线性层覆盖 _apply，防止父模型 .to(device/dtype) 破坏 FP8 权重与 float32 scale。"""
    for module in model.modules():
        if hasattr(module, "fp8_scale") and not getattr(module, "_fp8_apply_protected", False):
            def _safe_apply(self_mod, fn, recurse=True):
                # 用零元素探测张量判断本次 _apply 是否发生设备迁移，避免改变 FP8 与 fp32 scale 的数据类型
                probe = torch.empty(0, device=self_mod.weight.device, dtype=torch.float32)
                target_device = fn(probe).device
                if self_mod.weight.device != target_device:
                    self_mod.weight.data = self_mod.weight.data.to(device=target_device)
                if self_mod.fp8_scale.device != target_device or self_mod.fp8_scale.dtype != torch.float32:
                    self_mod.fp8_scale.data = self_mod.fp8_scale.data.to(
                        device=target_device, dtype=torch.float32
                    )
                if self_mod.bias is not None:
                    self_mod.bias.data = fn(self_mod.bias.data)
                return self_mod

            module._apply = _safe_apply.__get__(module, type(module))
            module._fp8_apply_protected = True
