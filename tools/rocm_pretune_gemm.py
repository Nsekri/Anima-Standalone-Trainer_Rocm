"""Anima DiT 离线 ROCm TunableOp GEMM 预调优脚本。

在正式启动 LoRA 训练前，针对 Anima 2.9B DiT 常见分辨率分桶的 Attention / MLP / LoRA
前向与反向 GEMM 形状提前完成 hipBLASLt / rocBLAS 调优扫描，将结果持久化写入
`.Temp/rocm/tunableop/tunableop_<arch>.csv`。
后续训练开启 `--rocm_tunable_op`（及可选 `--rocm_tunable_op_offline_only`）即可零卡顿直接复用 +15% GEMM 提速。
"""

import argparse
import os
import sys
import time

# 允许从项目根或 tools/ 目录直接执行
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn.functional as F

from library.rocm_utils import get_rocm_arch, get_rocm_temp_dir, init_rocm, is_rocm


def parse_resolutions(spec: str):
    """解析逗号分隔的分辨率列表（如 '512x512,768x768,1024x1024,832x1216'）。"""
    out = []
    for item in spec.split(","):
        token = item.strip().lower()
        if not token:
            continue
        if "x" in token:
            w_s, h_s = token.split("x", 1)
            out.append((int(w_s), int(h_s)))
        else:
            side = int(token)
            out.append((side, side))
    return out


def main():
    parser = argparse.ArgumentParser(description="Anima DiT ROCm TunableOp 离线 GEMM 预调优工具")
    parser.add_argument(
        "--resolutions",
        type=str,
        default="512x512,768x768,1024x1024,832x1216,1216x832",
        help="待预扫的训练图像分辨率列表（逗号分隔，支持 WxH 或单边长）。",
    )
    parser.add_argument("--batch_sizes", type=str, default="1", help="批量大小列表（逗号分隔，如 '1,2'）。")
    parser.add_argument("--dim", type=int, default=2048, help="DiT 隐层维度（Anima 2.9B 为 2048）。")
    parser.add_argument("--mlp_ratio", type=float, default=4.0, help="MLP 扩展倍率（Anima 2.9B 为 4.0）。")
    parser.add_argument("--context_dim", type=int, default=1024, help="Cross-Attention 文本维度（默认 1024）。")
    parser.add_argument("--context_len", type=int, default=512, help="T5 文本序列长度（默认 512）。")
    parser.add_argument("--lora_rank", type=int, default=16, help="LoRA 秩（默认 16）。")
    parser.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16"], help="计算精度。")
    parser.add_argument("--max_duration_ms", type=int, default=25, help="单个算子最大调优时间上限（毫秒）。")
    parser.add_argument("--algo_count", type=int, default=32, help="hipBLASLt 候选算法扫描上限。")
    parser.add_argument("--output", type=str, default=None, help="自定义输出 CSV 路径（留空则写入默认缓存目录）。")
    args = parser.parse_args()

    if not init_rocm() or not is_rocm():
        print("[ERROR] 未检测到 AMD ROCm GPU 环境，无需运行 ROCm TunableOp 预调优。")
        sys.exit(1)

    if not hasattr(torch.cuda, "tunable"):
        print("[ERROR] 当前 PyTorch 构建不包含 torch.cuda.tunable。")
        sys.exit(1)

    arch = get_rocm_arch(0) or "rocm"
    out_csv = args.output or os.path.join(get_rocm_temp_dir("tunableop"), f"tunableop_{arch}.csv")
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    resolutions = parse_resolutions(args.resolutions)
    batch_sizes = [int(b.strip()) for b in args.batch_sizes.split(",") if b.strip()]
    dim = args.dim
    d_ff = int(dim * args.mlp_ratio)
    ctx_dim = args.context_dim
    rank = args.lora_rank

    torch.cuda.tunable.enable(True)
    torch.cuda.tunable.tuning_enable(True)
    torch.cuda.tunable.set_filename(out_csv)
    if hasattr(torch.cuda.tunable, "set_max_tuning_duration"):
        torch.cuda.tunable.set_max_tuning_duration(args.max_duration_ms)
    if hasattr(torch.cuda.tunable, "set_max_tuning_iterations"):
        torch.cuda.tunable.set_max_tuning_iterations(10)
    if hasattr(torch.cuda.tunable, "set_cublaslt_requested_algo_count"):
        torch.cuda.tunable.set_cublaslt_requested_algo_count(args.algo_count)
    if hasattr(torch.cuda.tunable, "wildcard_fallback_enable"):
        torch.cuda.tunable.wildcard_fallback_enable(True)
    if os.path.isfile(out_csv):
        torch.cuda.tunable.read_file(out_csv)
        print(f"[ROCm TunableOp] 已加载已有调优缓存进行增量扫描: {out_csv}", flush=True)

    # 收集去重后的唯一 (M, K, N) 形状（含前向与反向 dX 所需形状）
    # WanVAE 下采样 8x，PatchEmbed 空间步长 2x -> 像素每 16x16 对应 1 个 DiT Token
    token_counts = sorted({b * (w // 16) * (h // 16) for b in batch_sizes for (w, h) in resolutions})
    ctx_counts = sorted({b * args.context_len for b in batch_sizes})

    gemm_shapes = []
    for m in token_counts:
        gemm_shapes.extend([
            (f"Attn Out/Q   (M={m})", m, dim, dim),
            (f"Fused QKV    (M={m})", m, dim, 3 * dim),
            (f"MLP Up       (M={m})", m, dim, d_ff),
            (f"MLP Down     (M={m})", m, d_ff, dim),
            (f"LoRA Down    (M={m})", m, dim, rank),
            (f"LoRA Up      (M={m})", m, rank, dim),
            (f"LoRA MLP Up  (M={m})", m, rank, d_ff),
        ])
    for mc in ctx_counts:
        gemm_shapes.extend([
            (f"CrossAttn KV (M={mc})", mc, ctx_dim, dim),
            (f"Fused C-KV   (M={mc})", mc, ctx_dim, 2 * dim),
        ])

    print(
        f"[ROCm TunableOp] 开始离线预调优: arch={arch}, dtype={args.dtype}, "
        f"共 {len(gemm_shapes)} 组前/反向核心形状 -> {out_csv}",
        flush=True,
    )
    t_all = time.perf_counter()
    for idx, (label, m, k, n) in enumerate(gemm_shapes, 1):
        t0 = time.perf_counter()
        x = torch.randn(m, k, device="cuda", dtype=dtype, requires_grad=True)
        w = torch.randn(n, k, device="cuda", dtype=dtype, requires_grad=True)
        # 一次前向 + 一次反向自动覆盖 Y=X@W^T、dX=dY@W、dW=dY^T@X 全部三种布局
        y = F.linear(x, w)
        y.sum().backward()
        torch.cuda.synchronize()
        del x, w, y
        print(f"  [{idx:02d}/{len(gemm_shapes):02d}] {label:26s} ({m}x{k}x{n}) 完成 ({time.perf_counter() - t0:.1f}s)", flush=True)

    torch.cuda.empty_cache()
    print(f"[ROCm TunableOp] 离线预调优全部完成，总耗时 {time.perf_counter() - t_all:.1f}s，缓存已写入: {out_csv}", flush=True)


if __name__ == "__main__":
    main()
