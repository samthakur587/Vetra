#!/usr/bin/env python3
"""Offline MSE-optimal symmetric INT4 (g32, NEON 4x32 packed) and INT8 (g32) quantizer for .llmpk v2.

Matches exact C++ layouts in `src/ops/quant_types.h`:
- `Q4Block4x32` (DType.INT4_G32, weight_layout_version=2):
    Shape [out_dim, in_dim] (in_dim % 32 == 0) -> [ceil(out_dim/4), in_dim/32] blocks of 72 bytes:
      uint16 scales[4]  (IEEE-754 fp16)
      uint8  qs[4][16]  (low nibble = q[0..15] + 8, high nibble = q[16..31] + 8)
- `Q8Block1x32` (DType.INT8, weight_layout_version=2):
    Shape [out_dim, in_dim] (in_dim % 32 == 0) -> [out_dim, in_dim/32] blocks of 34 bytes:
      uint16 scale      (IEEE-754 fp16)
      int8   qs[32]

Quantization profiles (`--profile`):
- `q4_0` : MSE-optimal INT4_G32 on all transformer linears; INT8 embeddings/head (smallest/fastest).
- `q4_m` : Balanced mixed precision (INT8 on ffn.down, attn.v, first/last layer; INT4_G32 elsewhere).
- `q4_hq`: High-quality mixed precision (<= 3% PPL delta even on sub-1B models; INT8 on attn.*,
           ffn.down, ffn.gate, embeddings; INT4_G32 on ffn.up).
- `q8_0` : Full INT8_G32 (~0% PPL delta vs FP16, ~1.9x smaller).
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Tuple

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tools.llmpk_format import DType, TensorRecord, inspect_llmpk, write_llmpk

GROUP_SIZE = 32


def quantize_int4_g32_packed(w_fp32: np.ndarray, mse_opt: bool = True) -> bytes:
    """Quantize a 2D [out_dim, in_dim] float32 array to packed Q4Block4x32 bytes."""
    if w_fp32.ndim != 2:
        raise ValueError(f"INT4_G32 expects 2D tensor, got shape {w_fp32.shape}")
    out_dim, in_dim = w_fp32.shape
    if in_dim % GROUP_SIZE != 0:
        raise ValueError(f"in_dim={in_dim} must be divisible by {GROUP_SIZE}")

    pad_rows = (4 - (out_dim % 4)) % 4
    if pad_rows:
        w_padded = np.pad(w_fp32, ((0, pad_rows), (0, 0)), mode="constant", constant_values=0.0)
    else:
        w_padded = w_fp32

    row_blocks = w_padded.shape[0] // 4
    n_groups = in_dim // GROUP_SIZE

    # Reshape to [row_blocks, 4, n_groups, 32] -> transpose to [row_blocks, n_groups, 4, 32]
    w_blk = w_padded.reshape(row_blocks, 4, n_groups, GROUP_SIZE).transpose(0, 2, 1, 3).astype(
        np.float32, copy=False
    )

    max_abs = np.max(np.abs(w_blk), axis=-1)  # [row_blocks, n_groups, 4]
    if mse_opt:
        best_err = np.full(max_abs.shape, np.inf, dtype=np.float32)
        best_scale = np.zeros_like(max_abs)
        for mult in (0.72, 0.78, 0.84, 0.90, 0.95, 1.00):
            s0 = max_abs * (mult / 7.5)
            inv = np.where(s0 > 0.0, 1.0 / s0, 0.0)[..., np.newaxis]
            q_cand = np.clip(np.rint(w_blk * inv), -8.0, 7.0)
            qq = np.sum(q_cand * q_cand, axis=-1)
            wq = np.sum(w_blk * q_cand, axis=-1)
            s_opt = np.maximum(np.where(qq > 0.0, wq / qq, 0.0), 0.0).astype(np.float16).astype(
                np.float32
            )
            err = np.sum((w_blk - q_cand * s_opt[..., np.newaxis]) ** 2, axis=-1)
            better = err < best_err
            best_err = np.where(better, err, best_err)
            best_scale = np.where(better, s_opt, best_scale)
        scales_f16 = best_scale.astype(np.float16)
    else:
        scales_f16 = (max_abs / 7.0).astype(np.float16)

    scales_f32 = scales_f16.astype(np.float32)
    inv_scales = np.where(scales_f32 > 0.0, 1.0 / scales_f32, 0.0)[..., np.newaxis]
    q = np.clip(np.rint(w_blk * inv_scales), -8.0, 7.0).astype(np.int16)
    u = (q + 8).astype(np.uint8)  # 0..15

    # Low nibble = elements 0..15, high nibble = elements 16..31
    packed_qs = (u[..., :16] & 0x0F) | ((u[..., 16:] & 0x0F) << 4)  # [row_blocks, n_groups, 4, 16]

    scales_u8 = np.ascontiguousarray(scales_f16, dtype="<f2").view(np.uint8).reshape(row_blocks, n_groups, 8)
    qs_u8 = np.ascontiguousarray(packed_qs, dtype=np.uint8).reshape(row_blocks, n_groups, 64)
    blocks = np.concatenate([scales_u8, qs_u8], axis=-1)  # [row_blocks, n_groups, 72]
    return np.ascontiguousarray(blocks).tobytes()


def quantize_int8_g32(w_fp32: np.ndarray) -> bytes:
    """Quantize a 2D [out_dim, in_dim] float32 array to packed Q8Block1x32 bytes."""
    if w_fp32.ndim != 2:
        raise ValueError(f"INT8_G32 expects 2D tensor, got shape {w_fp32.shape}")
    out_dim, in_dim = w_fp32.shape
    if in_dim % GROUP_SIZE != 0:
        raise ValueError(f"in_dim={in_dim} must be divisible by {GROUP_SIZE}")

    n_groups = in_dim // GROUP_SIZE
    w_blk = w_fp32.reshape(out_dim, n_groups, GROUP_SIZE)
    max_abs = np.max(np.abs(w_blk), axis=-1)  # [out_dim, n_groups]
    scales_f16 = (max_abs / 127.0).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)

    inv_scales = np.where(scales_f32 > 0.0, 1.0 / scales_f32, 0.0)[..., np.newaxis]
    q = np.clip(np.rint(w_blk * inv_scales), -127.0, 127.0).astype(np.int8)

    scales_u8 = np.ascontiguousarray(scales_f16, dtype="<f2").view(np.uint8).reshape(out_dim, n_groups, 2)
    qs_u8 = np.ascontiguousarray(q, dtype=np.int8).view(np.uint8).reshape(out_dim, n_groups, 32)
    blocks = np.concatenate([scales_u8, qs_u8], axis=-1)  # [out_dim, n_groups, 34]
    return np.ascontiguousarray(blocks).tobytes()


def _decode_raw_tensor(raw: bytes, dtype: DType, shape: Tuple[int, ...]) -> np.ndarray:
    if dtype == DType.FP32:
        return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
    if dtype == DType.FP16:
        return np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)
    if dtype == DType.BF16:
        u16 = np.frombuffer(raw, dtype="<u2").reshape(shape)
        u32 = u16.astype(np.uint32) << 16
        return u32.view(np.float32).copy()
    raise ValueError(f"Cannot re-quantize already quantized dtype {dtype}")


def _resolve_tensor_target(
    name: str,
    n_layers: int,
    profile: str,
    linear_dtype: str,
    emb_dtype: str,
) -> str:
    if name in ("tok_emb.weight", "lm_head.weight"):
        return emb_dtype
    if profile == "q8_0":
        return "int8"
    if profile == "q4_m":
        last_prefix = f"layers.{max(0, n_layers - 1)}."
        if ("ffn.down" in name) or ("attn.v" in name) or name.startswith("layers.0.") or name.startswith(last_prefix):
            return "int8"
        return "int4_g32"
    if profile == "q4_hq":
        if (".attn." in name) or ("ffn.down" in name) or ("ffn.gate" in name):
            return "int8"
        return "int4_g32"
    return linear_dtype


def quantize_llmpk_file(
    input_path: str,
    output_path: str,
    linear_dtype: str = "int4_g32",
    emb_dtype: str = "int8",
    profile: str = "q4_0",
) -> dict:
    """Re-quantize an existing FP16/FP32/BF16 .llmpk v1 file into a packed .llmpk v2 file."""
    meta, tensors = inspect_llmpk(input_path)
    n_layers = int(meta.get("arch_spec", {}).get("n_layers", 0))
    records = []

    with open(input_path, "rb") as f:
        for name in sorted(tensors.keys()):
            info = tensors[name]
            f.seek(info["offset"])
            raw = f.read(info["size"])
            shape = info["shape"]
            dtype = info["dtype"]

            is_norm_or_bias = ("norm" in name) or name.endswith(".bias")
            if is_norm_or_bias or len(shape) != 2:
                records.append(TensorRecord(name=name, dtype=dtype, shape=shape, data=raw))
                continue

            arr = _decode_raw_tensor(raw, dtype, shape)
            target = _resolve_tensor_target(name, n_layers, profile, linear_dtype, emb_dtype)
            if target == "int4_g32":
                payload = quantize_int4_g32_packed(arr, mse_opt=True)
                records.append(TensorRecord(name=name, dtype=DType.INT4_G32, shape=shape, data=payload))
            elif target == "int8":
                payload = quantize_int8_g32(arr)
                records.append(TensorRecord(name=name, dtype=DType.INT8, shape=shape, data=payload))
            elif target == "fp16":
                payload = arr.astype("<f2").tobytes()
                records.append(TensorRecord(name=name, dtype=DType.FP16, shape=shape, data=payload))
            else:
                raise ValueError(f"Unsupported target dtype: {target}")

    meta["quant_config"] = {
        "profile": profile,
        "scheme": linear_dtype if profile == "q4_0" else profile,
        "weight_dtype": linear_dtype,
        "emb_dtype": emb_dtype,
        "norm_bias_dtype": "fp32",
        "group_size": GROUP_SIZE,
        "mse_opt": True,
        "layout": "q4_4x32_neon" if profile != "q8_0" else "q8_1x32",
    }

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    return write_llmpk(output_path, meta, records, weight_layout_version=2)


def main() -> int:
    parser = argparse.ArgumentParser(description="Quantize & offline-pack an .llmpk model for Phase 2 CPU.")
    parser.add_argument("--input", required=True, help="Input FP16/FP32 .llmpk v1 file")
    parser.add_argument("--output", required=True, help="Output packed quantized .llmpk v2 file")
    parser.add_argument(
        "--profile",
        default="q4_0",
        choices=["q4_0", "q4_m", "q4_hq", "q8_0"],
        help="Quantization preset (default: q4_0)",
    )
    parser.add_argument("--linear-dtype", default="int4_g32", choices=["int4_g32", "int8", "fp16"])
    parser.add_argument("--emb-dtype", default="int8", choices=["int8", "int4_g32", "fp16"])
    args = parser.parse_args()

    summary = quantize_llmpk_file(args.input, args.output, args.linear_dtype, args.emb_dtype, args.profile)
    in_mb = os.path.getsize(args.input) / (1024.0 * 1024.0)
    out_mb = summary["total_bytes"] / (1024.0 * 1024.0)
    print(
        f"Quantized {args.input} ({in_mb:.2f} MiB) -> {args.output} ({out_mb:.2f} MiB, "
        f"{in_mb / max(out_mb, 1e-6):.2f}x smaller, profile={args.profile}, emb={args.emb_dtype})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
