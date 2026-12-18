#!/usr/bin/env python3
"""Convert a Hugging Face safetensors model directory into a self-contained .llmpk v1 file."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, Iterator, List, Tuple

import numpy as np
import torch
from safetensors import safe_open

# Allow running directly as `python tools/convert.py` from repo root
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tools.families import get_family_converter
from tools.families.base import load_json_if_exists
from tools.llmpk_format import DType, TensorRecord, inspect_llmpk, write_llmpk
from tools.quantize import GROUP_SIZE, quantize_int4_g32_packed, quantize_int8_g32


def iter_safetensor_files(model_dir: str) -> List[str]:
    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            index = json.load(f)
        seen = []
        for fname in index.get("weight_map", {}).values():
            full = os.path.join(model_dir, fname)
            if full not in seen:
                seen.append(full)
        return seen

    single = os.path.join(model_dir, "model.safetensors")
    if os.path.exists(single):
        return [single]

    raise FileNotFoundError(f"No model.safetensors or model.safetensors.index.json found in {model_dir}")


def iter_hf_tensors(model_dir: str) -> Iterator[Tuple[str, torch.Tensor]]:
    for st_path in iter_safetensor_files(model_dir):
        with safe_open(st_path, framework="pt", device="cpu") as sf:
            for key in sf.keys():
                yield key, sf.get_tensor(key)


def tensor_to_bytes(t: torch.Tensor, target_dtype: DType) -> Tuple[bytes, Tuple[int, ...]]:
    shape = tuple(int(d) for d in t.shape)
    if target_dtype == DType.FP32:
        arr = t.to(torch.float32).contiguous().numpy()
        return arr.astype("<f4", copy=False).tobytes(), shape
    if target_dtype == DType.FP16:
        arr = t.to(torch.float32).to(torch.float16).contiguous().numpy()
        return arr.astype("<f2", copy=False).tobytes(), shape
    if target_dtype == DType.BF16:
        arr = t.to(torch.bfloat16).view(torch.uint16).contiguous().numpy()
        return arr.astype("<u2", copy=False).tobytes(), shape
    if target_dtype == DType.INT4_G32:
        arr = t.to(torch.float32).contiguous().numpy()
        return quantize_int4_g32_packed(arr), shape
    if target_dtype == DType.INT8:
        arr = t.to(torch.float32).contiguous().numpy()
        return quantize_int8_g32(arr), shape
    raise ValueError(f"Unsupported export dtype: {target_dtype}")


def convert_model(
    model_dir: str,
    output_path: str,
    weight_dtype_str: str = "fp16",
    emb_dtype_str: str = "same",
) -> dict:
    config = load_json_if_exists(os.path.join(model_dir, "config.json"))
    if config is None:
        raise FileNotFoundError(f"config.json not found in {model_dir}")
    tok_config = load_json_if_exists(os.path.join(model_dir, "tokenizer_config.json")) or {}
    gen_config = load_json_if_exists(os.path.join(model_dir, "generation_config.json"))

    model_type = str(config.get("model_type", "")).lower()
    family = get_family_converter(model_type)

    dtype_map = {
        "fp16": DType.FP16,
        "fp32": DType.FP32,
        "bf16": DType.BF16,
        "int8": DType.INT8,
        "int4_g32": DType.INT4_G32,
    }
    if weight_dtype_str not in dtype_map:
        raise ValueError(f"Unsupported --dtype {weight_dtype_str!r}")
    weight_dtype = dtype_map[weight_dtype_str]

    if emb_dtype_str == "same":
        resolved_emb_str = "int8" if weight_dtype_str == "int4_g32" else weight_dtype_str
    else:
        resolved_emb_str = emb_dtype_str
    if resolved_emb_str not in dtype_map:
        raise ValueError(f"Unsupported --emb-dtype {resolved_emb_str!r}")
    emb_dtype = dtype_map[resolved_emb_str]

    is_quantized = weight_dtype in (DType.INT4_G32, DType.INT8) or emb_dtype in (
        DType.INT4_G32,
        DType.INT8,
    )
    layout_version = 2 if is_quantized else 1

    arch_spec = family.build_arch_spec(config, gen_config)
    tokenizer_meta = family.build_tokenizer_metadata(model_dir, config, tok_config, gen_config)
    chat_template = family.build_chat_template(config, tok_config)

    metadata: Dict[str, object] = {
        "arch_spec": arch_spec,
        "quant_config": {
            "scheme": weight_dtype_str if is_quantized else "none",
            "weight_dtype": weight_dtype_str,
            "emb_dtype": resolved_emb_str,
            "norm_bias_dtype": "fp32",
            "group_size": GROUP_SIZE if is_quantized else 0,
            "layout": "q4_4x32_neon" if weight_dtype == DType.INT4_G32 else "row_major",
        },
        "tokenizer": tokenizer_meta,
    }
    if chat_template is not None:
        metadata["chat_template"] = chat_template

    records: List[TensorRecord] = []
    seen_canonical = set()
    max_abs_weight = 0.0

    for hf_name, tensor in iter_hf_tensors(model_dir):
        canonical = family.map_tensor_name(hf_name, config)
        if canonical is None:
            continue
        if canonical in seen_canonical:
            raise ValueError(f"Duplicate canonical tensor name: {canonical}")
        seen_canonical.add(canonical)

        if family.is_fp32_only_tensor(canonical):
            t_dtype = DType.FP32
        elif canonical in ("tok_emb.weight", "lm_head.weight"):
            t_dtype = emb_dtype
        else:
            t_dtype = weight_dtype
        max_abs = float(tensor.to(torch.float32).abs().max().item()) if tensor.numel() > 0 else 0.0
        if max_abs > max_abs_weight:
            max_abs_weight = max_abs

        payload, shape = tensor_to_bytes(tensor, t_dtype)
        records.append(TensorRecord(name=canonical, dtype=t_dtype, shape=shape, data=payload))

    # Deterministic canonical ordering
    records.sort(key=lambda r: r.name)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    summary = write_llmpk(output_path, metadata, records, weight_layout_version=layout_version)

    # Round-trip structural validation
    read_meta, read_tensors = inspect_llmpk(output_path)
    assert len(read_tensors) == len(records)
    assert read_meta["arch_spec"]["model_type"] == model_type

    summary["model_type"] = model_type
    summary["weight_dtype"] = weight_dtype_str
    summary["emb_dtype"] = resolved_emb_str
    summary["max_abs_weight"] = max_abs_weight
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert Hugging Face model to .llmpk format.")
    parser.add_argument("--input", required=True, help="Path to HF model snapshot directory")
    parser.add_argument("--output", required=True, help="Output .llmpk file path")
    parser.add_argument(
        "--dtype",
        default="fp16",
        choices=["fp16", "fp32", "bf16", "int8", "int4_g32"],
        help="Target dtype for linear weights (norms & biases stay fp32)",
    )
    parser.add_argument(
        "--emb-dtype",
        default="same",
        choices=["same", "fp16", "fp32", "bf16", "int8", "int4_g32"],
        help="Target dtype for tok_emb / lm_head (default: int8 when --dtype=int4_g32, else same)",
    )
    args = parser.parse_args()

    summary = convert_model(args.input, args.output, args.dtype, args.emb_dtype)
    mb = summary["total_bytes"] / (1024.0 * 1024.0)
    print(
        f"Converted {summary['model_type']} -> {args.output} "
        f"({summary['tensor_count']} tensors, {mb:.2f} MiB, dtype={summary['weight_dtype']}, "
        f"emb={summary['emb_dtype']}, max_abs_weight={summary['max_abs_weight']:.4f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
