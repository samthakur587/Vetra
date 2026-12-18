#!/usr/bin/env python3
"""Compare per-layer hidden states and final logits between Hugging Face Transformers and llm_cli."""

from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
import tempfile
from typing import Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def find_default_hf_snapshot(model_repo: str = "Qwen--Qwen2.5-0.5B-Instruct") -> str:
    pattern = os.path.expanduser(f"~/.cache/huggingface/hub/models--{model_repo}/snapshots/*")
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No cached HF snapshot found matching {pattern}")
    return matches[-1]


def run_hf_reference(
    model_dir: str,
    token_ids: List[int],
    simulate_fp16_weights: bool = False,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=torch.float32,
        local_files_only=True,
    )
    model.eval()
    if simulate_fp16_weights:
        with torch.no_grad():
            for name, param in model.named_parameters():
                if "norm" not in name and "bias" not in name:
                    param.copy_(param.to(torch.float16).to(torch.float32))

    hidden_by_name: Dict[str, np.ndarray] = {}
    hooks = []

    def make_hook(key: str):
        def _hook(_mod, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            hidden_by_name[key] = t[0, -1, :].detach().cpu().float().numpy()
        return _hook

    hooks.append(model.model.embed_tokens.register_forward_hook(make_hook("emb")))
    for idx, layer in enumerate(model.model.layers):
        hooks.append(layer.register_forward_hook(make_hook(f"layer_{idx}")))
    hooks.append(model.model.norm.register_forward_hook(make_hook("final_norm")))

    with torch.no_grad():
        inp = torch.tensor([token_ids], dtype=torch.long)
        out = model(input_ids=inp, use_cache=False)
        logits = out.logits[0, -1, :].detach().cpu().float().numpy()

    for h in hooks:
        h.remove()
    return logits, hidden_by_name


def run_engine_dump(
    cli_path: str,
    llmpk_path: str,
    token_ids: List[int],
    n_layers: int,
    backend: str = "cpu_ref",
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    csv_ids = ",".join(str(x) for x in token_ids)
    with tempfile.TemporaryDirectory(prefix="mengine_cmp_") as tmpdir:
        logits_path = os.path.join(tmpdir, "logits.bin")
        layers_dir = os.path.join(tmpdir, "layers")
        os.makedirs(layers_dir, exist_ok=True)
        cmd = [
            cli_path,
            "--model", llmpk_path,
            "--tokens", csv_ids,
            "--dump-logits", logits_path,
            "--dump-layers", layers_dir,
            "--quiet",
        ]
        if backend != "cpu_ref":
            cmd.extend(["--backend", backend])
        env = os.environ.copy()
        env["ASAN_OPTIONS"] = "detect_leaks=0"
        subprocess.run(cmd, check=True, env=env)

        logits = np.fromfile(logits_path, dtype=np.float32)
        layers: Dict[str, np.ndarray] = {}
        emb_p = os.path.join(layers_dir, "layer_emb.bin")
        if os.path.exists(emb_p):
            layers["emb"] = np.fromfile(emb_p, dtype=np.float32)
        for i in range(n_layers):
            lp = os.path.join(layers_dir, f"layer_{i}.bin")
            if os.path.exists(lp):
                layers[f"layer_{i}"] = np.fromfile(lp, dtype=np.float32)
        fn_p = os.path.join(layers_dir, "layer_final_norm.bin")
        if os.path.exists(fn_p):
            layers["final_norm"] = np.fromfile(fn_p, dtype=np.float32)
        return logits, layers


def compare_prompt(
    hf_dir: str,
    llmpk_path: str,
    cli_path: str,
    prompt: str,
    simulate_fp16: bool = False,
    backend: str = "cpu_ref",
) -> dict:
    tokenizer = AutoTokenizer.from_pretrained(hf_dir, local_files_only=True)
    messages = [{"role": "user", "content": prompt}]
    formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    token_ids = tokenizer.encode(formatted, add_special_tokens=False)

    hf_logits, hf_layers = run_hf_reference(hf_dir, token_ids, simulate_fp16_weights=simulate_fp16)
    n_layers = sum(1 for k in hf_layers if k.startswith("layer_"))
    eng_logits, eng_layers = run_engine_dump(cli_path, llmpk_path, token_ids, n_layers, backend=backend)

    layer_errors: List[Tuple[str, float, float]] = []
    ordered_keys = ["emb"] + [f"layer_{i}" for i in range(n_layers)] + ["final_norm"]
    for key in ordered_keys:
        if key in hf_layers and key in eng_layers:
            diff = np.abs(hf_layers[key] - eng_layers[key])
            layer_errors.append((key, float(diff.max()), float(diff.mean())))

    logit_diff = np.abs(hf_logits - eng_logits)
    max_logit_err = float(logit_diff.max())
    mean_logit_err = float(logit_diff.mean())
    hf_top1 = int(np.argmax(hf_logits))
    eng_top1 = int(np.argmax(eng_logits))
    cos_sim = float(
        np.dot(hf_logits, eng_logits)
        / (np.linalg.norm(hf_logits) * np.linalg.norm(eng_logits) + 1e-12)
    )

    return {
        "prompt": prompt,
        "n_tokens": len(token_ids),
        "layer_errors": layer_errors,
        "max_logit_err": max_logit_err,
        "mean_logit_err": mean_logit_err,
        "cos_sim": cos_sim,
        "hf_top1": hf_top1,
        "eng_top1": eng_top1,
        "top1_match": hf_top1 == eng_top1,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare MEngine vs HF per-layer hidden states & logits.")
    parser.add_argument("--hf-dir", default=None, help="Path to HF snapshot directory")
    parser.add_argument("--llmpk", required=True, help="Path to .llmpk model file")
    parser.add_argument("--cli", default="./build/llm_cli", help="Path to llm_cli binary")
    parser.add_argument("--prompt", default="What is the capital of France?", help="Prompt text")
    parser.add_argument("--max-tol", type=float, default=1e-3, help="Max allowed final logit abs error")
    parser.add_argument("--simulate-fp16", action="store_true", help="Cast HF linear/emb weights to fp16->fp32")
    parser.add_argument("--backend", default="cpu_ref", help="Engine backend (cpu_ref or cpu)")
    args = parser.parse_args()

    hf_dir = args.hf_dir or find_default_hf_snapshot()
    res = compare_prompt(
        hf_dir=hf_dir,
        llmpk_path=args.llmpk,
        cli_path=args.cli,
        prompt=args.prompt,
        simulate_fp16=args.simulate_fp16,
        backend=args.backend,
    )

    print(f"Prompt ({res['n_tokens']} tokens): {res['prompt']!r}")
    for key, max_e, mean_e in res["layer_errors"]:
        print(f"  {key:12s}  max_abs_err={max_e:.6e}  mean_abs_err={mean_e:.6e}")
    print(
        f"FINAL LOGITS: max_abs_err={res['max_logit_err']:.6e}  "
        f"mean_abs_err={res['mean_logit_err']:.6e}  cos_sim={res['cos_sim']:.8f}  "
        f"top1: hf={res['hf_top1']} eng={res['eng_top1']} match={res['top1_match']}"
    )

    if res["max_logit_err"] > args.max_tol:
        print(f"FAIL: max_logit_err {res['max_logit_err']:.6e} > tol {args.max_tol:.6e}", file=sys.stderr)
        return 1
    print(f"PASS: max_logit_err <= {args.max_tol:.6e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
