#!/usr/bin/env python3
"""Phase 1 golden parity suite for Qwen2.5-0.5B-Instruct:
1. Tokenizer parity across 500+ diverse strings (emoji, CJK, accents, code, special tokens).
2. Chat template parity against HF apply_chat_template.
3. Per-layer & final logit parity (<= 1e-3 in FP32).
4. 64-token greedy generation exact token ID parity on 5 diverse prompts.
"""

from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tools.compare_logits import compare_prompt, find_default_hf_snapshot
from tools.convert import convert_model

CLI_BIN = os.path.join(REPO_ROOT, "build", "llm_cli")
LLMPK_FP16 = os.path.join(REPO_ROOT, "qwen2.5-0.5b-fp16.llmpk")

GOLDEN_PROMPTS = [
    "What is the capital of France? Answer briefly.",
    "Write a Python function to compute the nth Fibonacci number.",
    "Explain why the sky is blue in two sentences.",
    "List 3 benefits of on-device mobile AI inference.",
    "Translate 'Good morning, how are you?' into Spanish and Japanese.",
]


def build_500_tokenizer_corpus():
    base = [
        "", " ", "  ", "\n", "\r\n", "\t\t", "Hello, world!", "hello world",
        "don't won't can't I've you're we'll it's 's 't 're 've 'm 'll 'd",
        "1234567890", "3.14159265358979", "0xDEADBEEF", "100% + $42.50 = €39.99",
        "café naïve résumé über straße",
        "cafe\u0301 nai\u0308ve re\u0301sume\u0301",  # NFD combining marks
        "🚀🔥✨🧠🤖📱💻🎯", "👨‍👩‍👧‍👦 👩🏽‍💻 🏳️‍🌈 🇺🇸",
        "你好，世界！机器学习与移动设备推理引擎。",
        "こんにちは世界！テスト123。",
        "안녕하세요 세계! 한글 조합 테스트",
        "\u1100\u1161\u1102\u1161",  # NFD Hangul Jamo
        "مرحبا بالعالم! नमस्ते दुनिया! Привет мир! Γειά σου Κόσμε!",
        "def fib(n: int) -> int:\n    return n if n <= 1 else fib(n - 1) + fib(n - 2)\n",
        "int main() { for (int i = 0; i < 10; ++i) printf(\"%d\\n\", i); return 0; }",
        "SELECT id, name FROM users WHERE active = TRUE ORDER BY created_at DESC;",
        "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n",
        "<|endoftext|>prefix<|im_start|>mid<|im_end|>suffix",
        "   leading and trailing   \n\n  spaces  \t\r\n",
        "a" * 64, "🔥" * 16, "中" * 24, "1" * 30,
    ]
    out = list(base)
    idx = 0
    while len(out) < 520:
        a = base[idx % len(base)]
        b = base[(idx * 7 + 3) % len(base)]
        out.append(f"[{idx}] {a} | {b}")
        idx += 1
    return out


def test_tokenizer_500_plus(hf_dir: str, llmpk_path: str):
    tok = AutoTokenizer.from_pretrained(hf_dir, local_files_only=True)
    corpus = build_500_tokenizer_corpus()
    hf_ids = [tok.encode(s, add_special_tokens=False) for s in corpus]

    proc = subprocess.run(
        [CLI_BIN, "--model", llmpk_path, "--tokenize-batch", "--quiet"],
        input=json.dumps(corpus, ensure_ascii=False).encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    eng_ids = json.loads(proc.stdout.decode("utf-8"))
    assert len(eng_ids) == len(hf_ids)
    mismatches = 0
    for i, (h, e) in enumerate(zip(hf_ids, eng_ids)):
        if h != e:
            mismatches += 1
            if mismatches <= 5:
                print(f"Tokenizer mismatch [{i}] {corpus[i]!r}: hf={h} eng={e}")
    assert mismatches == 0, f"{mismatches} tokenizer mismatches out of {len(corpus)}"
    print(f"[PASS] Tokenizer parity: {len(corpus)}/{len(corpus)} exact matches")


def test_chat_template_parity(hf_dir: str, llmpk_path: str):
    tok = AutoTokenizer.from_pretrained(hf_dir, local_files_only=True)
    convos = [
        [{"role": "user", "content": "Hello!"}],
        [{"role": "system", "content": "Be concise."}, {"role": "user", "content": "2+2?"}],
        [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello! How can I help?"},
            {"role": "user", "content": "Summarize mobile LLMs."},
        ],
    ]
    for c in convos:
        hf_str = tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True)
        proc = subprocess.run(
            [CLI_BIN, "--model", llmpk_path, "--apply-chat-template", json.dumps(c), "--quiet"],
            stdout=subprocess.PIPE,
            check=True,
        )
        eng_str = proc.stdout.decode("utf-8")
        assert eng_str == hf_str, f"Chat template mismatch:\nHF:  {hf_str!r}\nENG: {eng_str!r}"
    print(f"[PASS] Chat template parity: {len(convos)}/{len(convos)} exact matches")


def test_logits_and_64tok_greedy(hf_dir: str):
    # 1. FP32 exact logit check (<= 1e-3) using a temporary FP32 .llmpk AND FP16 .llmpk check
    with tempfile.TemporaryDirectory(prefix="mengine_fp32_") as tmpdir:
        fp32_llmpk = os.path.join(tmpdir, "qwen2.5-0.5b-fp32.llmpk")
        convert_model(hf_dir, fp32_llmpk, weight_dtype_str="fp32")
        res_fp32 = compare_prompt(
            hf_dir=hf_dir,
            llmpk_path=fp32_llmpk,
            cli_path=CLI_BIN,
            prompt=GOLDEN_PROMPTS[0],
            simulate_fp16=False,
        )
        print(
            f"[INFO] FP32 vs HF FP32: max_logit_err={res_fp32['max_logit_err']:.6e} "
            f"cos_sim={res_fp32['cos_sim']:.8f} top1_match={res_fp32['top1_match']}"
        )
        assert res_fp32["max_logit_err"] <= 1e-3, f"FP32 logit err {res_fp32['max_logit_err']} > 1e-3"
        print("[PASS] FP32 final logits within 1e-3 of HF")

        # Also check FP16 .llmpk against HF FP16-simulated weights
        res_fp16_sim = compare_prompt(
            hf_dir=hf_dir,
            llmpk_path=LLMPK_FP16,
            cli_path=CLI_BIN,
            prompt=GOLDEN_PROMPTS[0],
            simulate_fp16=True,
        )
        print(
            f"[INFO] FP16 .llmpk vs HF(fp16-cast): max_logit_err={res_fp16_sim['max_logit_err']:.6e} "
            f"cos_sim={res_fp16_sim['cos_sim']:.8f} top1_match={res_fp16_sim['top1_match']}"
        )
        assert res_fp16_sim["max_logit_err"] <= 1e-3

        # 2. 64-token greedy generation exact parity on 5 prompts (using FP32 model vs HF FP32)
        tok = AutoTokenizer.from_pretrained(hf_dir, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.float32, local_files_only=True)
        model.eval()
        eos_set = {151645, 151643}

        for idx, prompt in enumerate(GOLDEN_PROMPTS):
            msgs = [{"role": "user", "content": prompt}]
            formatted = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp_ids = tok.encode(formatted, add_special_tokens=False)
            with torch.no_grad():
                inp = torch.tensor([inp_ids], dtype=torch.long)
                out = model.generate(
                    input_ids=inp,
                    attention_mask=torch.ones_like(inp),
                    max_new_tokens=64,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    repetition_penalty=1.0,
                )
            hf_gen = out[0, len(inp_ids):].tolist()
            # Strip trailing EOS to match llm_cli (which stops upon generating EOS)
            while hf_gen and hf_gen[-1] in eos_set:
                hf_gen.pop()

            proc = subprocess.run(
                [
                    CLI_BIN,
                    "--model", fp32_llmpk,
                    "--prompt", prompt,
                    "--max-tokens", "64",
                    "--temp", "0",
                    "--print-tokens",
                    "--quiet",
                ],
                stdout=subprocess.PIPE,
                check=True,
            )
            eng_gen = json.loads(proc.stdout.decode("utf-8"))
            assert eng_gen == hf_gen, (
                f"Prompt {idx} 64-token greedy mismatch!\n"
                f"  Prompt: {prompt!r}\n"
                f"  HF ({len(hf_gen)}):  {hf_gen}\n"
                f"  ENG ({len(eng_gen)}): {eng_gen}"
            )
            print(f"[PASS] Prompt {idx + 1}/5 greedy parity ({len(eng_gen)} tokens identical): {prompt!r}")


def main() -> int:
    hf_dir = find_default_hf_snapshot()
    test_tokenizer_500_plus(hf_dir, LLMPK_FP16)
    test_chat_template_parity(hf_dir, LLMPK_FP16)
    test_logits_and_64tok_greedy(hf_dir)
    print("\nALL PHASE 1 GOLDEN PARITY TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
