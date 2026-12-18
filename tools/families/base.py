"""Base converter interface for mapping Hugging Face decoder families to .llmpk."""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from typing import Dict, List, Optional


def load_json_if_exists(path: str) -> Optional[dict]:
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_eos_token_ids(config: dict, gen_config: Optional[dict], tok_config: Optional[dict]) -> List[int]:
    ids: List[int] = []

    def add(v):
        if isinstance(v, int) and v not in ids:
            ids.append(v)
        elif isinstance(v, list):
            for x in v:
                if isinstance(x, int) and x not in ids:
                    ids.append(x)

    if gen_config:
        add(gen_config.get("eos_token_id"))
    add(config.get("eos_token_id"))
    if tok_config and isinstance(tok_config.get("eos_token_id"), int):
        add(tok_config["eos_token_id"])
    return ids


def extract_byte_bpe_tokenizer(
    model_dir: str,
    config: dict,
    tok_config: dict,
    gen_config: Optional[dict],
    pre_tokenizer_kind: str,
) -> dict:
    tok_json_path = os.path.join(model_dir, "tokenizer.json")
    if not os.path.exists(tok_json_path):
        raise FileNotFoundError(f"Expected tokenizer.json in {model_dir}")

    with open(tok_json_path, "r", encoding="utf-8") as f:
        tok_json = json.load(f)

    model = tok_json["model"]
    if model.get("type") != "BPE":
        raise ValueError(f"Expected BPE tokenizer in tokenizer.json, got {model.get('type')!r}")

    vocab_map: Dict[str, int] = model["vocab"]
    max_vocab_id = max(vocab_map.values()) if vocab_map else -1
    vocab_arr: List[Optional[str]] = [None] * (max_vocab_id + 1)
    for tok_str, tid in vocab_map.items():
        vocab_arr[tid] = tok_str

    raw_merges = model.get("merges", [])
    merges: List[str] = []
    for m in raw_merges:
        if isinstance(m, str):
            merges.append(m)
        elif isinstance(m, list) and len(m) == 2:
            merges.append(f"{m[0]} {m[1]}")

    added_tokens = []
    for item in tok_json.get("added_tokens", []):
        added_tokens.append(
            {
                "id": int(item["id"]),
                "content": item["content"],
                "special": bool(item.get("special", False)),
                "lstrip": bool(item.get("lstrip", False)),
                "rstrip": bool(item.get("rstrip", False)),
                "single_word": bool(item.get("single_word", False)),
                "normalized": bool(item.get("normalized", False)),
            }
        )

    normalizer_obj = tok_json.get("normalizer")
    normalizer_name = "none"
    if isinstance(normalizer_obj, dict) and normalizer_obj.get("type") == "NFC":
        normalizer_name = "nfc"

    pre_regex = ""
    pt = tok_json.get("pre_tokenizer")
    if isinstance(pt, dict):
        if pt.get("type") == "Sequence":
            for sub in pt.get("pretokenizers", []):
                if sub.get("type") == "Split" and isinstance(sub.get("pattern"), dict):
                    pre_regex = sub["pattern"].get("Regex", "")
                    break
        elif pt.get("type") == "Split" and isinstance(pt.get("pattern"), dict):
            pre_regex = pt["pattern"].get("Regex", "")

    add_bos = bool(tok_config.get("add_bos_token", False))
    bos_id = config.get("bos_token_id")
    if tok_config.get("bos_token") is None and not add_bos:
        bos_id = -1
    elif bos_id is None:
        bos_id = -1

    eos_ids = resolve_eos_token_ids(config, gen_config, tok_config)

    return {
        "type": "byte_bpe",
        "normalizer": normalizer_name,
        "pre_tokenizer": pre_tokenizer_kind,
        "pre_tokenizer_regex": pre_regex,
        "add_bos_token": add_bos,
        "bos_token_id": int(bos_id),
        "eos_token_ids": eos_ids,
        "vocab": vocab_arr,
        "merges": merges,
        "added_tokens": added_tokens,
    }


class FamilyConverter(ABC):
    """Abstract family converter owning HF->canonical tensor mapping and metadata extraction."""

    @abstractmethod
    def build_arch_spec(self, config: dict, gen_config: Optional[dict]) -> dict:
        """Return resolved ArchSpec dictionary for .llmpk metadata."""

    @abstractmethod
    def build_tokenizer_metadata(
        self, model_dir: str, config: dict, tok_config: dict, gen_config: Optional[dict]
    ) -> dict:
        """Return self-contained tokenizer metadata dictionary."""

    @abstractmethod
    def build_chat_template(self, config: dict, tok_config: dict) -> Optional[dict]:
        """Return structured chat_template dictionary (no Jinja at runtime)."""

    @abstractmethod
    def map_tensor_name(self, hf_name: str, config: dict) -> Optional[str]:
        """Map an HF safetensors key to a canonical .llmpk tensor name.

        Return None if the tensor should be intentionally skipped (e.g. tied lm_head).
        Raise ValueError for unexpected/unmapped tensors.
        """

    def is_fp32_only_tensor(self, canonical_name: str) -> bool:
        """Norms and biases are always stored in FP32 for precision with negligible size cost."""
        return (
            canonical_name.endswith(".bias")
            or "norm.weight" in canonical_name
            or "norm.bias" in canonical_name
        )
