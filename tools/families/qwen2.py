"""Qwen2 / Qwen2.5 HF-to-.llmpk family mapping."""

from __future__ import annotations

import re
from typing import Optional

from tools.families.base import (
    FamilyConverter,
    extract_byte_bpe_tokenizer,
    resolve_eos_token_ids,
)

_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")

_LAYER_SUFFIX_MAP = {
    "input_layernorm.weight": "attn_norm.weight",
    "self_attn.q_proj.weight": "attn.q.weight",
    "self_attn.q_proj.bias": "attn.q.bias",
    "self_attn.k_proj.weight": "attn.k.weight",
    "self_attn.k_proj.bias": "attn.k.bias",
    "self_attn.v_proj.weight": "attn.v.weight",
    "self_attn.v_proj.bias": "attn.v.bias",
    "self_attn.o_proj.weight": "attn.o.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "mlp.gate_proj.weight": "ffn.gate.weight",
    "mlp.up_proj.weight": "ffn.up.weight",
    "mlp.down_proj.weight": "ffn.down.weight",
}


class Qwen2Converter(FamilyConverter):
    def build_arch_spec(self, config: dict, gen_config: Optional[dict]) -> dict:
        n_layers = int(config["num_hidden_layers"])
        n_heads = int(config["num_attention_heads"])
        n_kv_heads = int(config.get("num_key_value_heads", n_heads))
        hidden_size = int(config["hidden_size"])
        head_dim = int(config.get("head_dim", hidden_size // n_heads))

        use_sw = bool(config.get("use_sliding_window", False))
        sliding_window = int(config.get("sliding_window", 0)) if use_sw else 0
        max_window_layers = int(config.get("max_window_layers", n_layers))

        # In HF Qwen2: layers >= max_window_layers use sliding window when use_sliding_window=True
        layer_types = []
        for i in range(n_layers):
            if use_sw and sliding_window > 0 and i >= max_window_layers:
                layer_types.append("local")
            else:
                layer_types.append("global")

        eos_ids = resolve_eos_token_ids(config, gen_config, None)
        bos_id = int(config.get("bos_token_id", -1)) if config.get("bos_token_id") is not None else -1

        hidden_act = str(config.get("hidden_act", "silu")).lower()
        act_map = {"silu": "silu", "gelu": "gelu", "gelu_pytorch_tanh": "gelu_tanh", "relu": "relu"}
        if hidden_act not in act_map:
            raise ValueError(f"Unsupported Qwen2 hidden_act: {hidden_act!r}")

        return {
            "model_type": "qwen2",
            "vocab_size": int(config["vocab_size"]),
            "hidden_size": hidden_size,
            "n_layers": n_layers,
            "max_position_embeddings": int(config["max_position_embeddings"]),
            "norm_type": "rmsnorm",
            "norm_eps": float(config.get("rms_norm_eps", 1e-6)),
            "norm_weight_offset": 0.0,
            "sandwich_norm": False,
            "n_heads": n_heads,
            "n_kv_heads": n_kv_heads,
            "head_dim": head_dim,
            "qkv_bias": True,
            "o_bias": False,
            "qk_norm": False,
            "qk_norm_eps": float(config.get("rms_norm_eps", 1e-6)),
            "attn_scale": 0.0,
            "attn_logit_softcap": 0.0,
            "sliding_window": sliding_window,
            "rope_layout": "neox",
            "rope_partial_rotary_factor": 1.0,
            "rope_scaling_type": "none",
            "rope_scaling_factor": 1.0,
            "rope_theta_global": float(config.get("rope_theta", 1000000.0)),
            "rope_theta_local": 0.0,
            "ffn_kind": "swiglu",
            "ffn_activation": act_map[hidden_act],
            "intermediate_size": int(config["intermediate_size"]),
            "ffn_bias": False,
            "tie_word_embeddings": bool(config.get("tie_word_embeddings", False)),
            "embedding_scale": 1.0,
            "final_logit_softcap": 0.0,
            "layer_types": layer_types,
            "bos_token_id": bos_id,
            "eos_token_ids": eos_ids,
        }

    def build_tokenizer_metadata(
        self, model_dir: str, config: dict, tok_config: dict, gen_config: Optional[dict]
    ) -> dict:
        return extract_byte_bpe_tokenizer(
            model_dir=model_dir,
            config=config,
            tok_config=tok_config,
            gen_config=gen_config,
            pre_tokenizer_kind="qwen2",
        )

    def build_chat_template(self, config: dict, tok_config: dict) -> Optional[dict]:
        raw_tpl = tok_config.get("chat_template")
        if not raw_tpl:
            return None

        # Extract default system prompt from Qwen2/2.5 ChatML Jinja template so runtime never needs Jinja.
        default_sys = "You are a helpful assistant."
        m = re.search(
            r"'(You are Qwen, created by Alibaba Cloud\. You are a helpful assistant\.)'",
            raw_tpl,
        )
        if m:
            default_sys = m.group(1)
        else:
            m2 = re.search(r"<\|im_start\|>system\\n([^<]+)<\|im_end\|>", raw_tpl)
            if m2:
                default_sys = m2.group(1)

        return {
            "format": "chatml",
            "prepend_bos": False,
            "bos_prefix": "",
            "always_add_system": True,
            "default_system_prompt": default_sys,
            "roles": {
                "system": {"prefix": "<|im_start|>system\n", "suffix": "<|im_end|>\n"},
                "user": {"prefix": "<|im_start|>user\n", "suffix": "<|im_end|>\n"},
                "assistant": {"prefix": "<|im_start|>assistant\n", "suffix": "<|im_end|>\n"},
            },
            "generation_prompt": "<|im_start|>assistant\n",
        }

    def map_tensor_name(self, hf_name: str, config: dict) -> Optional[str]:
        if hf_name == "model.embed_tokens.weight":
            return "tok_emb.weight"
        if hf_name == "model.norm.weight":
            return "final_norm.weight"
        if hf_name == "lm_head.weight":
            if config.get("tie_word_embeddings", False):
                return None
            return "lm_head.weight"

        m = _LAYER_RE.match(hf_name)
        if m:
            layer_idx = m.group(1)
            suffix = m.group(2)
            mapped = _LAYER_SUFFIX_MAP.get(suffix)
            if mapped is not None:
                return f"layers.{layer_idx}.{mapped}"

        raise ValueError(f"Unmapped Qwen2 HF tensor: {hf_name!r}")
