"""Per-family HF -> .llmpk converter registry."""

from __future__ import annotations

from typing import Dict, Type

from tools.families.base import FamilyConverter
from tools.families.qwen2 import Qwen2Converter
from tools.families.qwen3 import Qwen3Converter

FAMILY_REGISTRY: Dict[str, Type[FamilyConverter]] = {
    "qwen2": Qwen2Converter,
    "qwen3": Qwen3Converter,
}


def get_family_converter(model_type: str) -> FamilyConverter:
    cls = FAMILY_REGISTRY.get(model_type)
    if cls is None:
        supported = ", ".join(sorted(FAMILY_REGISTRY.keys()))
        raise ValueError(
            f"Unsupported HF model_type={model_type!r}. Supported families: [{supported}]"
        )
    return cls()
