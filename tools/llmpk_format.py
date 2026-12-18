"""Binary writer and reader for the .llmpk v1 packed weight format.

Little-endian layout:
  [0..64)                    Header (64 bytes):
                               magic[8]                = b"LLMPK\\0\\0\\0"
                               format_version          = uint32 (1)
                               weight_layout_version   = uint32 (1)
                               metadata_json_size      = uint64
                               tensor_count            = uint64
                               tensor_table_offset     = uint64 (8-byte aligned)
                               tensor_data_offset      = uint64 (64-byte aligned)
                               reserved[16]            = zeros
  [64 .. 64+meta_size)       UTF-8 JSON metadata
  [tensor_table_offset ..)   tensor_count entries, each:
                               name_len    = uint32
                               dtype       = uint32 (DType)
                               ndim        = uint32 (<= 4)
                               reserved    = uint32 (0)
                               shape[4]    = 4 x uint64
                               data_offset = uint64 (relative to tensor_data_offset, 64-byte aligned)
                               data_size   = uint64
                               name[name_len] + 0-padding to 8-byte alignment
  [tensor_data_offset ..)    64-byte aligned contiguous tensor payloads
"""

from __future__ import annotations

import enum
import json
import struct
from dataclasses import dataclass
from typing import Dict, List, Tuple

MAGIC = b"LLMPK\x00\x00\x00"
HEADER_SIZE = 64
FORMAT_VERSION = 1


class DType(enum.IntEnum):
    FP32 = 0
    FP16 = 1
    BF16 = 2
    INT8 = 3
    INT4_G32 = 4


@dataclass
class TensorRecord:
    name: str
    dtype: DType
    shape: Tuple[int, ...]
    data: bytes


def _align_up(val: int, align: int) -> int:
    return (val + align - 1) & ~(align - 1)


def write_llmpk(
    output_path: str,
    metadata: dict,
    tensors: List[TensorRecord],
    weight_layout_version: int = 1,
) -> dict:
    meta_bytes = json.dumps(metadata, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    meta_size = len(meta_bytes)
    tensor_table_offset = _align_up(HEADER_SIZE + meta_size, 8)

    # Compute tensor table size and relative 64-byte aligned data offsets
    table_entries = []
    rel_offset = 0
    table_size = 0
    for rec in tensors:
        name_bytes = rec.name.encode("utf-8")
        if len(rec.shape) > 4:
            raise ValueError(f"Tensor {rec.name} has ndim={len(rec.shape)} > 4")
        shape4 = list(rec.shape) + [0] * (4 - len(rec.shape))
        rel_offset = _align_up(rel_offset, 64)
        entry_header = struct.pack(
            "<IIII4QQQ",
            len(name_bytes),
            int(rec.dtype),
            len(rec.shape),
            0,
            shape4[0],
            shape4[1],
            shape4[2],
            shape4[3],
            rel_offset,
            len(rec.data),
        )
        pad_len = _align_up(len(name_bytes), 8) - len(name_bytes)
        entry_bytes = entry_header + name_bytes + (b"\x00" * pad_len)
        table_entries.append((entry_bytes, rel_offset, rec.data))
        table_size += len(entry_bytes)
        rel_offset += len(rec.data)

    tensor_data_offset = _align_up(tensor_table_offset + table_size, 64)

    header = struct.pack(
        "<8sIIQQQQ16s",
        MAGIC,
        FORMAT_VERSION,
        weight_layout_version,
        meta_size,
        len(tensors),
        tensor_table_offset,
        tensor_data_offset,
        b"\x00" * 16,
    )
    assert len(header) == HEADER_SIZE

    with open(output_path, "wb") as f:
        f.write(header)
        f.write(meta_bytes)
        pad_meta = tensor_table_offset - (HEADER_SIZE + meta_size)
        if pad_meta:
            f.write(b"\x00" * pad_meta)

        for entry_bytes, _, _ in table_entries:
            f.write(entry_bytes)

        cur_pos = tensor_table_offset + table_size
        pad_data = tensor_data_offset - cur_pos
        if pad_data:
            f.write(b"\x00" * pad_data)

        written_rel = 0
        for _, off, payload in table_entries:
            if off > written_rel:
                f.write(b"\x00" * (off - written_rel))
                written_rel = off
            f.write(payload)
            written_rel += len(payload)

    total_bytes = tensor_data_offset + written_rel
    return {
        "total_bytes": total_bytes,
        "metadata_bytes": meta_size,
        "tensor_count": len(tensors),
        "tensor_data_offset": tensor_data_offset,
    }


def inspect_llmpk(path: str) -> Tuple[dict, Dict[str, dict]]:
    with open(path, "rb") as f:
        header = f.read(HEADER_SIZE)
        if len(header) != HEADER_SIZE:
            raise ValueError("File too small for .llmpk header")
        magic, fmt_ver, layout_ver, meta_size, tensor_count, table_off, data_off, _ = (
            struct.unpack("<8sIIQQQQ16s", header)
        )
        if magic != MAGIC:
            raise ValueError(f"Invalid magic: {magic!r}")
        if fmt_ver != FORMAT_VERSION:
            raise ValueError(f"Unsupported format_version: {fmt_ver}")
        if data_off % 64 != 0:
            raise ValueError(f"tensor_data_offset not 64-byte aligned: {data_off}")

        meta = json.loads(f.read(meta_size).decode("utf-8"))
        f.seek(table_off)
        tensors: Dict[str, dict] = {}
        for _ in range(tensor_count):
            fixed = f.read(64)
            name_len, dtype_raw, ndim, _, s0, s1, s2, s3, rel_off, data_size = struct.unpack(
                "<IIII4QQQ", fixed
            )
            name = f.read(name_len).decode("utf-8")
            pad = _align_up(name_len, 8) - name_len
            if pad:
                f.read(pad)
            if rel_off % 64 != 0:
                raise ValueError(f"Tensor {name} offset not 64-byte aligned: {rel_off}")
            tensors[name] = {
                "dtype": DType(dtype_raw),
                "shape": tuple([s0, s1, s2, s3][:ndim]),
                "offset": data_off + rel_off,
                "size": data_size,
            }
    return meta, tensors
