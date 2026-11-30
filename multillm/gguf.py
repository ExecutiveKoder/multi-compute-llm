"""Read just enough of a GGUF file's header to size a model's memory needs (no dependencies)."""

from __future__ import annotations

import struct
from functools import lru_cache
from pathlib import Path

_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def _read(f, fmt):
    size = struct.calcsize(fmt)
    return struct.unpack(fmt, f.read(size))[0]


def _string(f) -> str:
    return f.read(_read(f, "<Q")).decode("utf-8", "replace")


def _value(f, vtype, keep: bool):
    if vtype in _SCALARS:
        return _read(f, _SCALARS[vtype])
    if vtype == 8:
        return _string(f)
    if vtype == 9:
        itype, count = _read(f, "<I"), _read(f, "<Q")
        if itype in _SCALARS and not keep:  # skip big numeric arrays without decoding them
            f.seek(struct.calcsize(_SCALARS[itype]) * count, 1)
            return None
        items = [_value(f, itype, keep) for _ in range(count)]
        return items if keep else None
    raise ValueError(f"unknown GGUF value type {vtype}")


@lru_cache(maxsize=32)
def _metadata(path: str, mtime: float) -> dict:
    wanted = (".block_count", ".attention.head_count_kv", ".attention.key_length", ".attention.value_length",
              ".attention.head_count", ".embedding_length", ".full_attention_interval", "general.architecture")
    meta = {}
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            return {}
        _read(f, "<I")                      # version
        _read(f, "<Q")                      # tensor count
        for _ in range(_read(f, "<Q")):     # key/value pairs
            key = _string(f)
            vtype = _read(f, "<I")
            keep = key.endswith(wanted)
            value = _value(f, vtype, keep)
            if keep:
                meta[key] = value
    return meta


def kv_bytes_per_token(path: Path, default: int = 128 * 1024) -> int:
    """Bytes of KV cache one token of context costs (f16 cache). Hybrid models (attention only every
    Nth layer, recurrent state elsewhere) cost far less than dense ones."""
    try:
        meta = _metadata(str(path), path.stat().st_mtime)
        arch = meta.get("general.architecture", "")
        get = lambda k: meta.get(f"{arch}.{k}")
        layers = int(get("block_count") or 0)
        heads = get("attention.head_count")
        kv_heads = get("attention.head_count_kv") or heads
        head_dim = (get("embedding_length") or 0) // (heads[0] if isinstance(heads, list) else heads or 1)
        k_len = get("attention.key_length") or head_dim
        v_len = get("attention.value_length") or head_dim
        if isinstance(kv_heads, list):      # per-layer: 0 for layers without attention
            total_heads = sum(kv_heads)
        else:
            total_heads = layers * kv_heads
            interval = get("full_attention_interval")
            if interval:                     # e.g. Qwen3-Next: 1 attention layer in every 4
                total_heads = total_heads // int(interval)
        estimate = int(total_heads * (k_len + v_len) * 2)
        return estimate if estimate > 0 else default
    except Exception:
        return default


def block_count(path: Path) -> int:
    """Number of transformer layers (what llama.cpp splits across devices)."""
    try:
        meta = _metadata(str(path), path.stat().st_mtime)
        return int(meta.get(f"{meta.get('general.architecture', '')}.block_count") or 0)
    except Exception:
        return 0
