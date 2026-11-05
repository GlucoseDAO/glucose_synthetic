#!/usr/bin/env python3
"""Torch device resolution for evaluation CLIs."""
from __future__ import annotations

import re

import torch

_CUDA_INDEX = re.compile(r"^(?:cuda|gpu)[:_]?(\d+)$")


def normalize_torch_device_name(device: str) -> str:
    """Normalize aliases such as ``cuda_1`` / ``cuda1`` to ``cuda:1``."""
    text = (device or "auto").strip().lower()
    if text in {"", "auto"}:
        return "auto"
    if text in {"cpu", "mps"}:
        return text
    if text in {"cuda", "gpu"}:
        return "cuda"
    if text.isdigit():
        return _cuda_index_name(int(text))
    match = _CUDA_INDEX.fullmatch(text)
    if match:
        return _cuda_index_name(int(match.group(1)))
    return text


def _cuda_index_name(index: int) -> str:
    if index < 0:
        raise ValueError(f"invalid CUDA device index: {index}")
    if index == 0:
        return "cuda"
    return f"cuda:{index}"


def _cuda_index(name: str) -> int:
    if name == "cuda":
        return 0
    return int(name.split(":", 1)[1])


def resolve_torch_device(device: str = "auto") -> str:
    """Resolve ``auto`` to cuda → mps → cpu; normalize CUDA index aliases."""
    name = normalize_torch_device_name(device)
    if name == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if not name.startswith("cuda"):
        return name
    index = _cuda_index(name)
    if not torch.cuda.is_available():
        if index == 0:
            return "cuda"
        raise ValueError(f"CUDA device {index} requested but CUDA is unavailable")
    count = torch.cuda.device_count()
    if index >= count:
        last = max(0, count - 1)
        raise ValueError(
            f"CUDA device {index} requested but only {count} GPU(s) visible "
            f"(use --device cuda:0 .. cuda:{last})"
        )
    return name
