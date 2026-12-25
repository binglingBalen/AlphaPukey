"""
Portable hardware device & runtime DLL utilities for AlphaPukey.
Automatically selects NVIDIA CUDA > Intel Arc XPU > CPU with zero hardcoded local paths.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import torch


def setup_runtime_dlls() -> None:
    """Register optional Windows native BLAS/MKL DLL directories if present."""
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return
    candidates = [
        os.environ.get("PUKEY_MKL_DIR"),
        str(Path(sys.prefix) / "Library" / "bin"),
        str(Path(sys.base_prefix) / "Library" / "bin"),
    ]
    seen: set[str] = set()
    for raw in candidates:
        if not raw:
            continue
        p = Path(raw)
        key = str(p).lower()
        if key not in seen and p.is_dir():
            seen.add(key)
            os.add_dll_directory(str(p))


def has_xpu() -> bool:
    return hasattr(torch, "xpu") and bool(torch.xpu.is_available())


def resolve_device(requested: str | None = "auto") -> torch.device:
    """Resolve `auto`, `cuda`, `xpu`, or `cpu` into an available `torch.device`."""
    req = (requested or "auto").strip().lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        if has_xpu():
            return torch.device("xpu:0")
        return torch.device("cpu")
    return torch.device(req)


def is_accel(device: torch.device) -> bool:
    return device.type in ("cuda", "xpu")


def supports_bf16(device: torch.device) -> bool:
    if device.type == "xpu":
        return True
    if device.type == "cuda":
        return bool(torch.cuda.is_bf16_supported())
    return False


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "xpu" and hasattr(torch, "xpu"):
        torch.xpu.synchronize()


def empty_cache(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "xpu" and hasattr(torch, "xpu"):
        torch.xpu.empty_cache()
