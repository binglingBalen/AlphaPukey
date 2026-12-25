"""Contiguous CPU tensors only. CpuNet is frozen for one rollout."""
import ctypes as C
import os
from pathlib import Path

os.environ["MKL_THREADING_LAYER"] = "SEQUENTIAL"
os.environ.setdefault("RAYON_NUM_THREADS", "20")
from device_utils import setup_runtime_dlls, resolve_device, is_accel, sync_device, empty_cache, supports_bf16
setup_runtime_dlls()
import torch
from v4_model import OBS_DIM, NUM_ACTIONS

ROOT = Path(__file__).resolve().parent


def load_cpu():
    lib = C.CDLL(str(ROOT / 'target/release/v4_bridge.dll'))
    ptr = C.c_void_p
    lib.v4_from_bytes.argtypes = [C.c_void_p, C.c_size_t]
    lib.v4_from_bytes.restype = C.c_void_p
    lib.v4_checksum.argtypes = [C.c_void_p, C.c_size_t]
    lib.v4_checksum.restype = C.c_uint64
    lib.v4_load.argtypes = [C.c_char_p]
    lib.v4_load.restype = ptr
    lib.v4_save.argtypes = [ptr, C.c_char_p]
    lib.v4_drop.argtypes = [ptr]
    lib.v4_batch.argtypes = [ptr, C.c_size_t, ptr, ptr, ptr, ptr]
    lib.v4_states.argtypes = [C.c_size_t, ptr, ptr]
    lib.v4_blas_backend.argtypes = [C.c_char_p, C.c_size_t]
    for name in ("v4_batch", "v4_states", "v4_drop"):
        getattr(lib, name).restype = None
    name = C.create_string_buffer(64)
    lib.v4_blas_backend.restype = C.c_size_t
    lib.v4_blas_backend(name, 63)
    if name.value != b"win-mkl-avx2":
        raise RuntimeError(f"MKL required, got {name.value!r}")
    return lib


def states(n):
    x = torch.empty(n, OBS_DIM)
    m = torch.empty(n, NUM_ACTIONS, dtype=torch.bool)
    load_cpu().v4_states(n, x.data_ptr(), m.data_ptr())
    if not m.any(-1).all():
        raise ValueError("empty legal mask")
    return x, m


class CpuNet:
    def __init__(self, path):
        self.lib = load_cpu()
        if isinstance(path, bytearray):
            self.handle = self.lib.v4_from_bytes(C.addressof(C.c_char.from_buffer(path)), len(path))
        else:
            self.handle = self.lib.v4_load(os.fsencode(path))
        if not self.handle:
            raise ValueError("invalid PUKEYWT2 payload")

    def close(self):
        if self.handle:
            self.lib.v4_drop(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __call__(self, x, mask=None):
        n = len(x)
        if not self.handle or n == 0 or x.shape != (n, OBS_DIM) or x.dtype != torch.float32 or not x.is_contiguous() or x.device.type != "cpu":
            raise ValueError("expected live CpuNet and contiguous CPU float32 [N,408]")
        rows = torch.empty(n, 6)
        lp = None
        if mask is not None:
            if mask.device.type != "cpu" or mask.dtype != torch.bool or mask.shape != (n, NUM_ACTIONS) or not mask.is_contiguous():
                raise ValueError("expected contiguous CPU bool [N,48]")
            lp = torch.empty(n, NUM_ACTIONS)
        self.lib.v4_batch(self.handle, n, x.data_ptr(), mask.data_ptr() if mask is not None else None,
                          lp.data_ptr() if lp is not None else None, rows.data_ptr())
        return lp, rows
