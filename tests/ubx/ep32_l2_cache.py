"""Cache preparation primitives for the EP32 L2 diagnostic runner.

Adapted from the reference cache-flush engineering library
(https://gitcode.com/LiuZonggu/moe-comm-bench, commit
100381f53e30b846cfb49718b06a0d3d80049fd8, src/moe_comm_bench/cache):
  * L2CacheFlusher   : capacity-fill L2 flush with unrelated data
  * L2ActivationLoader: read a live activation tensor into L2
  * ICacheFlusher    : 64 KiB (16384 NOP) ICache refresh kernel

The device kernels live in libspot_cache_flush.so built from that project's
scripts/build_cache_flush.sh. Nothing here changes the measured Combine kernel.
"""

import ctypes
import hashlib
import os
from typing import Any, Dict

ACL_RT_CMO_TYPE_PREFETCH = 0
ACL_MEMCPY_DEVICE_TO_DEVICE = 3
L2_CACHE_BYTES_FALLBACK = 192 * 1024 * 1024
L2_CACHE_LINE_BYTES = 512


def load_acl_runtime():
    """Load the ACL runtime that provides aclrtCmoAsync/aclrtMemcpyAsync."""
    candidates = ["libascendcl.so"]
    home = os.environ.get("ASCEND_HOME_PATH")
    if home:
        candidates.append(os.path.join(home, "lib64", "libascendcl.so"))
    import glob

    candidates += sorted(glob.glob("/usr/local/Ascend/ascend-toolkit/latest/lib64/libascendcl.so"))
    candidates += sorted(glob.glob("/usr/local/Ascend/cann-*/lib64/libascendcl.so"))
    errors = []
    for cand in candidates:
        try:
            lib = ctypes.CDLL(cand)
            _ = lib.aclrtCmoAsync
            return lib
        except (OSError, AttributeError) as exc:
            errors.append(f"{cand}: {exc}")
    raise RuntimeError("Cannot load libascendcl(aclrtCmoAsync): " + "; ".join(errors))


def resolve_device_cache_info(local_rank):
    import torch_npu

    props = torch_npu.npu.get_device_properties(local_rank)
    aic_count = int(getattr(props, "cube_core_num", 0) or 24)
    l2_cache_bytes = int(getattr(props, "L2_cache_size", 0) or 0)
    return aic_count, l2_cache_bytes


class L2CacheFlusher:
    """Capacity-fill L2 flush with data unrelated to the measured operator."""

    def __init__(self, lib_path: str, device, l2_bytes: int = 0, aic_count: int = 0):
        import torch
        import torch_npu

        if not os.path.isfile(lib_path):
            raise FileNotFoundError(f"cache flush library not found: {lib_path}")
        device_index = getattr(device, "index", None)
        if device_index is None:
            device_index = torch_npu.npu.current_device()
        props = torch_npu.npu.get_device_properties(device_index)
        if aic_count <= 0:
            aic_count = int(getattr(props, "cube_core_num", 0) or 0)
        if l2_bytes <= 0:
            l2_bytes = int(getattr(props, "L2_cache_size", 0) or 0)
        if l2_bytes <= 0:
            l2_bytes = L2_CACHE_BYTES_FALLBACK
        if aic_count <= 0:
            raise RuntimeError("Cannot determine AIC core count")

        self.l2_bytes = int(l2_bytes)
        self.aic_count = int(aic_count)
        per_core = (self.l2_bytes + self.aic_count - 1) // self.aic_count
        per_core = ((per_core + L2_CACHE_LINE_BYTES - 1) // L2_CACHE_LINE_BYTES
                    * L2_CACHE_LINE_BYTES)
        self.buffer_bytes = per_core * self.aic_count
        self.source = torch.empty(self.buffer_bytes, dtype=torch.uint8, device=device)
        self.destination = torch.empty_like(self.source)
        self.cmo = torch.empty_like(self.source)

        self.lib_path = os.path.abspath(lib_path)
        self.library = ctypes.CDLL(self.lib_path)
        self._read_fn = self.library.spot_l2_read_flush
        self._read_fn.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int32]
        self._read_fn.restype = ctypes.c_int32
        with open(self.lib_path, "rb") as stream:
            self.library_sha256 = hashlib.sha256(stream.read()).hexdigest()
        self.acl = load_acl_runtime()
        self._memcpy_fn = self.acl.aclrtMemcpyAsync
        self._memcpy_fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
                                    ctypes.c_size_t, ctypes.c_int32, ctypes.c_void_p]
        self._memcpy_fn.restype = ctypes.c_int32
        self._cmo_fn = self.acl.aclrtCmoAsync
        self._cmo_fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int32, ctypes.c_void_p]
        self._cmo_fn.restype = ctypes.c_int32

    def __call__(self) -> None:
        import torch_npu

        stream = int(torch_npu.npu.current_stream().npu_stream)
        rc = self._read_fn(int(self.source.data_ptr()), self.buffer_bytes, stream, self.aic_count)
        if rc != 0:
            raise RuntimeError(f"spot_l2_read_flush failed: {rc}")
        rc = self._memcpy_fn(ctypes.c_void_p(self.destination.data_ptr()),
                             ctypes.c_size_t(self.buffer_bytes),
                             ctypes.c_void_p(self.source.data_ptr()),
                             ctypes.c_size_t(self.buffer_bytes),
                             ACL_MEMCPY_DEVICE_TO_DEVICE, ctypes.c_void_p(stream))
        if rc != 0:
            raise RuntimeError(f"aclrtMemcpyAsync(D2D) failed: {rc}")
        rc = self._cmo_fn(ctypes.c_void_p(self.cmo.data_ptr()), ctypes.c_size_t(self.buffer_bytes),
                          ACL_RT_CMO_TYPE_PREFETCH, ctypes.c_void_p(stream))
        if rc != 0:
            raise RuntimeError(f"aclrtCmoAsync(PREFETCH) failed: {rc}")

    def metadata(self) -> Dict[str, Any]:
        return {
            "mode": "l2_fill_flush",
            "steps": ["aic_512B_read", "d2d_copy", "cmo_prefetch"],
            "l2_cache_bytes": self.l2_bytes,
            "buffer_bytes": self.buffer_bytes,
            "buffer_num": 3,
            "aic_count": self.aic_count,
            "read_granularity_bytes": L2_CACHE_LINE_BYTES,
            "library": self.lib_path,
            "library_sha256": self.library_sha256,
        }


class L2ActivationLoader:
    """Read live activation tensors into L2 after the flush."""

    def __init__(self, lib_path: str, device, tensors, aic_count: int = 0):
        import torch
        import torch_npu

        if not os.path.isfile(lib_path):
            raise FileNotFoundError(f"cache flush library not found: {lib_path}")
        device_index = getattr(device, "index", None)
        if device_index is None:
            device_index = torch_npu.npu.current_device()
        if aic_count <= 0:
            props = torch_npu.npu.get_device_properties(device_index)
            aic_count = int(getattr(props, "cube_core_num", 0) or 0)
        if aic_count <= 0:
            raise RuntimeError("Cannot determine AIC core count")
        self.aic_count = int(aic_count)
        self.items = []
        for name, tensor in tensors:
            if not isinstance(tensor, torch.Tensor):
                continue
            if not tensor.is_contiguous():
                raise ValueError(f"activation tensor {name} must be contiguous")
            nbytes = int(tensor.numel() * tensor.element_size())
            if nbytes <= 0:
                continue
            self.items.append((name, int(tensor.data_ptr()), nbytes))
        self.lib_path = os.path.abspath(lib_path)
        self.library = ctypes.CDLL(self.lib_path)
        self._load_fn = self.library.spot_l2_load
        self._load_fn.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int32]
        self._load_fn.restype = ctypes.c_int32
        with open(self.lib_path, "rb") as stream:
            self.library_sha256 = hashlib.sha256(stream.read()).hexdigest()

    def __call__(self) -> None:
        import torch_npu

        stream = int(torch_npu.npu.current_stream().npu_stream)
        for name, ptr, nbytes in self.items:
            rc = self._load_fn(ptr, nbytes, stream, self.aic_count)
            if rc != 0:
                raise RuntimeError(f"spot_l2_load({name}) failed: {rc}")

    def metadata(self) -> Dict[str, Any]:
        return {
            "mode": "l2_activation_load",
            "steps": ["aic_512B_read"],
            "tensors": [{"name": name, "bytes": nbytes} for name, _, nbytes in self.items],
            "total_bytes": sum(nbytes for _, _, nbytes in self.items),
            "aic_count": self.aic_count,
            "read_granularity_bytes": L2_CACHE_LINE_BYTES,
            "library": self.lib_path,
            "library_sha256": self.library_sha256,
        }


class ICacheFlusher:
    """64 KiB NOP kernel (16384 NOP, MIX_AIC_1_2) used for ICache refresh."""

    def __init__(self, lib_path: str, sink, aic_count: int, l2_cache_bytes: int = 0):
        import torch

        if not os.path.isfile(lib_path):
            raise FileNotFoundError(f"cache flush library not found: {lib_path}")
        if not isinstance(sink, torch.Tensor) or sink.dtype != torch.uint8:
            raise ValueError("sink must be a uint8 NPU tensor")
        self.lib_path = os.path.abspath(lib_path)
        self.sink = sink
        self.aic_count = int(aic_count)
        self.l2_cache_bytes = int(l2_cache_bytes)
        self.library = ctypes.CDLL(self.lib_path)
        self._fn = self.library.spot_icache_flush
        self._fn.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int32]
        self._fn.restype = ctypes.c_int32
        with open(self.lib_path, "rb") as stream:
            self.library_sha256 = hashlib.sha256(stream.read()).hexdigest()

    def __call__(self) -> None:
        import torch_npu

        stream = torch_npu.npu.current_stream().npu_stream
        rc = self._fn(int(self.sink.data_ptr()), int(stream), self.aic_count)
        if rc != 0:
            raise RuntimeError(f"spot_icache_flush failed: {rc}")

    def metadata(self) -> Dict[str, Any]:
        return {
            "mode": "nop_64k_icache_flush",
            "library": self.lib_path,
            "library_sha256": self.library_sha256,
            "nop_instructions": 16 * 1024,
            "nop_bytes": 64 * 1024,
            "task_type": "MIX_AIC_1_2",
            "block_dim": self.aic_count,
            "l2_cache_bytes": self.l2_cache_bytes,
        }
