"""Preload the pip-installed CUDA runtime for ONNX Runtime's CUDA provider.

The GPU build of ONNX Runtime (1.32 generation, CUDA 13) links its CUDA
provider against ``libcudart``, ``libcublas``, ``libcublasLt``, ``libcurand``
and cuDNN 9. The ``gpu`` extra installs those as ordinary PyPI wheels
(``nvidia-cuda-runtime``, ``nvidia-cublas``, ``nvidia-curand``,
``nvidia-cudnn-cu13``), but their ``.so`` files land under
``site-packages/nvidia/.../lib`` — directories the dynamic loader never
searches. Loading each library into the process with ``RTLD_GLOBAL`` before
ONNX Runtime is imported puts every SONAME in the global namespace, so the
provider's ``dlopen`` resolves them without ``LD_LIBRARY_PATH``, a system
CUDA toolkit, or copying files anywhere. (torch preloads its own CUDA deps
the same way; the ``libcublasLt``-before-``libcublas`` ordering below is
torch's, for the same reason.)

Everything here is best-effort: a missing or unloadable library is skipped
and ONNX Runtime falls back to CPU exactly as before.
"""

from __future__ import annotations

import ctypes
import glob
import logging
import os
import sys
from pathlib import Path

log = logging.getLogger(__name__)

# SONAMEs the CUDA execution provider links against, in load order: cudart
# first (the others may depend on it), then libcublasLt before libcublas —
# libcublas would otherwise bind a mismatched system libcublasLt through its
# RUNPATH (the ordering torch mandates for the same reason).
_CORE_LIBS = (
    "libcudart.so.13",
    "libcublasLt.so.13",
    "libcublas.so.13",
    "libcurand.so.10",
)

# cuDNN 9 splits into many component libraries that the umbrella loads on
# demand; preload every one we find so those lookups hit already-loaded
# objects instead of searching the (unsearchable) wheel directories.
_CUDNN_GLOB = "libcudnn*.so*"


def _lib_dirs() -> list[Path]:
    """Every ``nvidia/*/lib`` and ``nvidia/cu*/lib`` directory on ``sys.path``.

    Both layouts occur in the wild — per-package (``nvidia/cublas/lib``) and
    the flat CUDA 13 one (``nvidia/cu13/lib``); torch globs for the same two.
    """
    dirs: list[Path] = []
    for entry in sys.path:
        if not entry:
            continue
        base = Path(entry)
        for pattern in ("nvidia/*/lib", "nvidia/cu*/lib"):
            dirs.extend(sorted(base.glob(pattern)))
    return [d for d in dirs if d.is_dir()]


def _find(lib_name: str) -> Path | None:
    for lib_dir in _lib_dirs():
        matches = sorted(lib_dir.glob(lib_name))
        if not matches:
            # Only the versioned file present (same SONAME, so the loader
            # resolves dependents against it just the same).
            matches = sorted(lib_dir.glob(lib_name + "*"))
        if matches:
            return matches[0]
    return None


def _cudnn_libs() -> list[Path]:
    """All cuDNN component libraries, deduplicated by resolved path."""
    seen: set[str] = set()
    libs: list[Path] = []
    for lib_dir in _lib_dirs():
        for path in sorted(lib_dir.glob(_CUDNN_GLOB)):
            resolved = os.path.realpath(path)
            if resolved not in seen:
                seen.add(resolved)
                libs.append(path)
    return libs


def preload() -> list[str]:
    """Load every CUDA runtime library we can find; return the file names.

    A no-op off Linux or when the wheels are not installed (CPU-only
    installs); call it before the first ONNX Runtime CUDA session.
    """
    if not sys.platform.startswith("linux"):
        return []
    candidates: list[Path | None] = [_find(name) for name in _CORE_LIBS]
    candidates.extend(_cudnn_libs())
    loaded: list[str] = []
    for path in candidates:
        if path is None:
            continue
        try:
            ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
        except OSError as exc:
            log.debug("csai: skipped preload of %s: %s", path, exc)
            continue
        loaded.append(path.name)
    if loaded:
        log.info("csai: preloaded CUDA runtime for ONNX Runtime: %s", ", ".join(loaded))
    return loaded