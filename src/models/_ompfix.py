"""macOS arm64 OpenMP shim for LightGBM — import this BEFORE importing lightgbm.

The LightGBM arm64 wheel links ``@rpath/libomp.dylib`` and bakes only two rpaths
into ``lib_lightgbm.dylib``: ``/opt/homebrew/opt/libomp/lib`` and
``/opt/local/lib/libomp``. On a Mac whose Homebrew lives at the Intel prefix
(``/usr/local``) — or with no Homebrew libomp at all — neither path exists and the
import dies with "Library not loaded: @rpath/libomp.dylib".

Two approaches that do NOT work, for the record:
  * mutating ``DYLD_LIBRARY_PATH`` from Python — dyld reads it once at process
    start, before any Python runs, so an in-process edit is too late;
  * ``ctypes.CDLL(libomp, RTLD_GLOBAL)`` preload — dyld resolves ``@rpath`` deps
    by PATH, not by consulting already-loaded symbols, so the path lookup still
    fails.

What does work, self-contained in the venv: add ``@loader_path`` as an rpath on
``lib_lightgbm.dylib`` and drop a matching arm64 ``libomp.dylib`` (vendored by
torch / scikit-learn in the same venv) right next to it. Then ``@rpath`` resolves
to the sibling copy. We do this lazily and idempotently on import, so a fresh
``uv pip install`` self-heals with no Homebrew dependency and nothing to export in
the shell. No-op on non-Darwin platforms or when LightGBM already imports.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

_done = False


def _vendored_libomp() -> Path | None:
    """A matching arm64 libomp.dylib shipped by torch or scikit-learn here."""
    for mod in ("torch", "sklearn"):
        try:
            pkg = __import__(mod)
        except Exception:  # noqa: BLE001 — optional; just skip if unimportable
            continue
        base = Path(pkg.__file__).resolve().parent
        for sub in ("lib", ".dylibs"):  # torch -> lib/, sklearn -> .dylibs/
            cand = base / sub / "libomp.dylib"
            if cand.exists():
                return cand
    return None


def _lightgbm_lib_dir() -> Path | None:
    try:
        import lightgbm  # noqa: F401 — only need its install location
    except OSError:
        # Import raised because the C lib failed to load — locate it via spec so
        # we can still patch it. The package dir imports fine; only the dlopen of
        # lib_lightgbm.dylib (deferred into lightgbm.basic) fails.
        import importlib.util

        spec = importlib.util.find_spec("lightgbm")
        if spec is None or not spec.submodule_search_locations:
            return None
        pkg_dir = Path(next(iter(spec.submodule_search_locations)))
    except Exception:  # noqa: BLE001
        return None
    else:
        pkg_dir = Path(lightgbm.__file__).resolve().parent
    lib_dir = pkg_dir / "lib"
    return lib_dir if (lib_dir / "lib_lightgbm.dylib").exists() else None


def _has_loader_path_rpath(dylib: Path) -> bool:
    try:
        out = subprocess.run(
            ["otool", "-l", str(dylib)], capture_output=True, text=True, check=True
        ).stdout
    except Exception:  # noqa: BLE001 — otool absent / failed; assume not present
        return False
    return "@loader_path" in out


def ensure_libomp() -> bool:
    """Make LightGBM's @rpath/libomp.dylib resolvable, in-venv (macOS only).

    Returns True on success / not-needed, False if it could not be repaired.
    Idempotent: re-running after a successful patch is a no-op.
    """
    global _done
    if sys.platform != "darwin" or _done:
        return True

    lib_dir = _lightgbm_lib_dir()
    if lib_dir is None:
        return False
    dylib = lib_dir / "lib_lightgbm.dylib"

    # 1) sibling libomp.dylib
    sibling = lib_dir / "libomp.dylib"
    if not sibling.exists():
        src = _vendored_libomp()
        if src is None:
            return False
        shutil.copy2(src, sibling)

    # 2) @loader_path rpath so @rpath/libomp.dylib finds the sibling
    if not _has_loader_path_rpath(dylib):
        try:
            subprocess.run(
                ["install_name_tool", "-add_rpath", "@loader_path", str(dylib)],
                capture_output=True,
                check=True,
            )
        except Exception:  # noqa: BLE001 — install_name_tool missing / failed
            return False

    _done = True
    return True


ensure_libomp()
