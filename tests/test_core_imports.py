"""The core must import and run with only numpy/scipy (WASM/Pyodide contract)."""

import builtins
import sys

import numpy as np


def test_core_imports_without_jax_or_skfem(monkeypatch):
    # Simulate an environment where jax and skfem are unimportable.
    prefixes = {"jax", "jaxlib", "skfem", "capyllary"}
    # Snapshot the real modules so we can restore exact class identities after
    # the test — otherwise a fresh re-import later in the session would create
    # new skfem/capyllary classes and break isinstance checks in other tests.
    saved = {k: v for k, v in sys.modules.items() if k.split(".")[0] in prefixes}

    real_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.split(".")[0] in {"jax", "jaxlib", "skfem"}:
            raise ImportError(f"blocked {name}")
        return real_import(name, *args, **kwargs)

    try:
        for mod in list(sys.modules):
            if mod.split(".")[0] in prefixes:
                sys.modules.pop(mod, None)
        monkeypatch.setattr(builtins, "__import__", guarded)

        import capyllary
        from capyllary.core import retention

        se = retention.vg_effective_saturation(np.array([-1.0, -0.1]), 2.0, 1.6)
        assert np.all((se > 0) & (se <= 1))
        assert capyllary.__version__
    finally:
        for mod in list(sys.modules):
            if mod.split(".")[0] in prefixes:
                sys.modules.pop(mod, None)
        sys.modules.update(saved)
