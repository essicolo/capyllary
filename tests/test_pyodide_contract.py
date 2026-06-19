"""Pyodide / WASM import contract.

capyllary targets browser (Pyodide) execution on a **single numpy backend**:
numpy + scipy + scikit-fem (all pure Python / Pyodide-available).  There is no
jax anywhere — not a dependency, not an optional extra, not a lazy import.  The
contract is therefore: importing ``capyllary`` and its ``core`` / ``model`` /
``adapters`` packages must never import ``jax`` (or other non-WASM, native-only
deps) at all.

These tests lock that invariant so a future change that reintroduces jax (or
adds any native-only top-level import) is caught immediately rather than at
deploy time.
"""

import importlib
import sys

import pytest


@pytest.fixture(autouse=True)
def _restore_modules():
    """Snapshot and restore ``capyllary.*`` in sys.modules.

    These tests deliberately delete and re-import capyllary to observe a clean
    import; without restoring, the re-imported modules define *new* class objects
    and later tests' ``isinstance`` / ``is`` checks (e.g. ``fam is VanGenuchten``)
    break.  Restore the original module objects afterwards.
    """
    saved = {k: v for k, v in sys.modules.items()
             if k == "capyllary" or k.startswith("capyllary.")}
    try:
        yield
    finally:
        for name in [k for k in sys.modules
                     if k == "capyllary" or k.startswith("capyllary.")]:
            del sys.modules[name]
        sys.modules.update(saved)


# Packages that make up the WASM-deployable surface.  Importing any of them
# (and thus their eager submodule imports) must not drag in jax.
WASM_TIER_MODULES = [
    "capyllary",
    "capyllary.core",
    "capyllary.core.retention",
    "capyllary.core.conductivity",
    "capyllary.core.pedotransfer",
    "capyllary.core.mechanics",
    "capyllary.core.transport",
    "capyllary.core.compositional",
    "capyllary.core.params",
    "capyllary.backends",
    "capyllary.backends.array_api",
    "capyllary.backends.diff",
    "capyllary.model",
    "capyllary.adapters",
    "capyllary.stability",
]

# Native-only / non-Pyodide packages that must not be import-time dependencies
# of the WASM tier.
FORBIDDEN = ["jax", "jaxlib", "numba", "torch", "tensorflow"]


def test_importing_wasm_tier_does_not_import_jax():
    # Drop anything already imported so we observe a clean import.
    for name in list(sys.modules):
        if name == "capyllary" or name.startswith("capyllary."):
            del sys.modules[name]
    for bad in FORBIDDEN:
        sys.modules.pop(bad, None)

    for mod in WASM_TIER_MODULES:
        importlib.import_module(mod)

    leaked = [bad for bad in FORBIDDEN if bad in sys.modules]
    assert not leaked, (
        f"WASM-tier import pulled in non-Pyodide packages: {leaked}. "
        "capyllary is single-backend numpy — jax (and other native-only deps) "
        "must not be imported anywhere."
    )


def test_core_only_needs_numpy_scipy():
    # The pure core must be importable with only numpy (+ scipy lazily); it must
    # not require scikit-fem at import time either (that is the fem/server tier).
    for name in list(sys.modules):
        if name.startswith("capyllary.core"):
            del sys.modules[name]
    sys.modules.pop("skfem", None)
    importlib.import_module("capyllary.core")
    assert "skfem" not in sys.modules, (
        "Importing capyllary.core pulled in scikit-fem; the pure core must not "
        "depend on the FEM adapter at import time."
    )
