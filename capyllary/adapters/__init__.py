"""Solver adapters.  Currently scikit-fem (optional dependency).

The adapter marshals core laws to quadrature points and assembles forms; it
holds no physics.  scikit-fem is imported lazily inside :mod:`.skfem`.
"""

from __future__ import annotations

__all__ = ["skfem", "adjoint", "coupled", "poromechanics"]


def __getattr__(name):
    # Lazy submodule access so `import capyllary.adapters` doesn't require skfem.
    if name in __all__:
        import importlib

        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(name)
