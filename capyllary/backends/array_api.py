"""Array-namespace dispatch for the backend-neutral core.

The whole ``capyllary.core`` is written against a small, explicit subset of the
NumPy Array API and accepts a keyword-only ``xp`` argument (default
:data:`numpy`).  That ``xp`` seam is the in-process **autodiff hook**: pass the
default ``numpy`` for the forward evaluation, or :data:`capyllary.backends.diff.dual`
to obtain forward-mode derivatives with no compiler.  Both run anywhere numpy
runs — including the browser (Pyodide).  There is a single numpy backend.
"""

from __future__ import annotations

import numpy as np

__all__ = ["get_namespace", "to_numpy"]


def get_namespace(name_or_module="numpy"):
    """Return an array namespace.

    Parameters
    ----------
    name_or_module
        Either a namespace object already (returned as-is — e.g. ``numpy`` or
        the dual-number namespace), or one of the strings ``"numpy"`` / ``"np"``.
    """
    if not isinstance(name_or_module, str):
        return name_or_module
    key = name_or_module.lower()
    if key in ("numpy", "np"):
        return np
    raise ValueError(f"unknown array namespace: {name_or_module!r}")


def to_numpy(x):
    """Best-effort conversion of an array to a numpy array."""
    return np.asarray(x)
