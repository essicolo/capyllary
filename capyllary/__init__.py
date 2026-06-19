"""capyllary — differentiable constitutive laws for unsaturated hydromechanics.

Pure, single-backend (numpy), compositional (ilr) constitutive laws for coupled
unsaturated flow, poromechanics and compositional transport, designed for
adjoint-based inverse problems and browser (Pyodide) deployment.

Layout (see the project spec):

* :mod:`capyllary.core`      — pure laws (numpy-API only; no solver, no AD)
* :mod:`capyllary.backends`  — array-namespace dispatch + the dual-number AD engine
* :mod:`capyllary.adapters`  — scikit-fem marshalling (optional dep)
* :mod:`capyllary.validate`  — gradient checks and analytic/oracle validation

The core imports nothing beyond numpy; only the adapters reach for scipy/skfem,
and only on demand.
"""

from __future__ import annotations

from . import backends, core

__version__ = "0.1.0"

__all__ = ["core", "backends", "model", "__version__"]


def __getattr__(name):
    # Lazy: importing `capyllary.model` pulls the adapters (numpy/scipy only;
    # skfem stays lazy), so keep it off the bare `import capyllary` path.
    if name == "model":
        from . import model as _model

        return _model
    raise AttributeError(name)
