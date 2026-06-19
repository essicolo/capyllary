r"""Boundary-condition API for the flow adapter.

Three kinds of condition on the water-pressure-head field :math:`\psi`, all
usable in transient problems and all carrying optionally **time-dependent**
data:

* :class:`DirichletBC` — prescribed head :math:`\psi = \psi_D` on a boundary.
* :class:`NeumannBC` — prescribed *outward* normal Darcy flux
  :math:`q_n = \mathbf q\cdot\mathbf n` (positive drains water out of the domain;
  use a negative value for infiltration).  Enters the weak residual as the
  natural boundary term :math:`\int_\Gamma q_n\,v\,\mathrm ds`.
* :class:`SeepageBC` — a *drainage / seepage face*: water may only cross where
  the pressure is positive.  Where :math:`\psi > \psi_\text{thr}` the node is
  saturated and drains freely (acts as Dirichlet :math:`\psi = \psi_\text{thr}`,
  outflow only); where :math:`\psi \le \psi_\text{thr}` it is closed (no-flow).
  This unilateral condition is resolved by an active-set iteration in the
  solver.

A condition's ``where`` is a predicate on coordinates ``x`` (shape
``(dim, n)``), exactly like ``skfem``'s ``get_dofs`` / ``facets_satisfying``.
Its data (``value`` / ``flux``) is a scalar, a callable ``t -> scalar``, or a
callable ``(x, t) -> array`` for spatially-varying, time-dependent data.

These are *adapter* objects (they touch the mesh); the core stays untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

__all__ = [
    "DirichletBC",
    "NeumannBC",
    "SeepageBC",
    "eval_bc_data",
    "resolve_dofs",
]

# a coordinate predicate, e.g. ``lambda x: np.isclose(x[0], 1.0)``
Where = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class DirichletBC:
    """Prescribed head on the boundary selected by ``where``."""

    where: Where
    value: float | Callable = 0.0


@dataclass(frozen=True)
class NeumannBC:
    """Prescribed outward normal Darcy flux on ``where`` (positive = outflow)."""

    where: Where
    flux: float | Callable = 0.0


@dataclass(frozen=True)
class SeepageBC:
    """Drainage / seepage face on ``where``.

    Water crosses only where ``psi > threshold`` (then ``psi`` is pinned to
    ``threshold`` and may only drain out); elsewhere on the face it is no-flow.
    """

    where: Where
    threshold: float = 0.0


def eval_bc_data(data, x, t):
    """Evaluate scalar / ``t``-callable / ``(x, t)``-callable BC data.

    Returns whatever the data produces (scalar or array); the caller broadcasts.
    """
    if callable(data):
        try:
            return data(x, t)
        except TypeError:
            return data(t)
    return data


def resolve_dofs(basis, where) -> np.ndarray:
    """Return the sorted dof indices on the boundary selected by ``where``."""
    return np.unique(basis.get_dofs(where).flatten())
