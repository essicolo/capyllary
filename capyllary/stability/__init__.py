r"""Slope stability — critical slip surface by limit equilibrium *and* FE stress.

A small, general API (not a notebook hack): build a strength model, then search
for the **critical** (minimum factor-of-safety) slip surface — free to be
non-circular — by two independent methods:

* ``method="janbu"`` — Janbu's simplified method of slices (limit equilibrium),
  using the pore-pressure field from a flow :class:`~capyllary.model.model.Solution`;
* ``method="fem"`` — the FE stress-based method: an elastic self-weight stress
  field gives the normal/shear stress on each trial surface directly.

Their agreement on the critical FS is the cross-validation.

    from capyllary.stability import MohrCoulomb, critical_surface, pore_pressure_from_solution

    u = pore_pressure_from_solution(flow_solution)
    strength = MohrCoulomb(c=8e3, phi=26.0, gamma=19e3)
    lem = critical_surface(domain, strength, pore_pressure=u, method="janbu",
                           x_bounds=(4, 12))
    fem = critical_surface(domain, strength, pore_pressure=u, method="fem",
                           x_bounds=(4, 12))
    lem.fs, lem.surface          # critical FS and the (possibly wavy) surface
"""

from __future__ import annotations

import numpy as np

from .fem import elastic_stress_field, fem_functional, fem_stress_fs
from .search import StabilityResult, optimize_surface
from .slices import janbu_fs
from .strength import MohrCoulomb
from .surface import SlipSurface, circular, from_depths

__all__ = [
    "MohrCoulomb",
    "SlipSurface", "from_depths", "circular",
    "janbu_fs",
    "elastic_stress_field", "fem_stress_fs", "fem_functional",
    "StabilityResult", "optimize_surface",
    "pore_pressure_from_solution",
    "critical_surface",
]


def pore_pressure_from_solution(solution, *, gamma_w=9810.0):
    r"""A callable ``(x, y) -> u`` [Pa] from a flow solution's head field.

    ``u = gamma_w * psi`` interpolated from the solved nodal head; points
    outside the mesh return 0.
    """
    from scipy.interpolate import LinearNDInterpolator

    interp = LinearNDInterpolator(np.asarray(solution.coords).T,
                                  np.asarray(solution.head))

    def u(x, y):
        return gamma_w * np.nan_to_num(interp(x, y), nan=0.0)

    return u


def critical_surface(domain, strength, *, pore_pressure=None, ground=None,
                     x_bounds=None, method="janbu", n_nodes=3,
                     E=2.0e7, nu=0.3, **opt_kw):
    r"""Find the critical slip surface and its factor of safety.

    Parameters
    ----------
    domain
        A 2-D domain (provides the mesh and, for ``LayeredSection``, the ground
        surface via ``.surface``).
    strength
        A :class:`MohrCoulomb` model.
    pore_pressure
        Callable ``(x, y) -> u`` [Pa] (e.g. :func:`pore_pressure_from_solution`).
    ground
        Ground-surface callable; defaults to ``domain.surface`` when present.
    x_bounds
        ``(x_lo, x_hi)`` range for the entry/exit; defaults to the mesh extent.
    method
        ``"janbu"`` (slices) or ``"fem"`` (FE stress-based).
    E, nu
        Elastic constants for the FE stress field (``method="fem"`` only).
    **opt_kw
        Forwarded to :func:`~capyllary.stability.search.optimize_surface`
        (``n_nodes``, ``depth_bounds``, ``seed``, ``maxiter``, ...).

    Returns
    -------
    :class:`~capyllary.stability.search.StabilityResult`.
    """
    if ground is None:
        ground = getattr(domain, "surface", None)
    if ground is None:
        raise ValueError("no ground surface; pass ground=callable")
    if x_bounds is None:
        x = np.asarray(domain.mesh.p[0])
        x_bounds = (float(x.min()), float(x.max()))

    if method == "janbu":
        def fs_of(surf):
            return janbu_fs(surf, ground, strength, pore_pressure)
    elif method == "fem":
        fs_of = fem_functional(domain, strength, pore_pressure, E=E, nu=nu)
    else:
        raise ValueError(f"unknown method {method!r} (use 'janbu' or 'fem')")

    return optimize_surface(ground, x_bounds, fs_of, n_nodes=n_nodes,
                            method=method, **opt_kw)
