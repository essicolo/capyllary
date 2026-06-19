r"""Search for the **critical** (minimum-FS) slip surface by optimisation.

The surface is parametrised by its entry ``x``, its length, and a few interior
*depths below ground* (:func:`~capyllary.stability.surface.from_depths`).  The
factor of safety of a surface is a black box (Janbu slices, or the FE
stress-based functional), so a global, derivative-free optimiser is the right
tool: :func:`scipy.optimize.differential_evolution` explores the multi-modal
landscape, then a local ``Nelder-Mead`` polish sharpens the minimum.  With a few
interior depth nodes the critical surface is free to be **non-circular**.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .surface import SlipSurface, from_depths

__all__ = ["StabilityResult", "optimize_surface"]

_INVALID = 1e3   # penalty returned for a kinematically invalid surface


@dataclass
class StabilityResult:
    """Outcome of a critical-surface search."""

    fs: float
    surface: SlipSurface
    method: str
    nfev: int
    message: str = ""

    def __repr__(self):
        return (f"StabilityResult(method={self.method!r}, fs={self.fs:.3f}, "
                f"nfev={self.nfev})")


def optimize_surface(ground, x_bounds, fs_of_surface, *, n_nodes=3,
                     depth_bounds=(0.2, 6.0), min_length=2.0, method="janbu",
                     seed=0, popsize=18, maxiter=60, polish=True, smoothness=0.5):
    r"""Minimise the factor of safety over admissible slip surfaces.

    Parameters
    ----------
    ground
        Callable ``x -> ground elevation``.
    x_bounds
        ``(x_lo, x_hi)`` range the entry/exit may span (the slope face).
    fs_of_surface
        Callable ``SlipSurface -> FS`` (e.g. a Janbu or FE-stress functional).
    n_nodes
        Number of interior depth control nodes.  3 gives a smooth, possibly
        asymmetric surface; raise it (with a lower ``smoothness``) for genuinely
        wavy surfaces, e.g. following a weak layer.
    depth_bounds, min_length
        Bounds on the interior depths [m] and the minimum entry->exit length [m].
    smoothness
        Weight of a roughness penalty on the depth profile's high-frequency
        curvature.  It suppresses non-physical zig-zags (which can otherwise
        "game" the FE stress functional by threading low-shear directions)
        without forbidding gentle, genuine waviness.

    Returns
    -------
    :class:`StabilityResult` with the critical FS and surface.
    """
    from scipy.optimize import differential_evolution, minimize

    x_lo, x_hi = float(x_bounds[0]), float(x_bounds[1])
    d_lo, d_hi = depth_bounds
    span = x_hi - x_lo
    # variables: [x_entry, length, d_1, ..., d_n]
    bounds = [(x_lo, x_hi - min_length), (min_length, span)]
    bounds += [(d_lo, d_hi)] * n_nodes
    ndim = len(bounds)

    # Seed the population so DE always starts with *admissible* surfaces (random
    # deep/steep/short trials mostly hit the kinematic guards, leaving a flat
    # penalty landscape DE cannot climb).  Deterministic anchors that span the
    # slope face at a moderate depth are guaranteed to have a net driving force,
    # so at least one valid member always exists regardless of ``seed``; the rest
    # are shallow random trials DE evolves outward from.
    d_mid = min(d_hi, 2.0)
    anchors = []
    for e_frac in (0.0, 0.15, 0.3):                    # entry along the face
        xe = x_lo + e_frac * span
        for l_frac in (1.0, 0.7):                      # span most/much of it
            ln = min(l_frac * span, x_hi - xe)
            if ln >= min_length:
                for dscale in (0.5, 1.0):
                    anchors.append([xe, ln] + [dscale * d_mid] * n_nodes)
    anchors = np.array(anchors)

    rng = np.random.default_rng(seed)
    n_rand = max(popsize, 2 * ndim, 15)
    rand = np.empty((n_rand, ndim))
    rand[:, 0] = rng.uniform(x_lo, x_hi - min_length, n_rand)           # x_entry
    rand[:, 1] = np.minimum(rng.uniform(min_length, span, n_rand),
                            x_hi - rand[:, 0])                          # length
    rand[:, 2:] = rng.uniform(d_lo, min(d_hi, 2.5), (n_rand, n_nodes))  # shallow
    init = np.vstack([anchors, rand])

    counter = {"n": 0}
    # Track the best *valid* surface across ALL evaluations, ranked by FS plus a
    # roughness penalty (below): a global optimiser can report a penalised
    # (invalid) candidate as "best", and the running minimum over all evaluations
    # is always at least as good — and always admissible.
    best = {"score": np.inf, "fs": np.inf, "surface": None}

    def build(v):
        return from_depths(ground, v[0], v[0] + v[1], v[2:])

    def roughness(depths):
        # high-frequency (sawtooth) curvature of the depth profile, normalised.
        # A smooth bowl has small, same-sign 2nd differences; a zig-zag has large
        # alternating ones, which sum-of-squares strongly separates.  Genuine
        # gentle waviness is barely touched; jagged stress-gaming paths are not.
        dfull = np.concatenate([[0.0], depths, [0.0]])
        return float(np.sum(np.diff(dfull, 2) ** 2)) / (d_hi ** 2)

    def objective(v):
        counter["n"] += 1
        x_exit = v[0] + v[1]
        if x_exit > x_hi:                      # exit past the slope face
            return _INVALID + (x_exit - x_hi)
        surf = build(v)
        if np.min(surf.y) < 0.0:               # surface dips below the toe (y=0)
            return _INVALID + abs(float(np.min(surf.y)))
        fs = fs_of_surface(surf)
        if np.isfinite(fs):
            score = fs + smoothness * roughness(v[2:])
            if score < best["score"]:
                best.update(score=score, fs=float(fs), surface=surf)
            return score
        return _INVALID

    result = differential_evolution(
        objective, bounds, seed=seed, init=init, maxiter=maxiter,
        tol=1e-4, mutation=(0.5, 1.0), recombination=0.7, polish=False)
    if polish:
        # bounded Nelder-Mead refinement from DE's reported optimum
        minimize(objective, result.x, method="Nelder-Mead", bounds=bounds,
                 options={"xatol": 1e-3, "fatol": 1e-4, "maxiter": 400})

    msg = "" if best["surface"] is not None else "no admissible surface found"
    return StabilityResult(
        fs=best["fs"], surface=best["surface"], method=method,
        nfev=counter["n"], message=msg)
