"""Slip-surface representation — a *general* (not necessarily circular) curve.

A :class:`SlipSurface` is just a monotone-in-``x`` polyline ``y(x)`` from an
entry point to an exit point.  Two builders cover the search space:

* :func:`from_depths` — the parametrisation the optimiser drives: entry/exit
  plus a few interior *depths below the ground*, interpolated into a smooth
  curve.  With enough interior nodes the critical surface is free to be **wavy**,
  not just circular.
* :func:`circular` — a circular arc, handy as an initial guess or a baseline.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["SlipSurface", "from_depths", "circular"]


@dataclass(frozen=True)
class SlipSurface:
    """A slip surface as a polyline ``(x, y)`` with increasing ``x``."""

    x: np.ndarray
    y: np.ndarray

    def __call__(self, xq):
        """Surface elevation at ``xq`` (linear interpolation between nodes)."""
        return np.interp(np.asarray(xq, dtype=float), self.x, self.y)

    @property
    def x_entry(self) -> float:
        return float(self.x[0])

    @property
    def x_exit(self) -> float:
        return float(self.x[-1])


def from_depths(ground, x_entry, x_exit, depths, *, n=None):
    r"""Build a slip surface that daylights at ``x_entry`` / ``x_exit``.

    ``depths`` are the (positive) vertical drops *below the ground surface* at
    equally spaced interior stations; the surface meets the ground (depth 0) at
    both ends.  A monotone (PCHIP-style) interpolation through
    ``[0, *depths, 0]`` gives a smooth, non-self-intersecting curve.

    ``ground`` is a callable ``x -> ground elevation``.
    """
    depths = np.asarray(depths, dtype=float)
    k = depths.size
    xn = np.linspace(x_entry, x_exit, k + 2)
    dn = np.concatenate([[0.0], depths, [0.0]])
    xs = np.linspace(x_entry, x_exit, n if n is not None else max(40, 8 * (k + 1)))
    # smooth interpolation of the depth profile (cubic if available, else linear)
    try:
        from scipy.interpolate import PchipInterpolator
        depth = PchipInterpolator(xn, dn)(xs)
    except Exception:  # pragma: no cover - scipy always present in practice
        depth = np.interp(xs, xn, dn)
    depth = np.maximum(depth, 0.0)
    return SlipSurface(xs, ground(xs) - depth)


def circular(ground, xc, yc, R, x_entry, x_exit, *, n=60):
    """A circular slip arc (centre ``(xc, yc)``, radius ``R``) as a baseline."""
    xs = np.linspace(x_entry, x_exit, n)
    ys = yc - np.sqrt(np.maximum(R ** 2 - (xs - xc) ** 2, 0.0))
    return SlipSurface(xs, ys)
