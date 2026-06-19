r"""Composable geometric regions — the primitive boundary-selection algebra.

A :class:`Region` is a coordinate predicate ``x -> bool[]`` (``x`` of shape
``(dim, n)``) wrapped so it composes with set operators ``& | ~``.  It is the
lower-level primitive every boundary tag is built from: the declarative domains
(:mod:`capyllary.model.domains`) and the :class:`~capyllary.model.sketch.Sketch`
builder express their named boundaries as regions, and a boundary condition can
take a region directly instead of a name::

    Head(X(0.0) & Y.between(2, 5), -1.0)   # a sub-segment of the left wall
    Seepage(Near((10, 4), r=0.3))          # a patch around a point

Regions are pure numpy (Pyodide-safe) and carry no mesh state, so they survive
any remesh / refinement — they are resolved against the mesh by the same
``get_dofs`` / ``facets_satisfying`` path as every other boundary predicate.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "Region",
    "X", "Y", "Z",
    "Near", "Box", "Segment", "Everywhere", "Nowhere",
]


class Region:
    """A coordinate predicate closed under ``&`` (and), ``|`` (or), ``~`` (not)."""

    def __init__(self, fn, label="region"):
        self._fn = fn
        self.label = label

    def __call__(self, x):
        return np.asarray(self._fn(np.asarray(x, dtype=float)), dtype=bool)

    def __and__(self, other):
        o = _coerce(other)
        return Region(lambda x: self(x) & o(x), f"({self.label} & {o.label})")

    def __or__(self, other):
        o = _coerce(other)
        return Region(lambda x: self(x) | o(x), f"({self.label} | {o.label})")

    __rand__ = __and__
    __ror__ = __or__

    def __invert__(self):
        return Region(lambda x: ~self(x), f"~{self.label}")

    def __repr__(self):
        return f"Region[{self.label}]"


def _coerce(o):
    """Accept a Region or a bare coordinate predicate in set operations."""
    if isinstance(o, Region):
        return o
    if callable(o):
        return Region(o, "fn")
    raise TypeError(f"cannot combine Region with {type(o).__name__}")


# --------------------------------------------------------------------------- #
# Axis-aligned primitives
# --------------------------------------------------------------------------- #
class _Axis:
    """Selector on one coordinate axis: a level set, a band, or a half-space."""

    def __init__(self, i, name):
        self._i = i
        self._name = name

    def __call__(self, c, *, atol=1e-8):
        """The level set ``axis == c`` (a line in 2-D / plane in 3-D)."""
        i = self._i
        return Region(lambda x: np.isclose(x[i], c, atol=atol), f"{self._name}={c}")

    def between(self, lo, hi):
        """The band ``lo <= axis <= hi``."""
        i = self._i
        return Region(lambda x: (x[i] >= lo) & (x[i] <= hi),
                      f"{lo}<={self._name}<={hi}")

    def gt(self, c):
        i = self._i
        return Region(lambda x: x[i] > c, f"{self._name}>{c}")

    def lt(self, c):
        i = self._i
        return Region(lambda x: x[i] < c, f"{self._name}<{c}")

    def ge(self, c):
        i = self._i
        return Region(lambda x: x[i] >= c, f"{self._name}>={c}")

    def le(self, c):
        i = self._i
        return Region(lambda x: x[i] <= c, f"{self._name}<={c}")


X = _Axis(0, "x")
Y = _Axis(1, "y")
Z = _Axis(2, "z")


# --------------------------------------------------------------------------- #
# Shape primitives
# --------------------------------------------------------------------------- #
def Near(point, r):
    """Within radius ``r`` of ``point`` (Euclidean)."""
    p = np.asarray(point, dtype=float)
    return Region(lambda x: np.sqrt(((x - p[:, None]) ** 2).sum(0)) <= r,
                  f"Near({tuple(point)}, r={r})")


def Box(lo, hi):
    """Inside the axis-aligned box with corners ``lo`` and ``hi`` (inclusive)."""
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    return Region(lambda x: np.all((x >= lo[:, None]) & (x <= hi[:, None]), axis=0),
                  f"Box({tuple(lo)}, {tuple(hi)})")


def Segment(a, b, *, tol=1e-7):
    """On the straight segment from ``a`` to ``b`` (within ``tol``)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return Region(lambda x: _on_segment(x, a, b, tol), "Segment")


def Everywhere():
    """The whole selection set (every resolved point)."""
    return Region(lambda x: np.ones(np.asarray(x).shape[1], dtype=bool), "everywhere")


def Nowhere():
    """The empty set."""
    return Region(lambda x: np.zeros(np.asarray(x).shape[1], dtype=bool), "nowhere")


def _on_segment(x, a, b, tol):
    """Boolean mask: which columns of ``x`` (shape ``(2, n)``) lie on seg a->b."""
    x = np.asarray(x, dtype=float)
    ab = b - a
    L2 = float(ab @ ab)
    if L2 == 0.0:  # degenerate segment -> a point
        return np.hypot(*(x - a[:, None])) < tol
    t = np.clip(((x - a[:, None]) * ab[:, None]).sum(0) / L2, 0.0, 1.0)
    proj = a[:, None] + ab[:, None] * t
    return np.sqrt(((x - proj) ** 2).sum(0)) < tol
