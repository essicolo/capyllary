"""Declarative domains — geometry, mesh and named boundaries.

A :class:`Domain` describes *where* the problem lives.  It hides scikit-fem mesh
construction and exposes:

* :meth:`Domain.basis` — the scalar P1 head basis (built lazily, cached);
* :meth:`Domain.where` — a coordinate predicate for a **named** boundary
  (``"top"``, ``"bottom"``, ``"surface"``, ``"toe"``, …);
* :meth:`Domain.materials` — ``None`` for a homogeneous domain, or
  ``(soils, element_labels)`` for a layered one.

``up_axis`` is the vertical (gravity / elevation) axis index.

Builders:

* :class:`Column` — a 1-D vertical column;
* :class:`Rectangle` — a 2-D box;
* :class:`LayeredSection` — a *plateau / slope / plateau* body, optionally draped
  with thin surface layers, chained as
  ``LayeredSection(...).body(loam).cover(sand, 0.5).cover(silt, 0.8)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from ..adapters.skfem import require_skfem

__all__ = ["Domain", "Column", "Rectangle", "LayeredSection"]


class Domain:
    """Base class — concrete domains implement ``_build`` and ``where``."""

    up_axis = 1

    def __init__(self):
        self._basis = None
        self._mesh = None

    # -- mesh / basis ---------------------------------------------------- #
    def _build(self):
        raise NotImplementedError

    @property
    def mesh(self):
        if self._mesh is None:
            self._mesh, self._material = self._build()
        return self._mesh

    def basis(self):
        if self._basis is None:
            from skfem import Basis
            self._basis = Basis(self.mesh, self._scalar_element())
        return self._basis

    def biot_bases(self, stable=False):
        from ..adapters.poromechanics import biot_bases
        return biot_bases(self.mesh, stable=stable)

    @property
    def dim(self):
        return self.mesh.p.shape[0]

    @property
    def coords(self):
        return self.mesh.p

    def _scalar_element(self):
        from skfem import ElementLineP1, ElementTetP1, ElementTriP1
        return {1: ElementLineP1, 2: ElementTriP1, 3: ElementTetP1}[self.dim]()

    # -- named boundaries / materials ------------------------------------ #
    def where(self, name):
        raise NotImplementedError

    def materials(self):
        """``None`` (homogeneous) or ``(soils_dict, element_label_array)``."""
        self.mesh  # ensure built
        if getattr(self, "_material", None) is None:
            return None
        return self._soils, self._material


@dataclass
class Column(Domain):
    """A 1-D vertical column of height ``height`` with ``nz`` elements."""

    height: float = 1.0
    nz: int = 100
    up_axis: int = 0

    def __post_init__(self):
        Domain.__init__(self)

    def _build(self):
        require_skfem()
        from skfem import MeshLine
        mesh = MeshLine(np.linspace(0.0, self.height, self.nz + 1))
        return mesh, None

    def where(self, name):
        H = self.height
        return {
            "bottom": lambda x: np.isclose(x[0], 0.0),
            "base": lambda x: np.isclose(x[0], 0.0),
            "top": lambda x: np.isclose(x[0], H),
            "surface": lambda x: np.isclose(x[0], H),
        }[name]


@dataclass
class Rectangle(Domain):
    """A 2-D box ``[0, width] x [0, height]`` (gravity along +y)."""

    width: float = 1.0
    height: float = 1.0
    nx: int = 24
    ny: int = 24
    up_axis: int = 1

    def __post_init__(self):
        Domain.__init__(self)

    def _build(self):
        require_skfem()
        from skfem import MeshTri
        m = MeshTri.init_tensor(np.linspace(0, self.width, self.nx + 1),
                                np.linspace(0, self.height, self.ny + 1))
        return m, None

    def where(self, name):
        W, H = self.width, self.height
        return {
            "bottom": lambda x: np.isclose(x[1], 0.0),
            "base": lambda x: np.isclose(x[1], 0.0),
            "top": lambda x: np.isclose(x[1], H),
            "surface": lambda x: np.isclose(x[1], H),
            "left": lambda x: np.isclose(x[0], 0.0),
            "right": lambda x: np.isclose(x[0], W),
        }[name]


def _surface_profile(x, *, H, x1, x2, slope):
    x = np.asarray(x, dtype=float)
    drop = slope * (x2 - x1)
    return np.where(x <= x1, H, np.where(x >= x2, H - drop, H - slope * (x - x1)))


@dataclass
class LayeredSection(Domain):
    """A plateau / slope / plateau body with optional thin surface layers.

    Geometry: crest height ``H`` for ``x <= x1``, a slope of ``slope`` (v:h) to
    ``x2``, then a lower bench.  Chain ``.body(soil)`` for the bulk and
    ``.cover(soil, thickness)`` (innermost first) for surface-parallel layers.
    """

    length: float = 20.0
    H: float = 8.0
    x1: float = 5.0
    x2: float = 11.0
    slope: float = 1.0
    nx: int = 80
    n_body: int = 24
    up_axis: int = 1
    _layers: list = field(default_factory=list)   # [(soil, thickness or None)]

    def __post_init__(self):
        Domain.__init__(self)

    # -- chaining builder ------------------------------------------------ #
    def body(self, soil):
        new = replace(self, _layers=[(soil, None)] + list(self._layers))
        Domain.__init__(new)
        return new

    def cover(self, soil, thickness, n=2):
        new = replace(self, _layers=list(self._layers) + [(soil, thickness, n)])
        Domain.__init__(new)
        return new

    # -- geometry -------------------------------------------------------- #
    def surface(self, x):
        return _surface_profile(x, H=self.H, x1=self.x1, x2=self.x2, slope=self.slope)

    def _build(self):
        require_skfem()
        from skfem import MeshTri

        if not self._layers or self._layers[0][1] is not None:
            raise ValueError("LayeredSection needs a .body(soil) first")
        body_soil = self._layers[0][0]
        covers = self._layers[1:]                       # (soil, thickness, n)
        total_cover = sum(c[1] for c in covers)

        xs = np.linspace(0.0, self.length, self.nx + 1)
        ys = self.surface(xs)
        # node rows per column: body up to (surface - total_cover), then covers
        rows_body = self.n_body
        cover_rows = [c[2] for c in covers]
        nrowp1 = rows_body + 1 + sum(cover_rows)
        cols = np.empty((self.nx + 1, nrowp1))
        for i, (xi, ysi) in enumerate(zip(xs, ys)):
            y_body_top = ysi - total_cover
            seq = [np.linspace(0.0, y_body_top, rows_body + 1)]
            y0 = y_body_top
            for (soil, th, nr) in covers:
                seq.append(np.linspace(y0, y0 + th, nr + 1)[1:])
                y0 += th
            cols[i] = np.concatenate(seq)

        # material per cell row: body=0, then covers 1,2,...
        labels = [body_soil] + [c[0] for c in covers]
        row_label = np.zeros(nrowp1 - 1, dtype=int)
        r = rows_body
        for j, nr in enumerate(cover_rows, start=1):
            row_label[r:r + nr] = j
            r += nr

        mesh, mat = self._assemble(xs, cols, row_label)
        self._soils = {i: labels[i] for i in range(len(labels))}
        return mesh, mat

    @staticmethod
    def _assemble(xs, ycols, row_label):
        from skfem import MeshTri
        ncol, nrowp1 = ycols.shape
        nrow = nrowp1 - 1
        pts = np.empty((2, ncol * nrowp1))
        for i in range(ncol):
            pts[0, i * nrowp1:(i + 1) * nrowp1] = xs[i]
            pts[1, i * nrowp1:(i + 1) * nrowp1] = ycols[i]

        def nid(i, j):
            return i * nrowp1 + j

        def ccw(t):
            (xa, ya), (xb, yb), (xc, yc) = pts[:, t[0]], pts[:, t[1]], pts[:, t[2]]
            return t if (xb - xa) * (yc - ya) - (xc - xa) * (yb - ya) > 0 \
                else (t[0], t[2], t[1])

        tris, mats = [], []
        for i in range(ncol - 1):
            for j in range(nrow):
                a, b = nid(i, j), nid(i + 1, j)
                c, d = nid(i + 1, j + 1), nid(i, j + 1)
                tris.append(ccw((a, b, c)))
                tris.append(ccw((a, c, d)))
                mats += [row_label[j], row_label[j]]
        return MeshTri(pts, np.array(tris, dtype=np.int64).T), np.array(mats, int)

    # -- named boundaries ------------------------------------------------ #
    def where(self, name):
        L, X2 = self.length, self.x2
        surf = self.surface
        return {
            "base": lambda x: np.isclose(x[1], 0.0),
            "bottom": lambda x: np.isclose(x[1], 0.0),
            "surface": lambda x: np.isclose(x[1], surf(x[0])),
            "top": lambda x: np.isclose(x[1], surf(x[0])),
            "bench": lambda x: np.isclose(x[1], surf(x[0])) & (x[0] > X2),
            "toe": lambda x: np.isclose(x[1], surf(x[0])) & (x[0] > X2),
        }[name]
