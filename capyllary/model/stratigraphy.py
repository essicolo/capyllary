r"""Stratigraphic cross-sections: arbitrary topography over layered deposits.

Where :class:`~capyllary.model.domains.LayeredSection` is one fixed
plateau/slope/bench shape with *surface-parallel* covers, a real hydrogeological
section is the opposite: an **arbitrary topographic surface** (plateaus, basins,
slopes, in any left-to-right sequence) sitting on a stack of **deposits** of
different soils, all resting on **impermeable bedrock**.

``CrossSection`` expresses exactly that.  You give the topographic ``surface``
and the ``bedrock`` as elevation profiles ``x -> y`` (use :func:`profile` to draw
one from corner points), then stack deposits **bottom-up** with ``.layer(soil,
up_to=...)``; each ``up_to`` is the elevation of that deposit's *top* (a constant
or another profile).  The topmost layer fills up to the surface; layers are
clipped to ``[bedrock, surface]`` so they pinch out naturally where the surface
cuts down into a basin.

    ground = profile([(0, 8), (3, 8), (6, 4), (9, 4), (12, 8),   # plateau, basin,
                      (14, 8), (16, 3), (18, 3), (20, 6)])       # slope, plateau, ...
    rock   = profile([(0, 0), (20, 1)])                          # dipping bedrock

    section = (CrossSection(length=20, surface=ground, bedrock=rock)
               .layer(gravel, up_to=2.0)        # basal gravel, top at elevation 2
               .layer(clay,   up_to=4.5)        # clay, top at 4.5
               .layer(sand,   up_to=ground)     # sand up to the ground surface
               .mesh(h=0.4, refine=1))

    Model(domain=section, physics=Richards(),
          bcs=[Rain("surface", 1e-7), Head("left", -1), Seepage("right")]).solve(...)

Named boundaries: ``"surface"``/``"top"``, ``"bedrock"``/``"base"``/``"bottom"``
(the impermeable base — leave it with no BC for no-flow), ``"left"``, ``"right"``.
The mesh is a disposable artifact: BCs attach to these geometric regions, so
refining never breaks attribution (see ``docs/mesh-bc-workflow.md``).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .domains import Domain
from .regions import Region, X
from .sketch import _dedup, _orient_ccw

__all__ = ["CrossSection", "StratDomain", "profile"]


def profile(points):
    """A piecewise-linear elevation profile ``x -> y`` from ``(x, y)`` points.

    The corner ``x`` coordinates are exposed as ``.breaks`` so the mesher can
    place nodes exactly at every kink — then the boundary matches the profile and
    a refined surface facet's midpoint still lies on it.
    """
    pts = np.asarray(points, dtype=float)
    xs, ys = pts[:, 0], pts[:, 1]
    fn = lambda x: np.interp(np.asarray(x, dtype=float), xs, ys)  # noqa: E731
    fn.breaks = xs
    return fn


def _as_profile(v):
    """Coerce a scalar elevation or a points list into a callable ``x -> y``."""
    if callable(v):
        return v
    arr = np.asarray(v, dtype=float)
    if arr.ndim == 0:
        fn = lambda x: np.full(np.shape(x), float(arr))  # noqa: E731
        fn.breaks = np.empty(0)
        return fn
    return profile(v)


def _stations(fn, base_xs, L):
    """``base_xs`` plus the profile's own corner x-coords (clipped to ``[0, L]``)."""
    br = np.asarray(getattr(fn, "breaks", ()), dtype=float)
    br = br[(br >= 0.0) & (br <= L)]
    return np.unique(np.concatenate([base_xs, br]))


@dataclass
class CrossSection:
    """Builder for a stratigraphic section (immutable; ``.layer`` returns a copy)."""

    length: float
    surface: object                 # callable x->y, or [(x, y), ...] points
    bedrock: object = 0.0           # callable / points / scalar elevation
    up_axis: int = 1
    _layers: list = field(default_factory=list)   # [(soil, top_profile)] bottom-up

    def layer(self, soil, up_to):
        """Stack a deposit whose **top** is at elevation ``up_to`` (scalar/profile)."""
        return replace(self, _layers=list(self._layers) + [(soil, _as_profile(up_to))])

    # -- meshing --------------------------------------------------------- #
    def mesh(self, h=0.5, refine=0):
        """Triangulate the section at target size ``h``; return a domain."""
        from scipy.spatial import Delaunay
        from skfem import MeshTri

        from ..adapters.skfem import require_skfem
        require_skfem()

        if not self._layers:
            raise ValueError("add at least one .layer(soil, up_to=...)")
        surf = _as_profile(self.surface)
        rock = _as_profile(self.bedrock)
        L = float(self.length)

        nx = max(2, int(np.ceil(L / h)) + 1)
        xs = np.linspace(0.0, L, nx)
        if np.any(surf(xs) <= rock(xs) + 1e-9):
            raise ValueError("surface must lie strictly above bedrock everywhere")

        # Surface and bedrock are the actual domain boundary, so seed their nodes
        # at the profile corners too (not just the grid) — then a refined surface
        # facet's midpoint still lies exactly on the profile and the geometric
        # "surface" tag matches it.  Internal horizons are only material interfaces
        # (assigned per element below), so the grid stations suffice.
        xs_s, xs_r = _stations(surf, xs, L), _stations(rock, xs, L)
        y_surf, y_rock = surf(xs), rock(xs)
        seeds = [np.vstack([xs_s, surf(xs_s)]), np.vstack([xs_r, rock(xs_r)])]
        prev = y_rock
        for soil, top in self._layers[:-1]:           # internal horizons only
            t = np.clip(top(xs), prev, y_surf)
            seeds.append(np.vstack([xs, t]))
            prev = t
        for xi, yr, yt in [(0.0, y_rock[0], y_surf[0]), (L, y_rock[-1], y_surf[-1])]:
            col = np.linspace(yr, yt, max(2, int(np.ceil((yt - yr) / h)) + 1))
            seeds.append(np.vstack([np.full_like(col, xi), col]))
        gx = np.arange(h / 2, L, h)
        gy = np.arange(y_rock.min() + h / 2, y_surf.max(), h)
        if gx.size and gy.size:
            GX, GY = np.meshgrid(gx, gy)
            g = np.vstack([GX.ravel(), GY.ravel()])
            inside = (g[1] > rock(g[0])) & (g[1] < surf(g[0]))
            seeds.append(g[:, inside])

        P = _dedup(np.hstack(seeds), 1e-7 * L)
        tri = Delaunay(P.T)
        cen = P[:, tri.simplices].mean(axis=2)        # (2, ntri)
        keep = (cen[1] >= rock(cen[0]) - 1e-9) & (cen[1] <= surf(cen[0]) + 1e-9)
        simp = _orient_ccw(P, tri.simplices[keep])
        mesh = MeshTri(P, simp.T.astype(np.int64))
        if refine:
            mesh = mesh.refined(int(refine))

        labels = self._element_labels(mesh, surf, rock)
        soils = {k: soil for k, (soil, _top) in enumerate(self._layers)}
        return StratDomain(mesh, labels, soils, surf, rock, L, self.up_axis,
                           tol=1e-7 * L)

    def _element_labels(self, mesh, surf, rock):
        """Per-element deposit label: the lowest layer whose top is above the centroid."""
        cx, cy = mesh.p[:, mesh.t].mean(axis=1)
        K = len(self._layers)
        labels = np.full(cx.size, K - 1, dtype=int)   # default: topmost layer
        assigned = np.zeros(cx.size, dtype=bool)
        prev = rock(cx)
        for k, (soil, top) in enumerate(self._layers):
            t = surf(cx) if k == K - 1 else np.clip(top(cx), prev, surf(cx))
            here = (~assigned) & (cy <= t + 1e-9)
            labels[here] = k
            assigned |= here
            prev = t
        return labels


class StratDomain(Domain):
    """A meshed stratigraphic section: per-element soils + named boundaries."""

    def __init__(self, mesh, labels, soils, surf, rock, length, up_axis, tol):
        super().__init__()
        self._mesh = mesh
        self._material = np.asarray(labels, dtype=int)   # per-element layer index
        self._soils = soils                               # {label: Soil}
        self._surf, self._rock = surf, rock
        self._length = length
        self.up_axis = up_axis
        self._tol = tol

    def _build(self):
        return self._mesh, self._material

    def where(self, name):
        tol = self._tol
        surf, rock, L = self._surf, self._rock, self._length
        table = {
            "surface": Region(lambda x: np.isclose(x[1], surf(x[0]), atol=tol),
                              "surface"),
            "top": Region(lambda x: np.isclose(x[1], surf(x[0]), atol=tol), "surface"),
            "bedrock": Region(lambda x: np.isclose(x[1], rock(x[0]), atol=tol),
                             "bedrock"),
            "base": Region(lambda x: np.isclose(x[1], rock(x[0]), atol=tol), "bedrock"),
            "bottom": Region(lambda x: np.isclose(x[1], rock(x[0]), atol=tol), "bedrock"),
            "left": X(0.0), "right": X(L),
        }
        if name not in table:
            raise KeyError(f"no boundary {name!r}; have {tuple(table)}")
        return table[name]
