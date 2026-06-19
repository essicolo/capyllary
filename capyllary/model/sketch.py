r"""Fluent parametric geometry → mesh, with named-edge boundary tags.

``Sketch`` is a code-first alternative to a CAD GUI for building 2-D domains in
the browser (Pyodide).  You name corner **points**, connect them with named
**edges** forming a closed polygon, and call :meth:`Sketch.mesh` to triangulate
the interior:

    soil = (Sketch(up=1)
            .point("A", 0, 0).point("B", 20, 0)
            .point("C", 20, 5).point("D", 0, 8)
            .edge("bed",   "A", "B")
            .edge("toe",   "B", "C")
            .edge("slope", "C", "D")
            .edge("crest", "D", "A")
            .mesh(h=0.5))

    Model(domain=soil, material=loam, physics=Richards(),
          bcs=[Head("bed", -1.0), Rain("slope", 5e-7), Seepage("toe")]).solve()

Design choices that make this work in the browser and stay reproducible:

* **No native mesher.** Pyodide has no gmsh / triangle / tetgen.  The interior
  is meshed with ``scipy.spatial.Delaunay`` (Qhull, available in Pyodide) over a
  boundary-conforming node set, then triangles outside the polygon are dropped
  (so non-convex sections work).  Quality comes from uniform ``refine`` passes
  (scikit-fem red–green refinement), not a quality mesher.
* **Tags are geometric, not mesh-bound.**  A named edge becomes a predicate
  "this coordinate lies on segment A→B".  It is evaluated by the same
  ``get_dofs`` / ``facets_satisfying`` path as every other boundary, so a BC
  attached to ``"slope"`` re-attaches correctly after any remesh or refinement —
  the mesh is a disposable, re-derivable artifact.

Limits (stated plainly): 2-D only; convex *and* simple non-convex polygons
(single closed loop, no holes); 3-D and quality-sensitive meshing are out of
scope for the browser tier.
"""

from __future__ import annotations

import numpy as np

from .domains import Domain

__all__ = ["Sketch", "SketchDomain"]


# --------------------------------------------------------------------------- #
# Geometric predicates (pure numpy — Pyodide-safe)
# --------------------------------------------------------------------------- #
def _on_segment(x, a, b, tol):
    """Boolean mask: which columns of ``x`` (shape ``(2, n)``) lie on seg a→b."""
    x = np.asarray(x, dtype=float)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ab = b - a
    L2 = float(ab @ ab)
    if L2 == 0.0:  # degenerate edge
        return np.hypot(*(x - a[:, None])) < tol
    t = ((x - a[:, None]) * ab[:, None]).sum(0) / L2  # projection parameter
    t = np.clip(t, 0.0, 1.0)
    proj = a[:, None] + ab[:, None] * t
    return np.sqrt(((x - proj) ** 2).sum(0)) < tol


def _inside(poly, pts):
    """Vectorised point-in-polygon (ray casting).  ``poly`` ``(2, m)`` CCW/CW."""
    px, py = poly
    x, y = np.asarray(pts, dtype=float)
    m = poly.shape[1]
    inside = np.zeros(x.shape, dtype=bool)
    j = m - 1
    for i in range(m):
        xi, yi, xj, yj = px[i], py[i], px[j], py[j]
        crosses = (yi > y) != (yj > y)
        xint = (xj - xi) * (y - yi) / (yj - yi + np.finfo(float).tiny) + xi
        inside ^= crosses & (x < xint)
        j = i
    return inside


# --------------------------------------------------------------------------- #
# Built domain
# --------------------------------------------------------------------------- #
class SketchDomain(Domain):
    """A :class:`Domain` built from a :class:`Sketch`: mesh + named-edge tags."""

    def __init__(self, mesh, segments, up_axis, tol):
        super().__init__()
        self._mesh = mesh                 # already built; _build just returns it
        self._material = None             # homogeneous (per-region is future work)
        self._segments = dict(segments)   # name -> (A, B) numpy coords
        self.up_axis = up_axis
        self._tol = tol

    def _build(self):
        return self._mesh, None

    def edges(self):
        """The named boundary tags available for BCs."""
        return tuple(self._segments)

    def where(self, name):
        tol = self._tol
        if name in ("boundary", "all"):
            segs = list(self._segments.values())

            def pred(x):
                m = np.zeros(np.asarray(x).shape[1], dtype=bool)
                for a, b in segs:
                    m |= _on_segment(x, a, b, tol)
                return m

            return pred
        if name not in self._segments:
            raise KeyError(
                f"no edge named {name!r}; defined edges: {self.edges()} "
                "(or 'boundary' for the whole outline)"
            )
        a, b = self._segments[name]
        return lambda x: _on_segment(x, a, b, tol)


# --------------------------------------------------------------------------- #
# The fluent builder
# --------------------------------------------------------------------------- #
class Sketch:
    """Fluent 2-D geometry: named points + named edges → a meshed domain.

    ``up`` is the vertical (gravity / elevation) axis index passed through to the
    domain.  Methods mutate and return ``self`` so calls chain.
    """

    def __init__(self, up=1):
        self.up = up
        self._points = {}        # name -> (x, y)
        self._edges = []         # (name, p0, p1)

    # -- construction ---------------------------------------------------- #
    def point(self, name, x, y):
        self._points[name] = (float(x), float(y))
        return self

    def edge(self, name, p0, p1):
        for p in (p0, p1):
            if p not in self._points:
                raise KeyError(f"edge {name!r} references undefined point {p!r}")
        self._edges.append((name, p0, p1))
        return self

    # -- polygon assembly ------------------------------------------------ #
    def _loop(self):
        """Order the edges into a single closed polygon; return (poly, segments).

        ``poly`` is ``(2, m)`` of ordered vertices; ``segments`` is a dict
        ``name -> (A, B)`` of the coordinate endpoints of each named edge.
        """
        if len(self._edges) < 3:
            raise ValueError("a closed polygon needs at least 3 edges")
        adj = {}
        for nm, a, b in self._edges:
            adj.setdefault(a, []).append((nm, b))
            adj.setdefault(b, []).append((nm, a))
        for pt, links in adj.items():
            if len(links) != 2:
                raise ValueError(
                    f"point {pt!r} has {len(links)} edges; a simple closed loop "
                    "needs exactly 2 at every corner"
                )
        start = self._edges[0][1]
        order, segments, used = [start], {}, set()
        cur = start
        for _ in range(len(self._edges)):
            nxt = next(((nm, o) for nm, o in adj[cur] if nm not in used), None)
            if nxt is None:
                break
            nm, other = nxt
            used.add(nm)
            segments[nm] = (np.array(self._points[cur]),
                            np.array(self._points[other]))
            order.append(other)
            cur = other
        if cur != start or len(used) != len(self._edges):
            raise ValueError("edges do not form a single closed loop")
        poly = np.array([self._points[n] for n in order[:-1]], dtype=float).T
        return poly, segments

    # -- meshing --------------------------------------------------------- #
    def mesh(self, h=0.5, refine=0):
        """Triangulate the interior at target size ``h``; return a domain.

        ``refine`` extra uniform (red–green) refinement passes sharpen the mesh
        without disturbing the geometric boundary tags.
        """
        from skfem import MeshTri
        from scipy.spatial import Delaunay

        from ..adapters.skfem import require_skfem
        require_skfem()

        poly, segments = self._loop()
        lo, hi = poly.min(1), poly.max(1)
        scale = float(np.linalg.norm(hi - lo))
        tol = 1e-7 * scale

        # 1. boundary nodes: sample each edge at ~h spacing (endpoints included)
        bnodes = []
        for _nm, (a, b) in segments.items():
            k = max(1, int(np.ceil(np.linalg.norm(b - a) / h)))
            ts = np.linspace(0.0, 1.0, k + 1)
            bnodes.append(a[:, None] + (b - a)[:, None] * ts)
        # 2. interior nodes: a grid clipped to the polygon interior
        gx = np.arange(lo[0] + h / 2, hi[0], h)
        gy = np.arange(lo[1] + h / 2, hi[1], h)
        if gx.size and gy.size:
            GX, GY = np.meshgrid(gx, gy)
            grid = np.vstack([GX.ravel(), GY.ravel()])
            grid = grid[:, _inside(poly, grid)]
        else:
            grid = np.empty((2, 0))
        P = np.hstack([*bnodes, grid])
        P = _dedup(P, tol)

        # 3. Delaunay, then keep only triangles whose centroid is inside
        tri = Delaunay(P.T)
        simp = tri.simplices
        cent = P[:, simp].mean(axis=2)
        simp = simp[_inside(poly, cent)]
        simp = _orient_ccw(P, simp)

        mesh = MeshTri(P, simp.T.astype(np.int64))
        if refine:
            mesh = mesh.refined(int(refine))
        return SketchDomain(mesh, segments, self.up, tol)


# --------------------------------------------------------------------------- #
# small mesh helpers
# --------------------------------------------------------------------------- #
def _dedup(P, tol):
    """Drop coincident columns of ``P`` (Qhull rejects duplicate points)."""
    key = np.round(P / max(tol, 1e-300)).astype(np.int64)
    _, idx = np.unique(key, axis=1, return_index=True)
    return P[:, np.sort(idx)]


def _orient_ccw(P, simp):
    """Flip any clockwise triangle so all have positive signed area."""
    a, b, c = P[:, simp[:, 0]], P[:, simp[:, 1]], P[:, simp[:, 2]]
    area2 = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
    flip = area2 < 0.0
    simp = simp.copy()
    simp[flip] = simp[flip][:, [0, 2, 1]]
    return simp
