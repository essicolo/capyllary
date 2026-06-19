"""Sketch builder: Qhull/Delaunay meshing + geometric named-edge boundary tags.

The contract under test:
* named edges select exactly their boundary segment;
* the tags partition the outline (every boundary facet hits exactly one edge);
* tags are geometric, so uniform refinement preserves them;
* non-convex (simple) polygons mesh with nothing outside the outline;
* a sketched square solves the same transient problem as the native Rectangle.
"""

import numpy as np
import pytest

from capyllary.model import Head, Model, Rain, Rectangle, Sketch, VanGenuchten
from capyllary.model.physics import Richards
from capyllary.model.sketch import _inside

SOIL = VanGenuchten(alpha=2.0, n=1.6, Ks=1e-5, theta_r=0.05, theta_s=0.40)


def _square(h=0.1, refine=0):
    return (Sketch(up=1)
            .point("A", 0, 0).point("B", 1, 0).point("C", 1, 1).point("D", 0, 1)
            .edge("bottom", "A", "B").edge("right", "B", "C")
            .edge("top", "C", "D").edge("left", "D", "A")
            .mesh(h=h, refine=refine))


def _l_shape(h=0.15):
    # an L: full 2x2 square minus the (1,1)-(2,2) notch
    return (Sketch(up=1)
            .point("A", 0, 0).point("B", 2, 0).point("C", 2, 1)
            .point("D", 1, 1).point("E", 1, 2).point("F", 0, 2)
            .edge("s0", "A", "B").edge("s1", "B", "C").edge("s2", "C", "D")
            .edge("s3", "D", "E").edge("s4", "E", "F").edge("s5", "F", "A")
            .mesh(h=h))


def _boundary_midpoints(dom):
    bf = dom.mesh.boundary_facets()
    return dom.mesh.p[:, dom.mesh.facets[:, bf]].mean(axis=1)


def test_named_edges_select_their_segment():
    dom = _square(h=0.1)
    assert set(dom.edges()) == {"bottom", "right", "top", "left"}
    b = dom.basis()
    expect = {  # (axis, constant) the edge lies on
        "bottom": (1, 0.0), "top": (1, 1.0), "left": (0, 0.0), "right": (0, 1.0),
    }
    for name, (axis, c) in expect.items():
        dofs = np.unique(b.get_dofs(dom.where(name)).flatten())
        xy = b.doflocs[:, dofs]
        assert dofs.size >= 2
        assert np.allclose(xy[axis], c)            # all on the named line
        assert (xy[1 - axis].min() < 1e-9 and xy[1 - axis].max() > 1 - 1e-9)


def test_tags_partition_the_outline():
    dom = _square(h=0.13)
    mids = _boundary_midpoints(dom)
    counts = np.zeros(mids.shape[1], dtype=int)
    for name in dom.edges():
        counts += dom.where(name)(mids).astype(int)
    assert np.all(counts == 1)                      # exactly one edge per facet
    # the 'boundary' alias is the union of all edges
    assert np.all(dom.where("boundary")(mids))


def test_refinement_preserves_tags():
    coarse = _square(h=0.25, refine=0)
    fine = _square(h=0.25, refine=2)
    bc = coarse.basis().get_dofs(coarse.where("bottom")).flatten()
    bf = fine.basis().get_dofs(fine.where("bottom")).flatten()
    assert bf.size > bc.size                         # refinement added nodes
    xy = fine.basis().doflocs[:, np.unique(bf)]
    assert np.allclose(xy[1], 0.0)                   # still exactly the bottom
    # refined tags still partition the outline
    mids = _boundary_midpoints(fine)
    counts = sum(fine.where(n)(mids).astype(int) for n in fine.edges())
    assert np.all(counts == 1)


def test_nonconvex_l_shape_meshes_inside_only():
    dom = _l_shape(h=0.15)
    P, T = dom.mesh.p, dom.mesh.t
    cent = P[:, T].mean(axis=1)
    # the notch (1,1)-(2,2) must contain no element centroid
    in_notch = (cent[0] > 1.0 + 1e-9) & (cent[1] > 1.0 + 1e-9)
    assert in_notch.sum() == 0
    # and every centroid lies inside the L outline
    poly, _ = _l_shape_sketch()._loop()
    assert np.all(_inside(poly, cent))


def _l_shape_sketch():
    return (Sketch(up=1)
            .point("A", 0, 0).point("B", 2, 0).point("C", 2, 1)
            .point("D", 1, 1).point("E", 1, 2).point("F", 0, 2)
            .edge("s0", "A", "B").edge("s1", "B", "C").edge("s2", "C", "D")
            .edge("s3", "D", "E").edge("s4", "E", "F").edge("s5", "F", "A"))


def test_mesh_has_no_degenerate_triangles():
    for dom in (_square(h=0.1), _l_shape(h=0.2)):
        P, T = dom.mesh.p, dom.mesh.t
        a, b, c = P[:, T[0]], P[:, T[1]], P[:, T[2]]
        area = 0.5 * np.abs((b[0] - a[0]) * (c[1] - a[1])
                            - (c[0] - a[0]) * (b[1] - a[1]))
        assert area.min() > 1e-10


def test_invalid_geometry_raises():
    with pytest.raises(ValueError):                  # open loop (not closed)
        (Sketch().point("A", 0, 0).point("B", 1, 0).point("C", 1, 1)
         .edge("a", "A", "B").edge("b", "B", "C").mesh(h=0.5))
    with pytest.raises(KeyError):                     # edge to undefined point
        Sketch().point("A", 0, 0).edge("a", "A", "Z")
    with pytest.raises(KeyError):                     # BC on an undefined tag
        _square(h=0.3).where("nonesuch")


def test_sketched_square_matches_native_rectangle():
    # the same transient infiltration problem on a sketched vs structured square
    def run(dom):
        m = Model(domain=dom, material=SOIL, physics=Richards(),
                  bcs=[Head("bottom", -1.0), Rain("top", 2e-7)], ic=-1.0)
        return m.solve(dt=3600.0, steps=8).head

    hs = run(_square(h=0.12))
    hr = run(Rectangle(width=1.0, height=1.0, nx=10, ny=10))
    assert np.isfinite(hs).all()
    # different meshes, same physics -> agree to discretisation error
    assert abs(hs.max() - hr.max()) < 5e-3
    assert abs(hs.min() - hr.min()) < 5e-3
