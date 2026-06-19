"""The geometric region algebra: primitives, set operations, and BC use.

Regions are the lower-level primitive the named boundaries (domains + Sketch)
are built from, and a boundary condition can take one directly — so an arbitrary
sub-segment of a wall needs no domain subclass.
"""

import numpy as np
import pytest

from capyllary.adapters.boundary import resolve_dofs
from capyllary.model import (
    Box,
    Everywhere,
    Head,
    Model,
    Near,
    Nowhere,
    Rain,
    Rectangle,
    Region,
    Segment,
    VanGenuchten,
    X,
    Y,
)
from capyllary.model.physics import Richards

# a grid of test coordinates, shape (2, n)
GX, GY = np.meshgrid(np.linspace(0, 1, 11), np.linspace(0, 1, 11))
PTS = np.vstack([GX.ravel(), GY.ravel()])


def test_axis_level_set_and_band():
    assert np.array_equal(X(0.0)(PTS), np.isclose(PTS[0], 0.0))
    assert np.array_equal(Y(1.0)(PTS), np.isclose(PTS[1], 1.0))
    band = Y.between(0.3, 0.7)(PTS)
    assert np.array_equal(band, (PTS[1] >= 0.3) & (PTS[1] <= 0.7))
    assert np.array_equal(X.gt(0.5)(PTS), PTS[0] > 0.5)
    assert np.array_equal(X.le(0.5)(PTS), PTS[0] <= 0.5)


def test_near_and_box():
    near = Near((0.0, 0.0), r=0.25)(PTS)
    assert np.array_equal(near, np.hypot(PTS[0], PTS[1]) <= 0.25)
    box = Box((0.2, 0.2), (0.6, 0.8))(PTS)
    assert np.array_equal(
        box, (PTS[0] >= 0.2) & (PTS[0] <= 0.6) & (PTS[1] >= 0.2) & (PTS[1] <= 0.8)
    )


def test_segment_membership():
    seg = Segment((0.0, 0.0), (1.0, 0.0), tol=1e-9)
    on = seg(PTS)
    assert np.array_equal(on, np.isclose(PTS[1], 0.0))     # the y=0 edge
    # a point off the line is excluded
    assert not seg(np.array([[0.5], [0.5]]))[0]


def test_set_operations():
    left_mid = X(0.0) & Y.between(0.3, 0.7)
    expect = np.isclose(PTS[0], 0.0) & (PTS[1] >= 0.3) & (PTS[1] <= 0.7)
    assert np.array_equal(left_mid(PTS), expect)

    corners = X(0.0) | X(1.0)
    assert np.array_equal(corners(PTS), np.isclose(PTS[0], 0.0) | np.isclose(PTS[0], 1.0))

    not_left = ~X(0.0)
    assert np.array_equal(not_left(PTS), ~np.isclose(PTS[0], 0.0))


def test_coerce_plain_callable_and_constants():
    # a bare predicate composes with a Region
    combo = X(0.0) & (lambda x: x[1] < 0.5)
    assert np.array_equal(combo(PTS), np.isclose(PTS[0], 0.0) & (PTS[1] < 0.5))
    assert Everywhere()(PTS).all()
    assert not Nowhere()(PTS).any()
    with pytest.raises(TypeError):
        X(0.0) & 5                                          # not coercible


def test_repr_is_informative():
    assert "x=0.0" in repr(X(0.0))
    assert "&" in repr(X(0.0) & Y(1.0))


def test_region_selects_subsegment_as_bc():
    # the payoff: a BC on a *sub-segment* of a wall, no domain subclass needed.
    rect = Rectangle(width=1.0, height=1.0, nx=12, ny=12)
    basis = rect.basis()
    sub = X(0.0) & Y.between(0.25, 0.75)
    dofs = resolve_dofs(basis, sub)
    xy = basis.doflocs[:, dofs]
    assert dofs.size > 0
    assert np.allclose(xy[0], 0.0)                          # on the left wall
    assert xy[1].min() >= 0.25 - 1e-9 and xy[1].max() <= 0.75 + 1e-9
    # strictly fewer than the whole wall
    assert dofs.size < resolve_dofs(basis, X(0.0)).size


def test_model_accepts_region_bc_end_to_end():
    soil = VanGenuchten(alpha=2.0, n=1.6, Ks=1e-5, theta_r=0.05, theta_s=0.40)
    rect = Rectangle(width=1.0, height=1.0, nx=10, ny=10)
    # mix a named boundary and a composed region in the same bcs list
    m = Model(domain=rect, material=soil, physics=Richards(),
              bcs=[Head("bottom", -1.0), Rain(Y(1.0) & X.lt(0.5), 2e-7)], ic=-1.0)
    head = m.solve(dt=3600.0, steps=5).head
    assert np.isfinite(head).all()
