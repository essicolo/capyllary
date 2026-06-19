"""Stratigraphic cross-sections: arbitrary topography over layered deposits."""

import numpy as np
import pytest

pytest.importorskip("skfem")
pytest.importorskip("scipy")

from capyllary.adapters.boundary import resolve_dofs  # noqa: E402
from capyllary.model import (  # noqa: E402
    CrossSection, Head, Model, Rain, Richards, Seepage, VanGenuchten, profile,
)

GRAVEL = VanGenuchten(alpha=4.0, n=2.5, Ks=5e-5, theta_r=0.05, theta_s=0.38, name="gravel")
CLAY = VanGenuchten(alpha=0.8, n=1.3, Ks=1e-7, theta_r=0.10, theta_s=0.48, name="clay")
SAND = VanGenuchten(alpha=3.0, n=2.0, Ks=2e-5, theta_r=0.05, theta_s=0.40, name="sand")

# plateau / basin / slope / plateau / basin / plateau, on dipping bedrock
GROUND = profile([(0, 8), (3, 8), (6, 4), (8, 4), (11, 8),
                  (13, 8), (15, 3), (17, 3), (20, 6)])
ROCK = profile([(0, 0), (20, 1.5)])


def _section(h=0.4, refine=1):
    return (CrossSection(length=20, surface=GROUND, bedrock=ROCK)
            .layer(GRAVEL, up_to=2.5)
            .layer(CLAY, up_to=4.5)
            .layer(SAND, up_to=GROUND)
            .mesh(h=h, refine=refine))


def test_profile_is_piecewise_linear():
    f = profile([(0, 1), (2, 3), (4, 1)])
    assert f(0) == pytest.approx(1.0)
    assert f(1) == pytest.approx(2.0)            # midpoint of the first segment
    assert f(3) == pytest.approx(2.0)
    assert np.allclose(f.breaks, [0, 2, 4])


def test_layers_stack_bottom_up():
    sec = _section()
    soils, labels = sec.materials()
    assert {soils[k].name for k in soils} == {"gravel", "clay", "sand"}
    cx, cy = sec.mesh.p[:, sec.mesh.t].mean(axis=1)
    # every element's layer matches its centroid elevation vs the horizons
    for i in np.random.default_rng(0).choice(cy.size, 60, replace=False):
        expect = 0 if cy[i] <= 2.5 else (1 if cy[i] <= 4.5 else 2)
        # clipped where the surface cuts low: above-clip cells fall to a higher layer
        assert labels[i] >= expect - 0  # gravel below 2.5, clay 2.5-4.5, sand above
        if cy[i] < 2.4:
            assert soils[labels[i]].name == "gravel"
        elif 2.6 < cy[i] < 4.4:
            assert soils[labels[i]].name == "clay"


def test_pinch_out_in_basins():
    # the basin floor sits at y~4, below the sand's base (clay top, 4.5) — so the
    # sand pinches out there and the clay is exposed at the surface, while the
    # plateaus (y~8) are still capped by sand.  That is the stratigraphic
    # signature: the near-surface material differs basin vs plateau.
    sec = _section()
    soils, labels = sec.materials()
    cx, cy = sec.mesh.p[:, sec.mesh.t].mean(axis=1)
    near_surface = (GROUND(cx) - cy) < 0.35
    basin_top = {soils[l].name for l in labels[near_surface & (cx > 6.5) & (cx < 7.5)]}
    plateau_top = {soils[l].name for l in labels[near_surface & (cx > 0.5) & (cx < 2.5)]}
    assert "sand" in plateau_top            # plateau capped by the top deposit
    assert "sand" not in basin_top          # sand has pinched out in the basin


def test_named_boundaries_are_exact():
    sec = _section()
    b = sec.basis()
    ds = resolve_dofs(b, sec.where("surface"))
    xy = b.doflocs[:, ds]
    assert ds.size > 0 and np.allclose(xy[1], GROUND(xy[0]), atol=1e-7)
    dr = resolve_dofs(b, sec.where("bedrock"))
    xr = b.doflocs[:, dr]
    assert dr.size > 0 and np.allclose(xr[1], ROCK(xr[0]), atol=1e-7)
    # sides
    assert np.allclose(b.doflocs[0, resolve_dofs(b, sec.where("left"))], 0.0)
    assert np.allclose(b.doflocs[0, resolve_dofs(b, sec.where("right"))], 20.0)


def test_surface_below_bedrock_raises():
    with pytest.raises(ValueError, match="above bedrock"):
        (CrossSection(length=10, surface=lambda x: 1.0, bedrock=lambda x: 2.0)
         .layer(SAND, up_to=1.0).mesh(h=0.5))


def test_solves_end_to_end():
    # moderate deposits (no extreme aquitard) so the flow is well-conditioned;
    # this exercises the stratigraphic mesh + per-element materials in a solve.
    s1 = VanGenuchten(alpha=3.0, n=2.0, Ks=2e-5, theta_r=0.05, theta_s=0.40)
    s2 = VanGenuchten(alpha=2.0, n=1.6, Ks=8e-6, theta_r=0.06, theta_s=0.42)
    s3 = VanGenuchten(alpha=4.0, n=2.4, Ks=4e-5, theta_r=0.05, theta_s=0.38)
    sec = (CrossSection(length=20, surface=GROUND, bedrock=ROCK)
           .layer(s1, up_to=2.5).layer(s2, up_to=4.5).layer(s3, up_to=GROUND)
           .mesh(h=0.6, refine=0))
    sol = Model(domain=sec, physics=Richards(),
                bcs=[Rain("surface", 5e-8), Head("left", -1.0)],
                ic=-2.0).solve(dt=1e5, steps=30)
    assert np.all(np.isfinite(sol.head))
    assert np.abs(sol.head).max() < 20.0          # physical, bounded
    assert sol.saturation.min() < sol.saturation.max()
