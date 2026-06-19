"""The declarative (sklearn-style) modelling API: capyllary.model."""

import numpy as np
import pytest

skfem = pytest.importorskip("skfem")

from capyllary.model import (  # noqa: E402
    BrooksCorey,
    Column,
    Concentration,
    Fixed,
    Gardner,
    Head,
    Inversion,
    LayeredSection,
    Model,
    Poromechanics,
    Rain,
    Rectangle,
    Richards,
    Transport,
    VanGenuchten,
)


def test_bc_field_tags_not_clobbered():
    # regression: `field` is a ClassVar, so positional value doesn't overwrite it
    assert Head("top", -0.1).field == "head"
    assert Concentration("top", 1.0).field == "concentration"
    assert Concentration("top", 1.0).value == 1.0
    assert Fixed("bottom").field == "displacement"


def test_1d_flow_and_derived_fields():
    soil = VanGenuchten(alpha=2.0, n=1.6, Ks=1e-5, theta_r=0.05, theta_s=0.40)
    m = Model(domain=Column(1.0, 80), material=soil,
              bcs=[Head("bottom", 0.0), Rain("top", 1e-6)],
              ic=lambda x: -0.3 * x[0])
    sol = m.solve(steady=True)
    assert np.all(np.isfinite(sol.head))
    assert sol.head[np.argmin(sol.coords[0])] == pytest.approx(0.0, abs=1e-6)
    Se = sol.saturation
    assert np.all((Se > 0) & (Se <= 1.0 + 1e-9))
    th = sol.water_content
    assert np.all((th >= soil.theta_r - 1e-9) & (th <= soil.theta_s + 1e-9))


def test_get_set_params_roundtrip():
    soil = VanGenuchten(alpha=2.0, n=1.6, Ks=1e-5, theta_r=0.05, theta_s=0.40)
    m = Model(domain=Column(1.0, 10), material=soil)
    assert m.get_params()["alpha"] == 2.0
    m2 = m.set_params(alpha=3.0, n=2.0)
    assert m2.material.alpha == 3.0 and m2.material.n == 2.0
    assert m.material.alpha == 2.0          # original unchanged (immutable)


def test_gardner_and_brooks_corey_run():
    g = Model(domain=Column(2.0, 80),
              material=Gardner(a=2.0, Ks=1e-5, theta_r=0.05, theta_s=0.40),
              bcs=[Head("bottom", 0.0), Rain("top", 2e-6)],
              ic=lambda x: -0.3 * x[0])
    assert np.all(np.isfinite(g.solve(steady=True).head))

    bc = Model(domain=Column(1.0, 60),
               material=BrooksCorey(alpha=1.5, lam=0.5, Ks=1e-5,
                                    theta_r=0.05, theta_s=0.40),
               bcs=[Head("bottom", 0.0), Head("top", -1.0)], ic=-0.5)
    assert np.all(np.isfinite(bc.solve(steady=True).head))


def test_layered_capillary_barrier():
    # A well-posed capillary barrier: realistic recharge (q << Ks_silt, so the
    # barrier diverts flow and a physical steady state exists) and a moderate
    # fine/coarse contrast (the sand never gets pathologically dry, which would
    # make K and C -> 0 and the problem ill-conditioned).  Solved transient-to-
    # steady — the *steady* solver is ill-posed where conductivity -> 0.
    silt = VanGenuchten(alpha=1.0, n=1.8, Ks=3e-6, theta_r=0.07, theta_s=0.45)
    sand = VanGenuchten(alpha=3.0, n=2.5, Ks=3e-5, theta_r=0.06, theta_s=0.38)
    loam = VanGenuchten(alpha=2.0, n=1.5, Ks=8e-6, theta_r=0.06, theta_s=0.40)
    dom = (LayeredSection(length=20, H=8, x1=5, x2=11, slope=0.75, nx=40, n_body=10)
           .body(loam).cover(sand, 0.5, 2).cover(silt, 0.8, 3))
    m = Model(domain=dom, bcs=[Rain("surface", 1e-7), Head("base", 0.0)], ic=-1.0)
    sol = m.solve(steady=False, dt=1e5, steps=100)
    assert np.all(np.isfinite(sol.head))
    assert np.abs(sol.head).max() < 10.0          # physical heads, not blow-up
    # the capillary break: a layered domain produces a spread of saturations
    assert sol.saturation.min() < 0.6 < sol.saturation.max()


def test_steady_solve_guards_ill_posed_capillary_barrier():
    # rain ~ Ks with no down-slope outlet has no physical steady state; the
    # steady solver must refuse the non-physical (|psi|->1e5) result, not return it.
    silt = VanGenuchten(alpha=1.0, n=1.6, Ks=2e-6, theta_r=0.06, theta_s=0.45)
    sand = VanGenuchten(alpha=5.0, n=3.0, Ks=5e-5, theta_r=0.04, theta_s=0.38)
    loam = VanGenuchten(alpha=2.0, n=1.5, Ks=8e-6, theta_r=0.06, theta_s=0.40)
    dom = (LayeredSection(length=20, H=8, x1=5, x2=11, slope=1.0, nx=45, n_body=10)
           .body(loam).cover(sand, 0.5, 2).cover(silt, 0.8, 3))
    m = Model(domain=dom, bcs=[Rain("surface", 1e-6), Head("base", 0.0)],
              ic=lambda x: -x[1])
    with pytest.raises(RuntimeError, match="ill-posed|non-physical"):
        m.solve(steady=True, newton_maxit=100)


def test_coupled_flow_mechanics_transport():
    m = Model(
        domain=Rectangle(1, 1, nx=10, ny=10),
        material=VanGenuchten(alpha=2.0, n=1.6, Ks=1e-4, theta_r=0.05, theta_s=0.40),
        physics=Richards() + Poromechanics(biot=0.5) + Transport(alpha_L=0.03),
        bcs=[Head("top", -0.02), Head("bottom", -0.5), Fixed("bottom"),
             Concentration("top", 1.0)],
        ic=-0.5,
    )
    sol = m.solve(dt=200, steps=5)
    assert np.all(np.isfinite(sol.head))
    assert sol.displacement is not None and np.abs(sol.displacement).max() > 0
    assert sol.concentration.max() > 0.5          # plume injected & advected


def test_inversion_recovers_alpha():
    true = VanGenuchten(alpha=2.5, n=1.6, Ks=1e-5, theta_r=0.05, theta_s=0.40)
    dom = Column(1.0, 60)
    bcs = [Head("bottom", 0.0), Rain("top", 1e-6)]
    ic = lambda x: -0.3 * x[0]
    data = Model(domain=dom, material=true, bcs=bcs, ic=ic).solve(steady=True).head
    idx = np.arange(0, dom.basis().N, 6)

    guess = true.set_params(alpha=1.2, n=1.4)
    m = Model(domain=dom, material=guess, bcs=bcs, ic=ic)
    inv = Inversion(m, unknowns=["alpha", "n"], observe=idx, data=data[idx],
                    max_iter=50).fit()
    assert inv.params_["alpha"] == pytest.approx(2.5, abs=1e-2)
    assert inv.params_["n"] == pytest.approx(1.6, abs=1e-2)
    assert inv.loss_[-1] < 1e-6 * inv.loss_[0]
