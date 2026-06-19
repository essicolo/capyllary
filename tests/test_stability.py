"""Slope stability API: Janbu slices, FE stress field, and the critical search.

The headline check is cross-method: the limit-equilibrium (Janbu) and the FE
stress-based critical factors of safety agree for the same slope.
"""

import numpy as np
import pytest

pytest.importorskip("skfem")
pytest.importorskip("scipy")

from capyllary.model import Head, LayeredSection, Model, Rain, VanGenuchten  # noqa: E402
from capyllary.stability import (  # noqa: E402
    MohrCoulomb,
    critical_surface,
    elastic_stress_field,
    from_depths,
    janbu_fs,
    pore_pressure_from_solution,
)

GW = 9810.0
STRENGTH = MohrCoulomb(c=8e3, phi=26.0, gamma=19e3)


@pytest.fixture(scope="module")
def slope():
    """A loam cut slope with its steady flow solution (built once)."""
    loam = VanGenuchten(alpha=1.2, n=1.4, Ks=1e-5, theta_r=0.06, theta_s=0.42)
    dom = LayeredSection(length=20.0, H=8.0, x1=5.0, x2=11.0, slope=1.0,
                         nx=40, n_body=16).body(loam)
    sol = Model(domain=dom,
                bcs=[Head("base", 0.0), Head("bench", 0.0), Rain("surface", 1e-6)],
                ic=lambda x: -0.3 * x[1]).solve(steady=True, newton_maxit=80)
    return dom, sol


def test_mohr_coulomb_strength():
    mc = MohrCoulomb(c=5e3, phi=30.0, gamma=18e3)
    assert mc.tan_phi == pytest.approx(np.tan(np.radians(30.0)))
    assert mc.tau_f(0.0) == pytest.approx(5e3)              # cohesion intercept
    assert mc.tau_f(1e4) == pytest.approx(5e3 + 1e4 * mc.tan_phi)
    assert mc.tau_f(-1e4) == pytest.approx(5e3)             # tension: no friction


def test_surface_from_depths_daylights(slope):
    dom, _ = slope
    s = from_depths(dom.surface, 5.0, 11.0, [1.0, 2.0, 1.0])
    assert s(s.x_entry) == pytest.approx(dom.surface(s.x_entry), abs=1e-6)
    assert s(s.x_exit) == pytest.approx(dom.surface(s.x_exit), abs=1e-6)
    xm = np.linspace(5.5, 10.5, 20)
    assert np.all(s(xm) < dom.surface(xm))                 # interior below ground


def test_janbu_physical_trends(slope):
    dom, _ = slope
    surf = from_depths(dom.surface, 5.0, 11.0, [1.0, 2.5, 1.5])
    g = dom.surface

    def fs(c=8e3, phi=26.0, gamma=19e3):
        return janbu_fs(surf, g, MohrCoulomb(c, phi, gamma))

    assert fs(c=2e3) < fs(c=8e3) < fs(c=20e3)              # FS rises with c'
    assert fs(phi=15) < fs(phi=26) < fs(phi=35)           # FS rises with phi'
    assert fs(gamma=17e3) > fs(gamma=22e3)                # FS falls with weight


def test_janbu_rejects_invalid_surfaces(slope):
    dom, _ = slope
    g = dom.surface
    # a surface above the ground is kinematically impossible -> inf
    above = from_depths(lambda x: g(x) + 5.0, 5.0, 11.0, [1.0, 1.0, 1.0])
    assert not np.isfinite(janbu_fs(above, g, STRENGTH))


def test_fem_geostatic_stress(slope):
    dom, _ = slope
    _sxx, syy, _sxy, _ = elastic_stress_field(dom.mesh, E=2e7, nu=0.3, gamma=19e3)
    # vertical total stress under the crest ~ -gamma * depth (tension-positive)
    for depth in (2.0, 4.0):
        s = float(syy(2.0, 8.0 - depth))
        assert s == pytest.approx(-19e3 * depth, rel=0.2)


def test_janbu_and_fem_critical_fs_agree(slope):
    dom, sol = slope
    u = pore_pressure_from_solution(sol)
    kw = dict(x_bounds=(4.0, 12.0), n_nodes=3, seed=0, popsize=12, maxiter=25)
    lem = critical_surface(dom, STRENGTH, pore_pressure=u, method="janbu", **kw)
    fem = critical_surface(dom, STRENGTH, pore_pressure=u, method="fem", **kw)

    assert 0.8 < lem.fs < 2.5                               # physically sane
    assert 0.8 < fem.fs < 2.5
    # two independent methods bracket the same FS
    assert abs(lem.fs - fem.fs) / lem.fs < 0.3
    # the critical surface daylights within the slope face
    assert 4.0 <= lem.surface.x_entry < lem.surface.x_exit <= 12.0


def test_search_beats_a_guessed_surface(slope):
    dom, sol = slope
    u = pore_pressure_from_solution(sol)
    res = critical_surface(dom, STRENGTH, pore_pressure=u, method="janbu",
                           x_bounds=(4.0, 12.0), n_nodes=3, seed=0,
                           popsize=12, maxiter=25)
    guess = from_depths(dom.surface, 5.0, 11.0, [1.5, 2.0, 1.0])
    # the optimum is no worse than a hand-picked surface (usually strictly less)
    assert res.fs <= janbu_fs(guess, dom.surface, STRENGTH, u) + 1e-6
