"""Coupled flow-mechanics-transport block assembly (skipped without skfem)."""

import numpy as np
import pytest

skfem = pytest.importorskip("skfem")

from capyllary.adapters import coupled  # noqa: E402
from capyllary.adapters import skfem as adapter  # noqa: E402


def test_coupled_runs_and_is_physical():
    model = coupled.CoupledModel()
    z, psi, u, c = coupled.solve_coupled_1d(
        model, nelems=10, nsteps=4, dt=600.0, psi_top=-0.1, psi_bottom=-1.0
    )
    assert np.all(np.isfinite(psi))
    assert np.all(np.isfinite(u))
    assert np.all(np.isfinite(c))
    # heads honor the imposed Dirichlet data
    assert np.isclose(psi[np.argmax(z)], -0.1, atol=1e-6)
    assert np.isclose(psi[np.argmin(z)], -1.0, atol=1e-6)
    # mechanics actually responds to the pore-pressure forcing (coupling alive)
    assert np.max(np.abs(u)) > 0.0
    assert np.isclose(u[np.argmin(z)], 0.0, atol=1e-12)  # base fixed
    # concentration stays in a near-physical band.  Small over/undershoots are
    # the expected un-stabilized Galerkin wiggles at the advective front —
    # SUPG/upwind stabilization lives in a neighbouring module, not here
    # (spec §5/§10).
    assert c.min() > -0.1
    assert c.max() < 1.0 + 1e-6
    assert np.isclose(c[np.argmax(z)], 1.0, atol=1e-9)  # top inflow honored


def test_uncoupled_limit_matches_standalone_richards():
    # b = 0 and no permeability feedback -> the flow block must reproduce the
    # dedicated Richards solver exactly (same discrete equations).
    flow = dict(alpha=2.0, n=1.6, k_s=1e-5, theta_r=0.05, theta_s=0.40)
    model = coupled.CoupledModel(biot=0.0, perm_feedback=False, **flow)

    z, psi, u, c = coupled.solve_coupled_1d(
        model,
        nelems=12,
        nsteps=6,
        dt=600.0,
        psi_top=-0.1,
        psi_bottom=-1.5,
        psi_init=-1.5,
    )

    z_ref, psi_ref = adapter.solve_richards_1d(
        nelems=12,
        nsteps=6,
        dt=600.0,
        psi_top=-0.1,
        psi_bottom=-1.5,
        psi_init=-1.5,
        **flow,
    )

    # same discrete equations; the residual differs only by each solver's Newton
    # stopping tolerance (analytic-tangent vs FD-tangent), hence ~1e-5 agreement.
    assert np.allclose(psi, psi_ref, atol=1e-4)
    # with b = 0 there is no mechanical forcing -> displacement stays zero
    assert np.allclose(u, 0.0, atol=1e-10)
