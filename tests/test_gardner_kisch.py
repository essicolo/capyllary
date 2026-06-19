"""Numerical Gardner steady drainage vs the Gardner/Kisch analytical profile."""

import numpy as np
import pytest

skfem = pytest.importorskip("skfem")

from capyllary.adapters import skfem as cap  # noqa: E402
from capyllary.adapters.boundary import DirichletBC, NeumannBC  # noqa: E402
from capyllary.validate import oracle  # noqa: E402


def test_gardner_steady_matches_kisch():
    # steady evaporation/drainage above a water table, Gardner K = Ks e^{a psi}.
    H, a, Ks, q = 1.0, 2.0, 1e-5, 5e-7   # q < capillary-height limit -> profile exists
    basis, z = cap.make_line_basis(length=H, nelems=120)
    model = cap.GardnerModel(a=a, k_s=Ks, theta_r=0.05, theta_s=0.40)

    bcs = [
        DirichletBC(lambda x: np.isclose(x[0], 0.0), 0.0),    # water table at base
        NeumannBC(lambda x: np.isclose(x[0], H), flux=q),     # upward evaporation
    ]
    psi = cap.solve_richards(
        basis, model, bcs, ic=-0.1 * z, dt=1.0, nsteps=1, steady=True,
        newton_tol=1e-11, newton_maxit=80,
    )
    ana = oracle.gardner_steady_head(z, q=q, k_s=Ks, a=a, psi_bottom=0.0)

    assert np.all(np.isfinite(ana))           # flux is below the capillary limit
    assert np.max(np.abs(psi - ana)) < 1e-4   # numerical matches the closed form
