"""Block-preconditioned iterative linear solver matches the direct solve."""

import numpy as np
import pytest

skfem = pytest.importorskip("skfem")

from skfem import MeshTet, MeshTri  # noqa: E402

from capyllary.adapters import poromechanics as pm  # noqa: E402
from capyllary.adapters.boundary import DirichletBC  # noqa: E402

FLOW = dict(alpha=2.0, n=1.6, k_s=1e-5, theta_r=0.05, theta_s=0.40)


def test_iterative_matches_direct_2d():
    mesh = MeshTri().refined(3)
    pbasis, ubasis = pm.biot_bases(mesh)
    model = pm.BiotModel(gravity_dir=1, **FLOW)
    top = lambda x: np.isclose(x[1], 1.0)
    bot = lambda x: np.isclose(x[1], 0.0)
    bcs = [DirichletBC(top, -0.05), DirichletBC(bot, -1.0)]
    kw = dict(flow_bcs=bcs, u_fixed=bot, ic=-1.0, dt=600.0, nsteps=3,
              newton_tol=1e-10)

    psi_d, u_d = pm.solve_biot(pbasis, ubasis, model, linear_solver="direct", **kw)
    psi_i, u_i = pm.solve_biot(pbasis, ubasis, model, linear_solver="iterative", **kw)
    assert np.allclose(psi_d, psi_i, atol=1e-8)
    assert np.allclose(u_d, u_i, atol=1e-10)


def test_iterative_matches_direct_3d():
    mesh = MeshTet().refined(1)
    pbasis, ubasis = pm.biot_bases(mesh)
    model = pm.BiotModel(gravity_dir=2, **FLOW)
    top = lambda x: np.isclose(x[2], 1.0)
    bot = lambda x: np.isclose(x[2], 0.0)
    bcs = [DirichletBC(top, -0.05), DirichletBC(bot, -1.0)]
    kw = dict(flow_bcs=bcs, u_fixed=bot, ic=-1.0, dt=600.0, nsteps=2,
              newton_tol=1e-10)

    psi_d, u_d = pm.solve_biot(pbasis, ubasis, model, linear_solver="direct", **kw)
    psi_i, u_i = pm.solve_biot(pbasis, ubasis, model, linear_solver="iterative", **kw)
    assert np.allclose(psi_d, psi_i, atol=1e-8)
    assert np.allclose(u_d, u_i, atol=1e-10)


def test_iterative_works_with_taylor_hood():
    mesh = MeshTri().refined(2)
    pbasis, ubasis = pm.biot_bases(mesh, stable=True)
    model = pm.BiotModel(gravity_dir=1, **FLOW)
    top = lambda x: np.isclose(x[1], 1.0)
    bot = lambda x: np.isclose(x[1], 0.0)
    bcs = [DirichletBC(top, -0.05), DirichletBC(bot, -1.0)]
    kw = dict(flow_bcs=bcs, u_fixed=bot, ic=-1.0, dt=600.0, nsteps=2,
              newton_tol=1e-10)

    psi_d, u_d = pm.solve_biot(pbasis, ubasis, model, linear_solver="direct", **kw)
    psi_i, u_i = pm.solve_biot(pbasis, ubasis, model, linear_solver="iterative", **kw)
    assert np.allclose(psi_d, psi_i, atol=1e-8)
    assert np.allclose(u_d, u_i, atol=1e-10)
