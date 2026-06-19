"""Dimension-generic Biot poromechanics: 1D / 2D / 3D (skipped without skfem)."""

import numpy as np
import pytest

skfem = pytest.importorskip("skfem")

from skfem import MeshLine, MeshTet, MeshTri  # noqa: E402

from capyllary.adapters import poromechanics as pm  # noqa: E402
from capyllary.adapters import skfem as A  # noqa: E402
from capyllary.adapters.boundary import DirichletBC  # noqa: E402

FLOW = dict(alpha=2.0, n=1.6, k_s=1e-5, theta_r=0.05, theta_s=0.40)


def test_2d_runs_and_couples():
    # unit square, gravity along +y (axis 1); wet the top edge.
    mesh = MeshTri().refined(3)
    pbasis, ubasis = pm.biot_bases(mesh)
    model = pm.BiotModel(young=1e7, poisson=0.25, biot=1.0, gravity_dir=1, **FLOW)

    top = lambda x: np.isclose(x[1], 1.0)
    bot = lambda x: np.isclose(x[1], 0.0)
    flow_bcs = [DirichletBC(top, -0.05), DirichletBC(bot, -1.0)]

    psi, u = pm.solve_biot(
        pbasis, ubasis, model, flow_bcs=flow_bcs, u_fixed=bot,
        ic=-1.0, dt=600.0, nsteps=3,
    )
    assert psi.shape == (pbasis.N,)
    assert u.shape == (ubasis.N,)  # vector field: d * nnodes
    assert ubasis.N == mesh.p.shape[1] * 2
    assert np.all(np.isfinite(psi)) and np.all(np.isfinite(u))
    # head Dirichlet honored on the top edge
    topdofs = pbasis.get_dofs(top).flatten()
    assert np.allclose(psi[topdofs], -0.05, atol=1e-6)
    # mechanics responds to the pore-pressure forcing (coupling alive)
    assert np.max(np.abs(u)) > 0.0


def test_2d_uncoupled_limit_matches_flow_only():
    # biot = 0 and no perm feedback -> the head field must equal a flow-only
    # Richards solve on the SAME mesh, in 2-D.
    mesh = MeshTri().refined(2)
    pbasis, ubasis = pm.biot_bases(mesh)
    model = pm.BiotModel(
        young=1e7, poisson=0.25, biot=0.0, perm_feedback=False,
        gravity_dir=1, **FLOW,
    )
    top = lambda x: np.isclose(x[1], 1.0)
    bot = lambda x: np.isclose(x[1], 0.0)
    flow_bcs = [DirichletBC(top, -0.05), DirichletBC(bot, -1.0)]

    psi, u = pm.solve_biot(
        pbasis, ubasis, model, flow_bcs=flow_bcs, u_fixed=bot,
        ic=-1.0, dt=600.0, nsteps=4, newton_tol=1e-11,
    )
    # flow-only reference on the same scalar basis (gravity along +y)
    rmodel = A.RichardsModel(**FLOW, gravity_dir=1)
    psi_ref = A.solve_richards(
        pbasis, rmodel, flow_bcs, ic=-1.0, dt=600.0, nsteps=4, newton_tol=1e-11,
    )
    assert np.allclose(psi, psi_ref, atol=1e-4)
    assert np.allclose(u, 0.0, atol=1e-9)  # no forcing -> no displacement


def test_3d_smoke():
    # a coarse unit cube; just confirm the same code path runs in 3-D.
    mesh = MeshTet().refined(1)
    pbasis, ubasis = pm.biot_bases(mesh)
    model = pm.BiotModel(young=1e7, poisson=0.25, biot=1.0, gravity_dir=2, **FLOW)
    top = lambda x: np.isclose(x[2], 1.0)
    bot = lambda x: np.isclose(x[2], 0.0)
    flow_bcs = [DirichletBC(top, -0.05), DirichletBC(bot, -1.0)]

    psi, u = pm.solve_biot(
        pbasis, ubasis, model, flow_bcs=flow_bcs, u_fixed=bot,
        ic=-1.0, dt=600.0, nsteps=2,
    )
    assert ubasis.N == mesh.p.shape[1] * 3
    assert np.all(np.isfinite(psi)) and np.all(np.isfinite(u))
    assert np.max(np.abs(u)) > 0.0
