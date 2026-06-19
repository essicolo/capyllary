"""Analytic block Jacobian vs finite difference, and Taylor-Hood elements."""

import numpy as np
import pytest

skfem = pytest.importorskip("skfem")

import scipy.sparse as sp  # noqa: E402
from skfem import MeshTri  # noqa: E402

from capyllary.adapters import poromechanics as pm  # noqa: E402
from capyllary.adapters import skfem as A  # noqa: E402
from capyllary.adapters.boundary import DirichletBC  # noqa: E402

FLOW = dict(alpha=2.0, n=1.6, k_s=1e-5, theta_r=0.05, theta_s=0.40)


def _rel_fro(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    denom = np.linalg.norm(b) + 1e-30
    return np.linalg.norm(a - b) / denom


@pytest.mark.parametrize("stable", [False, True])
def test_analytic_tangent_matches_finite_difference(stable):
    mesh = MeshTri().refined(1)
    pbasis, ubasis = pm.biot_bases(mesh, stable=stable)
    model = pm.BiotModel(gravity_dir=1, **FLOW)
    Np, Nu = pbasis.N, ubasis.N
    ez = A.gravity_field(pbasis, model.gravity_dir)
    dt = 600.0

    rng = np.random.default_rng(0)
    psi = rng.uniform(-1.5, -0.2, Np)
    u = rng.uniform(-1e-4, 1e-4, Nu)
    psi_old = psi - 0.05
    u_old = u - 1e-5  # non-trivial eps_v_old -> exercises the Biot storage block

    # analytic monolithic tangent (no BC rows)
    A_pp, A_pu, A_up, A_uu = pm._tangent_blocks(model, pbasis, ubasis, ez, dt, psi, u)
    Jblk = {"pp": A_pp.toarray(), "pu": A_pu.toarray(),
            "up": A_up.toarray(), "uu": A_uu.toarray()}

    # central finite difference of the (no-BC) residual
    def res(U):
        Rpsi, Ru = pm._residual_blocks(
            model, pbasis, ubasis, ez, dt, U[:Np], U[Np:], psi_old, u_old
        )
        return np.concatenate([Rpsi, Ru])

    U0 = np.concatenate([psi, u])
    ndof = U0.size
    Jfd = np.zeros((ndof, ndof))
    for j in range(ndof):
        h = 1e-6 * max(1.0, abs(U0[j]))
        up, um = U0.copy(), U0.copy()
        up[j] += h
        um[j] -= h
        Jfd[:, j] = (res(up) - res(um)) / (2.0 * h)

    fd = {"pp": Jfd[:Np, :Np], "pu": Jfd[:Np, Np:],
          "up": Jfd[Np:, :Np], "uu": Jfd[Np:, Np:]}
    for k in ("pp", "pu", "up", "uu"):
        assert _rel_fro(Jblk[k], fd[k]) < 1e-5, f"block {k} mismatch (stable={stable})"


def test_analytic_and_fd_solvers_agree():
    mesh = MeshTri().refined(2)
    pbasis, ubasis = pm.biot_bases(mesh)
    model = pm.BiotModel(gravity_dir=1, **FLOW)
    top = lambda x: np.isclose(x[1], 1.0)
    bot = lambda x: np.isclose(x[1], 0.0)
    bcs = [DirichletBC(top, -0.05), DirichletBC(bot, -1.0)]
    kw = dict(flow_bcs=bcs, u_fixed=bot, ic=-1.0, dt=600.0, nsteps=2, newton_tol=1e-10)

    psi_a, u_a = pm.solve_biot(pbasis, ubasis, model, jacobian="analytic", **kw)
    psi_f, u_f = pm.solve_biot(pbasis, ubasis, model, jacobian="fd", **kw)
    assert np.allclose(psi_a, psi_f, atol=1e-7)
    assert np.allclose(u_a, u_f, atol=1e-9)


def test_taylor_hood_runs_and_reduces():
    # P2 displacement / P1 head: more u-dofs than nodes; uncoupled limit matches
    # the flow-only solve on the P1 head basis.
    mesh = MeshTri().refined(2)
    pbasis, ubasis = pm.biot_bases(mesh, stable=True)
    assert ubasis.N > mesh.p.shape[1] * 2  # P2 vector has edge dofs too

    top = lambda x: np.isclose(x[1], 1.0)
    bot = lambda x: np.isclose(x[1], 0.0)
    bcs = [DirichletBC(top, -0.05), DirichletBC(bot, -1.0)]

    model = pm.BiotModel(biot=0.0, perm_feedback=False, gravity_dir=1, **FLOW)
    psi, u = pm.solve_biot(
        pbasis, ubasis, model, flow_bcs=bcs, u_fixed=bot, ic=-1.0,
        dt=600.0, nsteps=3, newton_tol=1e-11,
    )
    rmodel = A.RichardsModel(**FLOW, gravity_dir=1)
    psi_ref = A.solve_richards(pbasis, rmodel, bcs, ic=-1.0, dt=600.0, nsteps=3,
                               newton_tol=1e-11)
    assert np.allclose(psi, psi_ref, atol=1e-4)
    assert np.allclose(u, 0.0, atol=1e-9)


def test_taylor_hood_coupled_runs():
    mesh = MeshTri().refined(2)
    pbasis, ubasis = pm.biot_bases(mesh, stable=True)
    model = pm.BiotModel(biot=1.0, gravity_dir=1, **FLOW)
    top = lambda x: np.isclose(x[1], 1.0)
    bot = lambda x: np.isclose(x[1], 0.0)
    bcs = [DirichletBC(top, -0.05), DirichletBC(bot, -1.0)]
    psi, u = pm.solve_biot(
        pbasis, ubasis, model, flow_bcs=bcs, u_fixed=bot, ic=-1.0,
        dt=600.0, nsteps=2,
    )
    assert np.all(np.isfinite(psi)) and np.all(np.isfinite(u))
    assert np.max(np.abs(u)) > 0.0
