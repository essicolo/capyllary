"""One-way coupled transport on the n-D Biot flow field."""

import numpy as np
import pytest

skfem = pytest.importorskip("skfem")

from skfem import MeshTri  # noqa: E402

from capyllary.adapters import poromechanics as pm  # noqa: E402
from capyllary.adapters.boundary import DirichletBC  # noqa: E402

FLOW = dict(alpha=2.0, n=1.6, k_s=1e-4, theta_r=0.05, theta_s=0.40)


def _square():
    mesh = MeshTri().refined(3)
    pbasis, ubasis = pm.biot_bases(mesh)
    return mesh, pbasis, ubasis


def test_transport_runs_and_is_one_way():
    mesh, pbasis, ubasis = _square()
    model = pm.BiotModel(gravity_dir=1, **FLOW)
    top = lambda x: np.isclose(x[1], 1.0)
    bot = lambda x: np.isclose(x[1], 0.0)
    flow_bcs = [DirichletBC(top, -0.02), DirichletBC(bot, -1.0)]
    c_bcs = [DirichletBC(top, 1.0)]  # contaminant enters at the (wet) top
    tp = pm.TransportParams(alpha_L=0.05, alpha_T=0.005, D_m=1e-9)

    kw = dict(flow_bcs=flow_bcs, u_fixed=bot, ic=-1.0, dt=300.0, nsteps=4)
    psi, u, c = pm.solve_biot(pbasis, ubasis, model, transport=tp, c_bcs=c_bcs, **kw)
    psi0, u0 = pm.solve_biot(pbasis, ubasis, model, **kw)  # no transport

    # one-way coupling: presence of transport must not perturb flow/mechanics
    assert np.allclose(psi, psi0, atol=1e-10)
    assert np.allclose(u, u0, atol=1e-12)

    # concentration: finite, inflow honored, near-physical band (un-stabilized)
    assert np.all(np.isfinite(c))
    topdofs = pbasis.get_dofs(top).flatten()
    assert np.allclose(c[topdofs], 1.0, atol=1e-9)
    assert c.min() > -0.2 and c.max() < 1.0 + 1e-6


def test_transport_history_shape():
    mesh, pbasis, ubasis = _square()
    model = pm.BiotModel(gravity_dir=1, **FLOW)
    top = lambda x: np.isclose(x[1], 1.0)
    bot = lambda x: np.isclose(x[1], 0.0)
    flow_bcs = [DirichletBC(top, -0.02), DirichletBC(bot, -1.0)]
    tp = pm.TransportParams()

    out = pm.solve_biot(
        pbasis, ubasis, model, flow_bcs=flow_bcs, u_fixed=bot, ic=-1.0,
        dt=300.0, nsteps=3, transport=tp, c_bcs=[DirichletBC(top, 1.0)],
        return_history=True,
    )
    psi_h, u_h, c_h = out
    assert psi_h.shape == (4, pbasis.N)
    assert u_h.shape == (4, ubasis.N)
    assert c_h.shape == (4, pbasis.N)
