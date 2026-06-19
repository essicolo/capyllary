"""Transient (time-reversed) adjoint gradient vs finite-difference of the solve.

Extends the steady SimPEG-discipline check (spec §6/§9) to a backward-Euler
trajectory: the discrete adjoint recursion's parameter gradient must match a
central finite difference that re-runs the whole transient solve.
"""

import numpy as np
import pytest

skfem = pytest.importorskip("skfem")

from capyllary.adapters import adjoint  # noqa: E402
from capyllary.adapters import skfem as A  # noqa: E402
from capyllary.adapters.boundary import DirichletBC, resolve_dofs  # noqa: E402

BASE = dict(alpha=2.0, n=1.6, k_s=1e-5, theta_r=0.05, theta_s=0.40)
DT, NSTEPS = 600.0, 5


def _bcs(length):
    return [
        DirichletBC(lambda x: np.isclose(x[0], length), -0.1),
        DirichletBC(lambda x: np.isclose(x[0], 0.0), -1.5),
    ]


def _trajectory(params, basis, length):
    model = A.RichardsModel(**params)
    hist = A.solve_richards(
        basis, model, _bcs(length), ic=-1.5, dt=DT, nsteps=NSTEPS,
        newton_tol=1e-11, return_history=True,
    )
    return model, hist


@pytest.mark.parametrize("param", ["alpha", "n"])
def test_transient_adjoint_matches_fd(param):
    basis, z = A.make_line_basis(1.0, nelems=16)
    length = z.max()
    dirichlet = np.concatenate(
        [resolve_dofs(basis, bc.where) for bc in _bcs(length)]
    )

    # reference trajectory at the true parameters
    _, hist_star = _trajectory(BASE, basis, length)

    # gradient evaluated at perturbed parameters
    p0 = dict(BASE)
    p0[param] = BASE[param] * 1.4
    model, hist = _trajectory(p0, basis, length)

    # all-step least squares: J = 1/2 sum_k ||psi_k - psi*_k||^2  (k = 1..K)
    dJ_dpsi = np.array([hist[k] - hist_star[k] for k in range(1, NSTEPS + 1)])
    grads = adjoint.transient_parameter_gradient(
        basis, model, hist, dirichlet, dJ_dpsi, [param], DT
    )
    g_adjoint = grads[param]

    def objective(pval):
        pp = dict(p0)
        pp[param] = pval
        _, h = _trajectory(pp, basis, length)
        return 0.5 * sum(
            np.sum((h[k] - hist_star[k]) ** 2) for k in range(1, NSTEPS + 1)
        )

    h = p0[param] * 1e-6
    g_fd = (objective(p0[param] + h) - objective(p0[param] - h)) / (2.0 * h)

    denom = max(abs(g_adjoint), abs(g_fd), 1e-30)
    assert abs(g_adjoint - g_fd) / denom < 1e-4, (
        f"{param}: adjoint={g_adjoint:.6e} fd={g_fd:.6e}"
    )
