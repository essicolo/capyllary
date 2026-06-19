"""Implicit-adjoint parameter gradient vs finite-difference of the full solve.

This is the SimPEG-discipline check (spec §9): the adjoint gradient of an
objective through the *converged* steady Richards solve must match a central
finite difference that re-solves the nonlinear PDE for each perturbation.
"""

import numpy as np
import pytest

skfem = pytest.importorskip("skfem")

from skfem import Basis, ElementLineP1, MeshLine  # noqa: E402

from capyllary.adapters import adjoint  # noqa: E402
from capyllary.adapters import skfem as adapter  # noqa: E402


def _setup(nelems=20, length=1.0):
    mesh = MeshLine(np.linspace(0.0, length, nelems + 1))
    basis = Basis(mesh, ElementLineP1())
    z = mesh.p[0]
    top = basis.get_dofs(lambda x: np.isclose(x[0], length)).flatten()
    bot = basis.get_dofs(lambda x: np.isclose(x[0], 0.0)).flatten()
    dirichlet = np.concatenate([top, bot])
    return basis, z, dirichlet, top, bot


def _solve(params, basis, z, dirichlet, top, bot, psi_top=-0.1, psi_bottom=-1.0):
    model = adapter.RichardsModel(**params)
    # linear initial guess between the two Dirichlet heads (robust steady start)
    psi0 = psi_top * z + psi_bottom * (1.0 - z)
    psi0[top] = psi_top
    psi0[bot] = psi_bottom
    psi = adapter.solve_richards_steady(basis, model, dirichlet, psi_init=psi0)
    return model, psi


BASE = dict(alpha=2.0, n=1.6, k_s=1e-5, theta_r=0.05, theta_s=0.40)


# NB: k_s is intentionally NOT tested — steady flow under two Dirichlet heads is
# invariant to a uniform scaling of K, so dJ/dk_s == 0 (a degenerate direction).
@pytest.mark.parametrize("param,rel_step", [("alpha", 1e-6), ("n", 1e-6)])
def test_adjoint_matches_finite_difference(param, rel_step):
    basis, z, dirichlet, top, bot = _setup()

    # target state at the true parameters -> least-squares misfit objective
    _, psi_star = _solve(BASE, basis, z, dirichlet, top, bot)

    # evaluate gradient at a perturbed parameter set
    p0 = dict(BASE)
    p0[param] = BASE[param] * 1.5
    model, psi = _solve(p0, basis, z, dirichlet, top, bot)

    # J = 1/2 ||psi - psi_star||^2  ->  dJ/du = psi - psi_star
    dJ_du = psi - psi_star
    grads, _ = adjoint.steady_parameter_gradient(
        basis, model, psi, dirichlet, dJ_du, [param]
    )
    g_adjoint = grads[param]

    # central finite difference of J through the full nonlinear solve
    def objective(pval):
        pp = dict(p0)
        pp[param] = pval
        _, psi_p = _solve(pp, basis, z, dirichlet, top, bot)
        return 0.5 * np.sum((psi_p - psi_star) ** 2)

    h = p0[param] * rel_step
    g_fd = (objective(p0[param] + h) - objective(p0[param] - h)) / (2.0 * h)

    denom = max(abs(g_adjoint), abs(g_fd), 1e-30)
    assert abs(g_adjoint - g_fd) / denom < 1e-4, (
        f"{param}: adjoint={g_adjoint:.6e} fd={g_fd:.6e}"
    )
