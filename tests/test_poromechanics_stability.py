"""Taylor-Hood inf-sup stability in the undrained limit (vs unstable P1-P1).

An undrained surface-load step on a saturated, low-permeability square: the pore
pressure is constrained almost incompressibly.  Equal-order P1-P1
displacement/pressure violates the inf-sup (LBB) condition and the pressure
develops a huge spurious checkerboard; Taylor-Hood (P2 displacement / P1
pressure) is stable and stays physical.

Units here are nondimensional (E ~ 1, rho g ~ 1, load ~ 0.1) so the monolithic
matrix is well-conditioned and the instability — not round-off — is what shows.
"""

import numpy as np
import pytest

skfem = pytest.importorskip("skfem")

from skfem import MeshTri  # noqa: E402

from capyllary.adapters import poromechanics as pm  # noqa: E402
from capyllary.adapters.boundary import DirichletBC  # noqa: E402


def _abs_roughness(mesh, psi):
    """RMS of ``psi_i - mean(neighbour psi)`` — large for a checkerboard mode."""
    nbr = [[] for _ in range(mesh.p.shape[1])]
    for a, b in mesh.facets.T:
        nbr[a].append(b)
        nbr[b].append(a)
    r = [psi[i] - np.mean(psi[nbr[i]]) for i in range(mesh.p.shape[1]) if nbr[i]]
    return float(np.sqrt(np.mean(np.square(r))))


def _solve(stable):
    mesh = MeshTri().refined(4)
    pbasis, ubasis = pm.biot_bases(mesh, stable=stable)
    top = lambda x: np.isclose(x[1], 1.0)
    bot = lambda x: np.isclose(x[1], 0.0)
    model = pm.BiotModel(
        young=1.0, poisson=0.3, biot=1.0, rho_g=1.0, perm_feedback=False,
        alpha=2.0, n=1.6, theta_r=0.05, theta_s=0.40, k_s=1e-4, gravity_dir=1,
    )
    psi, u = pm.solve_biot(
        pbasis, ubasis, model,
        flow_bcs=[DirichletBC(top, 0.0)],          # drained + pressure pin on top
        u_fixed=bot,                                # base clamped
        u_traction=[(top, np.array([0.0, -0.1]))],  # downward surface load
        ic=0.0, dt=1e-4, nsteps=1, newton_tol=1e-12, newton_maxit=10,
        damping=False,  # pure Newton: don't let the line search hide the instability
    )
    return mesh, psi


def test_taylor_hood_is_inf_sup_stable_vs_p1p1():
    mesh, psi_p1 = _solve(stable=False)
    _, psi_th = _solve(stable=True)

    m_p1 = np.max(np.abs(psi_p1))
    m_th = np.max(np.abs(psi_th))

    # Taylor-Hood: physical, O(load/stiffness); P1-P1: spurious blow-up.
    assert m_th < 5.0, f"Taylor-Hood pressure should be physical, got {m_th:.3g}"
    assert m_p1 > 50.0 * m_th, (
        f"expected P1-P1 checkerboard blow-up; |psi| P1P1={m_p1:.3g} TH={m_th:.3g}"
    )
    # and the pressure field is far smoother with Taylor-Hood
    assert _abs_roughness(mesh, psi_th) < 0.01 * _abs_roughness(mesh, psi_p1)
