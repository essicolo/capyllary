r"""Monolithic block assembly: flow ⊕ mechanics ⊕ transport (1-D reference).

The adapter marshals the core laws into a *single* coupled residual over the
fields :math:`U = [\psi,\, u,\, c]` (pressure head, displacement, concentration)
and drives it to convergence with Newton (spec §7).  The three blocks are
coupled exactly as the spec prescribes:

* **mechanics ← flow** : Bishop effective stress, pore pressure
  :math:`p_\text{eff} = \chi(S_e)\,\rho g\,(-\psi)` forces the skeleton;
* **flow ← mechanics** : porosity :math:`n(\varepsilon_v)` and a Kozeny-Carman
  permeability factor feed back into :math:`K_\text{eff}` (the solid fraction of
  the pore simplex moves with :math:`\varepsilon_v`);
* **transport ← flow** : the Darcy/seepage velocity and the hydrodynamic
  dispersion are built from the flow solution.

The adapter holds **no physics** — every coefficient comes from
:mod:`capyllary.core`.  Here the coupled tangent is assembled by a finite
difference of the monolithic residual (a black-box but exact-to-O(h) Jacobian
that needs no hand-derived cross blocks); :mod:`capyllary.adapters.poromechanics`
assembles the same tangent analytically from the core's local sensitivities.
Mixed/stable elements for Biot (RT / Taylor-Hood) are the natural extension in
higher dimensions.

The constitutive evaluations are pure; only the *assembly* lives here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core import conductivity as cond
from ..core import mechanics as mech
from ..core import retention as ret
from .skfem import require_skfem

__all__ = ["CoupledModel", "solve_coupled_1d"]


@dataclass
class CoupledModel:
    """Parameters for the 1-D coupled poromechanical transport problem."""

    # hydraulics (van Genuchten / Mualem)
    alpha: float = 2.0
    n: float = 1.6
    k_s: float = 1e-5
    theta_r: float = 0.05
    theta_s: float = 0.40
    L: float = 0.5
    # mechanics
    E: float = 1e7          # skeleton stiffness [Pa]
    biot: float = 1.0       # Biot coefficient b
    n0: float = 0.40        # reference porosity
    rho_g: float = 9810.0   # unit weight of water [Pa/m]
    perm_feedback: bool = True  # Kozeny-Carman n(eps_v) -> K coupling
    # transport
    alpha_L: float = 0.05   # longitudinal dispersivity [m]
    D_m: float = 1e-9       # molecular diffusion [m^2/s]

    # -- local constitutive responses (delegated to the core) ------------- #
    def saturation(self, psi):
        return ret.vg_effective_saturation(psi, self.alpha, self.n)

    def theta(self, psi):
        return ret.vg_water_content(
            psi, self.alpha, self.n, self.theta_r, self.theta_s
        )

    def k_eff(self, psi, eps_v):
        """Effective conductivity with porosity/permeability feedback."""
        se = self.saturation(psi)
        K = cond.hydraulic_conductivity(se, self.n, self.k_s, L=self.L)
        if not self.perm_feedback:
            return K
        n = mech.porosity_from_strain(self.n0, eps_v)
        factor = mech.kozeny_carman(1.0, n, self.n0)
        return K * factor

    def pore_pressure(self, psi):
        r"""Bishop equivalent pore pressure :math:`\chi(S_e)\,\rho g\,(-\psi)`."""
        se = self.saturation(psi)
        chi = mech.chi_bishop(se)
        return chi * self.rho_g * (-psi)


def solve_coupled_1d(
    model: CoupledModel | None = None,
    *,
    length=1.0,
    nelems=10,
    psi_top=-0.1,
    psi_bottom=-1.0,
    psi_init=-1.0,
    c_top=1.0,
    dt=600.0,
    nsteps=5,
    newton_tol=1e-9,
    newton_maxit=30,
    fd_eps=1e-7,
):
    r"""Solve the coupled system on a 1-D column; return ``(z, psi, u, c)``.

    Dirichlet data: heads ``psi_top``/``psi_bottom`` at the column ends, base
    displacement ``u(0)=0`` (top traction-free), inflow concentration ``c_top``
    at the top (base outflow natural).  Backward Euler in time, monolithic
    Newton with a finite-difference tangent.
    """
    skfem = require_skfem()
    from skfem import Basis, ElementLineP1, MeshLine
    from skfem import LinearForm
    from skfem.helpers import dot, grad

    if model is None:
        model = CoupledModel()

    mesh = MeshLine(np.linspace(0.0, length, nelems + 1))
    basis = Basis(mesh, ElementLineP1())
    z = mesh.p[0]
    N = basis.N

    # upward unit vector at quadrature points (gravity)
    xq = np.asarray(basis.global_coordinates())
    ez = np.zeros_like(xq)
    ez[0] = 1.0

    # field slices in the monolithic vector U = [psi, u, c]
    sl_psi = slice(0, N)
    sl_u = slice(N, 2 * N)
    sl_c = slice(2 * N, 3 * N)

    # Dirichlet dofs (node indices) and their prescribed values
    top = basis.get_dofs(lambda x: np.isclose(x[0], length)).flatten()
    bot = basis.get_dofs(lambda x: np.isclose(x[0], 0.0)).flatten()

    @LinearForm
    def flow_res(v, w):
        psi_q = np.asarray(w["psi"])
        head_grad = w["psi"].grad + ez
        theta = np.asarray(w["theta"])
        theta_old = np.asarray(w["theta_old"])
        keff = np.asarray(w["keff"])
        return (theta - theta_old) / w["dt"] * v + keff * dot(head_grad, grad(v))

    @LinearForm
    def mech_res(w_test, w):
        # E u' w' - b p_eff w' = 0
        peff = np.asarray(w["peff"])
        return model.E * dot(w["u"].grad, grad(w_test)) - model.biot * peff * dot(
            ez, grad(w_test)
        )

    @LinearForm
    def transport_res(q, w):
        c_q = np.asarray(w["c"])
        c_old = np.asarray(w["c_old"])
        vel = np.asarray(w["vel"])          # signed seepage velocity (z-comp)
        disp = np.asarray(w["disp"])        # scalar dispersion coefficient
        cgrad = w["c"].grad
        adv = vel * dot(cgrad, ez) * q      # vel . grad(c) * q
        dif = disp * dot(cgrad, grad(q))
        return (c_q - c_old) / w["dt"] * q + adv + dif

    def residual(U, U_old):
        psi = U[sl_psi]
        u = U[sl_u]
        c = U[sl_c]
        psi_old = U_old[sl_psi]
        c_old = U_old[sl_c]

        pf = basis.interpolate(psi)
        uf = basis.interpolate(u)
        cf = basis.interpolate(c)

        eps_v = np.asarray(uf.grad)[0]      # u' at quad points
        psi_q = np.asarray(pf)
        keff = model.k_eff(psi_q, eps_v)
        theta_q = model.theta(psi_q)
        theta_old_q = model.theta(np.asarray(basis.interpolate(psi_old)))
        peff = model.pore_pressure(psi_q)

        # seepage velocity and dispersion from the flow solution
        head_grad_z = np.asarray(pf.grad)[0] + 1.0
        darcy = -keff * head_grad_z         # Darcy flux (z-component)
        vel = darcy / np.maximum(theta_q, 1e-6)
        disp = model.alpha_L * np.abs(vel) + model.D_m

        Rpsi = flow_res.assemble(
            basis, psi=pf, theta=theta_q, theta_old=theta_old_q, keff=keff, dt=dt
        )
        Ru = mech_res.assemble(basis, u=uf, peff=peff)
        Rc = transport_res.assemble(
            basis, c=cf, c_old=basis.interpolate(c_old), vel=vel, disp=disp, dt=dt
        )

        R = np.concatenate([Rpsi, Ru, Rc])

        # strong Dirichlet rows: replace residual with (value - target)
        R[sl_psi.start + top] = psi[top] - psi_top
        R[sl_psi.start + bot] = psi[bot] - psi_bottom
        R[sl_u.start + bot] = u[bot] - 0.0
        R[sl_c.start + top] = c[top] - c_top
        return R

    def numerical_jacobian(fn, U):
        R0 = fn(U)
        ndof = U.size
        Jac = np.zeros((ndof, ndof))
        for j in range(ndof):
            h = fd_eps * max(1.0, abs(U[j]))
            Up = U.copy()
            Up[j] += h
            Jac[:, j] = (fn(Up) - R0) / h
        return Jac

    # initial state
    U = np.zeros(3 * N)
    U[sl_psi] = psi_init
    U[sl_psi][top] = psi_top
    U[sl_psi][bot] = psi_bottom
    # (concentration starts clean; displacement at rest)

    for _step in range(nsteps):
        U_old = U.copy()
        for _it in range(newton_maxit):
            R = residual(U, U_old)
            if np.linalg.norm(R) < newton_tol:
                break
            Jac = numerical_jacobian(lambda u: residual(u, U_old), U)
            dU = np.linalg.solve(Jac, -R)
            U = U + dU
            if np.linalg.norm(dU) < newton_tol:
                break

    return z, U[sl_psi], U[sl_u], U[sl_c]
