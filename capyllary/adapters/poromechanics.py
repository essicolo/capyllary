r"""Dimension-generic unsaturated Biot poromechanics (``d in {1, 2, 3}``).

A monolithic, fully-implicit coupling of Richards flow and linear poroelasticity
with **vector displacement** and the **strain tensor** — the same weak form for
1-D, 2-D and 3-D (only the component count changes).  This is the
dimension-generic replacement for the scalar 1-D demo in
:mod:`capyllary.adapters.coupled`.

Fields: pressure head :math:`\psi` (scalar basis) and displacement
:math:`\mathbf u` (vector basis) on a shared mesh.

Mechanics — quasi-static equilibrium with Bishop effective stress (spec §5):

.. math::
    \int \boldsymbol\sigma'(\mathbf u) : \boldsymbol\varepsilon(\mathbf v)
      + \int b\,p_\text{eff}(\psi)\,\nabla\!\cdot\mathbf v = 0, \qquad
    \boldsymbol\sigma' = \lambda\,\mathrm{tr}(\boldsymbol\varepsilon)\mathbf I
                       + 2\mu\,\boldsymbol\varepsilon, \quad
    p_\text{eff} = \chi(S_e)\,\rho g\,\psi .

Flow — Richards with the porosity/permeability feedback driven by the
volumetric strain :math:`\varepsilon_v = \nabla\!\cdot\mathbf u`:

.. math::
    \int \frac{\theta(\psi)-\theta^{\rm old}}{\Delta t} q
      + \int K_\text{eff}(\psi, \varepsilon_v)\,\nabla(\psi+z)\cdot\nabla q = 0 .

The coupled Newton tangent is assembled **analytically as a 2x2 block system**
(spec §7, "assemblage par blocs"): the diagonal blocks are the flow tangent and
the elasticity stiffness; the off-diagonal blocks are the two coupling
sensitivities, assembled as *mixed* forms between the head and displacement
bases.  The local material derivatives (capacity, ``dK_eff/dψ``,
``dK_eff/dε_v``, ``dp_eff/dψ``) come from the core by forward-mode AD — the core
exposes only local derivatives, reused inside the assembly.  A finite-difference
tangent is kept for verification (``jacobian="fd"``).

Element pairing: equal-order P1-P1 by default; pass ``stable=True`` to
:func:`biot_bases` for **Taylor-Hood** (P2 displacement / P1 head), which is
inf-sup stable in the undrained / incompressible limit.

The adapter holds no physics — every coefficient comes from
:mod:`capyllary.core`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..backends import diff
from ..core import conductivity as cond
from ..core import mechanics as mech
from ..core import retention as ret
from ..core import transport as tr
from .boundary import DirichletBC, NeumannBC, eval_bc_data, resolve_dofs
from .skfem import _neumann_load, gravity_field, require_skfem

__all__ = ["BiotModel", "TransportParams", "biot_bases", "solve_biot"]


@dataclass
class TransportParams:
    """Hydrodynamic-dispersion parameters for the one-way coupled transport.

    The species advection-dispersion equation rides on the *converged* flow
    velocity (spec §7: ``transport <- flow`` only), so it is a single linear
    solve per step — no back-coupling to flow/mechanics.  Advection here is
    un-stabilized Galerkin; SUPG/upwind lives in a neighbouring module
    (spec §5/§10).
    """

    alpha_L: float = 0.05   # longitudinal dispersivity [m]
    alpha_T: float = 0.005  # transverse dispersivity [m]
    D_m: float = 1e-9       # molecular diffusion [m^2/s]
    tortuosity: float = 1.0


@dataclass
class BiotModel:
    """Parameters for the dimension-generic unsaturated Biot problem."""

    # hydraulics (van Genuchten / Mualem)
    alpha: float = 2.0
    n: float = 1.6
    k_s: float = 1e-5
    theta_r: float = 0.05
    theta_s: float = 0.40
    L: float = 0.5
    # mechanics (linear elasticity + Biot)
    young: float = 1e7
    poisson: float = 0.25
    biot: float = 1.0
    n0: float = 0.40
    rho_g: float = 9810.0
    perm_feedback: bool = True
    # orientation: upward (elevation) axis index or unit vector
    gravity_dir: int = 0

    # -- elasticity ------------------------------------------------------- #
    def lame(self):
        """Lamé parameters ``(lambda, mu)`` from Young's modulus and Poisson."""
        E, nu = self.young, self.poisson
        lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        mu = E / (2.0 * (1.0 + nu))
        return lam, mu

    # -- hydraulics (values) --------------------------------------------- #
    def saturation(self, psi):
        return ret.vg_effective_saturation(psi, self.alpha, self.n)

    def theta(self, psi):
        return ret.vg_water_content(
            psi, self.alpha, self.n, self.theta_r, self.theta_s
        )

    def capacity(self, psi):
        return ret.vg_capacity(psi, self.alpha, self.n, self.theta_r, self.theta_s)

    def conductivity(self, psi):
        se = self.saturation(psi)
        return cond.hydraulic_conductivity(se, self.n, self.k_s, L=self.L)

    def kc_factor(self, eps_v):
        """Kozeny-Carman permeability factor from the volumetric strain."""
        if not self.perm_feedback:
            return np.ones_like(eps_v)
        n = mech.porosity_from_strain(self.n0, eps_v)
        return mech.kozeny_carman(1.0, n, self.n0)

    def k_eff(self, psi, eps_v):
        """Effective conductivity ``K(psi) * KC(n(eps_v))``."""
        return self.conductivity(psi) * self.kc_factor(eps_v)

    def pore_pressure(self, psi):
        r"""Bishop effective pore pressure :math:`\chi(S_e)\,\rho g\,\psi`."""
        return mech.chi_bishop(self.saturation(psi)) * self.rho_g * psi

    # -- local derivatives (forward-mode AD through the core) ------------- #
    def dK_dpsi(self, psi):
        r""":math:`dK/d\psi` (no KC factor); guarded at saturation like Richards."""
        psi_neg = np.where(psi < 0.0, psi, -1.0)
        se = self.saturation(psi_neg)
        dkr = cond.mvg_dkr_dse(se, self.n, L=self.L)
        dse = self.capacity(psi_neg) / (self.theta_s - self.theta_r)
        return np.where(psi < 0.0, self.k_s * dkr * dse, 0.0)

    def dkeff_dpsi(self, psi, eps_v):
        r""":math:`\partial K_\text{eff}/\partial\psi = (dK/d\psi)\,\mathrm{KC}`."""
        return self.dK_dpsi(psi) * self.kc_factor(eps_v)

    def dkeff_deps(self, psi, eps_v):
        r""":math:`\partial K_\text{eff}/\partial\varepsilon_v = K\,d\mathrm{KC}/d\varepsilon_v`."""
        if not self.perm_feedback:
            return np.zeros_like(eps_v)
        n0 = self.n0

        def factor(ev, *, xp=np):
            n = mech.porosity_from_strain(n0, ev, xp=xp)
            return mech.kozeny_carman(1.0, n, n0, xp=xp)

        _, dfac = diff.derivative(factor, eps_v)
        return self.conductivity(psi) * dfac

    def dpeff_dpsi(self, psi):
        r""":math:`\partial p_\text{eff}/\partial\psi` (carries :math:`d\chi/d\psi`)."""
        alpha, n, rho_g = self.alpha, self.n, self.rho_g

        def pe(p, *, xp=np):
            se = ret.vg_effective_saturation(p, alpha, n, xp=xp)
            return mech.chi_bishop(se, xp=xp) * rho_g * p

        _, d = diff.derivative(pe, psi)
        return d


def biot_bases(mesh, intorder=3, stable=False):
    """Build matched head + displacement bases on a shared mesh / quadrature.

    ``stable=False`` → equal-order P1-P1.  ``stable=True`` → **Taylor-Hood**
    (P2 displacement, P1 head), inf-sup stable for the undrained limit.  The two
    bases share the integration order so coupling coefficients (``eps_v`` for
    flow, ``p_eff`` for mechanics) and the mixed off-diagonal blocks line up at
    the same quadrature points.
    """
    require_skfem()
    from skfem import (
        Basis,
        ElementLineP1,
        ElementLineP2,
        ElementTetP1,
        ElementTetP2,
        ElementTriP1,
        ElementTriP2,
        ElementVector,
        MeshLine,
        MeshTet,
        MeshTri,
    )

    p1, p2 = {
        MeshLine: (ElementLineP1, ElementLineP2),
        MeshTri: (ElementTriP1, ElementTriP2),
        MeshTet: (ElementTetP1, ElementTetP2),
    }.get(type(mesh), (None, None))
    if p1 is None:
        raise TypeError(f"unsupported mesh type for biot_bases: {type(mesh).__name__}")

    pbasis = Basis(mesh, p1(), intorder=intorder)
    u_elem = p2() if stable else p1()
    ubasis = Basis(mesh, ElementVector(u_elem), intorder=intorder)
    return pbasis, ubasis


def _div_at_quad(uf):
    """Volumetric strain ``eps_v = div(u)`` at quadrature points, shape (ne, nq)."""
    g = np.asarray(uf.grad)  # (d, d, nelems, nqp): g[i, j] = du_i/dx_j
    return np.einsum("iijk->jk", g)


def _traction_load(ubasis, tractions, t):
    """Surface-traction load vector ``sum_i int_Gamma t . v ds`` (mechanics RHS)."""
    from skfem import FacetBasis, LinearForm
    from skfem.helpers import dot

    load = np.zeros(ubasis.N)
    if not tractions:
        return load
    mesh, elem = ubasis.mesh, ubasis.elem
    for where, tvec in tractions:
        fb = FacetBasis(mesh, elem, facets=mesh.facets_satisfying(where))
        xq = np.asarray(fb.global_coordinates())
        tv = np.asarray(eval_bc_data(tvec, xq, t), dtype=float)
        if tv.ndim == 1:  # constant vector -> broadcast to (d, ne, nq)
            tvq = np.zeros_like(xq)
            for i in range(xq.shape[0]):
                tvq[i] = tv[i]
        else:
            tvq = tv

        @LinearForm
        def _lf(v, w):
            return dot(w["t"], v)

        load = load + _lf.assemble(fb, t=tvq)
    return load


def _residual_blocks(model, pbasis, ubasis, ez, dt, psi, u, psi_old, u_old):
    """Flow + mechanics residual vectors (no BCs).

    The flow mass balance carries the **Biot storage term**
    :math:`b\\,\\partial\\varepsilon_v/\\partial t` (skeleton volume change
    drives fluid flow) alongside the water-content storage — the flow<-mechanics
    half of the symmetric Biot coupling.
    """
    from skfem import LinearForm
    from skfem.helpers import ddot, div, dot, eye, grad, sym_grad, trace

    lam, mu = model.lame()
    d = pbasis.mesh.p.shape[0]
    biot = model.biot

    pf = pbasis.interpolate(psi)
    uf = ubasis.interpolate(u)
    psi_q = np.asarray(pf)
    eps_v = _div_at_quad(uf)
    eps_v_old = _div_at_quad(ubasis.interpolate(u_old))

    keff = model.k_eff(psi_q, eps_v)
    theta = model.theta(psi_q)
    theta_old = model.theta(np.asarray(pbasis.interpolate(psi_old)))
    bstore = biot * (eps_v - eps_v_old) / dt
    pbiot = model.pore_pressure(psi_q)

    @LinearForm
    def flow_res(q, w):
        head_grad = w["psi"].grad + ez
        return ((w["theta"] - w["theta_old"]) / dt + w["bstore"]) * q + w[
            "keff"
        ] * dot(head_grad, grad(q))

    @LinearForm
    def mech_res(v, w):
        eps = sym_grad(w["u"])
        sig = 2.0 * mu * eps + eye(lam * trace(eps), d)
        return ddot(sig, sym_grad(v)) + biot * w["pbiot"] * div(v)

    Rpsi = flow_res.assemble(
        pbasis, psi=pf, theta=theta, theta_old=theta_old, keff=keff, bstore=bstore
    )
    Ru = mech_res.assemble(ubasis, u=uf, pbiot=pbiot)
    return Rpsi, Ru


def _elasticity_stiffness(model, ubasis):
    r"""Constant linear-elasticity stiffness ``A_uu`` (state-independent).

    The skeleton is linear-elastic, so its tangent depends only on the Lame
    parameters and the dimension — not on ``psi`` or ``u``.  Assembling it once
    and reusing it across every Newton iteration / time step is exact (it is the
    densest, largest block, especially with a P2 Taylor-Hood displacement).
    """
    from skfem import BilinearForm
    from skfem.helpers import ddot, eye, sym_grad, trace

    lam, mu = model.lame()
    d = ubasis.mesh.p.shape[0]

    @BilinearForm
    def Juu(u_, v, w):
        eps = sym_grad(u_)
        sig = 2.0 * mu * eps + eye(lam * trace(eps), d)
        return ddot(sig, sym_grad(v))

    return Juu.assemble(ubasis)


def _tangent_blocks(model, pbasis, ubasis, ez, dt, psi, u, A_uu=None):
    """Analytic 2x2 Newton tangent ``[[Jpp, Jpu], [Jup, Juu]]`` (sparse blocks).

    ``A_uu`` (the constant elasticity stiffness) may be passed in precomputed to
    skip its re-assembly inside the Newton loop; otherwise it is assembled here.
    """
    from skfem import BilinearForm
    from skfem.helpers import div, dot, grad

    biot = model.biot

    pf = pbasis.interpolate(psi)
    uf = ubasis.interpolate(u)
    psi_q = np.asarray(pf)
    eps_v = _div_at_quad(uf)

    keff = model.k_eff(psi_q, eps_v)
    C = model.capacity(psi_q)
    dkpsi = model.dkeff_dpsi(psi_q, eps_v)
    dkeps = model.dkeff_deps(psi_q, eps_v)
    dpeff = model.dpeff_dpsi(psi_q)

    @BilinearForm
    def Jpp(p, q, w):
        head_grad = w["psi"].grad + ez
        return (
            (w["C"] / dt) * p * q
            + w["keff"] * dot(grad(p), grad(q))
            + w["dkpsi"] * p * dot(head_grad, grad(q))
        )

    @BilinearForm
    def Jpu(u_, q, w):  # trial u (ubasis), test q (pbasis)
        head_grad = w["psi"].grad + ez
        # Biot storage (b/dt) div(u) + permeability feedback dKeff/deps_v
        return (biot / dt) * div(u_) * q + w["dkeps"] * div(u_) * dot(
            head_grad, grad(q)
        )

    @BilinearForm
    def Jup(p, v, w):  # trial psi (pbasis), test v (ubasis)
        return biot * w["dpeff"] * p * div(v)

    A_pp = Jpp.assemble(pbasis, psi=pf, C=C, keff=keff, dkpsi=dkpsi)
    A_pu = Jpu.assemble(ubasis, pbasis, psi=pf, dkeps=dkeps)  # (Np, Nu)
    A_up = Jup.assemble(pbasis, ubasis, dpeff=dpeff)          # (Nu, Np)
    if A_uu is None:
        A_uu = _elasticity_stiffness(model, ubasis)
    return A_pp, A_pu, A_up, A_uu


def _enforce_dirichlet_rows(J, dofs):
    """Replace ``dofs`` rows of sparse ``J`` with identity rows."""
    import scipy.sparse as sp

    J = J.tocsr()
    keep = np.ones(J.shape[0])
    keep[dofs] = 0.0
    J = sp.diags(keep) @ J
    J = J + sp.csr_matrix(
        (np.ones(len(dofs)), (dofs, dofs)), shape=J.shape
    )
    return J.tocsr()


def _solve_linear(J, rhs, Np, method):
    """Solve ``J x = rhs`` directly, or with an ILU-preconditioned GMRES.

    The iterative path is the **3-D scaling route**: an incomplete-LU
    factorization of the monolithic block-assembled tangent preconditions GMRES.
    Unlike a purely block-triangular preconditioner — which leaves an uncaptured
    Schur term once the flow<->mechanics coupling is two-way — ILU sees the full
    coupling and converges in a handful of iterations.  For very large 3-D, swap
    in an AMG / approximate-Schur block preconditioner; the assembly is unchanged.
    """
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    if method == "direct":
        return spla.spsolve(J, rhs)

    # Symmetric diagonal (Jacobi) equilibration: the flow block (K ~ 1e-5) and
    # the elasticity block (E ~ 1e7) differ by ~12 orders, which makes a raw ILU
    # underflow to a singular factor.  Scaling the diagonal to ~1 fixes it.
    Jc = J.tocsc()
    d = np.abs(Jc.diagonal())
    d[d == 0.0] = 1.0
    s = 1.0 / np.sqrt(d)
    S = sp.diags(s)
    Js = (S @ Jc @ S).tocsc()
    rhs_s = s * rhs

    ilu = spla.spilu(Js, drop_tol=1e-5, fill_factor=20)
    M = spla.LinearOperator(Js.shape, ilu.solve)
    y, info = spla.gmres(Js, rhs_s, M=M, rtol=1e-11, atol=0.0, maxiter=300)
    if info != 0:  # pragma: no cover - fall back rather than return garbage
        return spla.spsolve(J, rhs)
    return s * y


def seepage_velocity(model, pbasis, ubasis, ez, psi, u):
    r"""Seepage (pore) velocity field at quadrature points, shape ``(d, ne, nq)``.

    :math:`\mathbf v = \mathbf q / \theta`,
    :math:`\mathbf q = -K_\text{eff}\,\nabla(\psi + z)` (Darcy flux).
    """
    pf = pbasis.interpolate(psi)
    uf = ubasis.interpolate(u)
    psi_q = np.asarray(pf)
    eps_v = _div_at_quad(uf)
    keff = model.k_eff(psi_q, eps_v)
    head_grad = np.asarray(pf.grad) + ez       # (d, ne, nq)
    darcy = -keff * head_grad
    theta = np.maximum(model.theta(psi_q), 1e-6)
    return darcy / theta


def _solve_transport_step(cbasis, tp, ez, dt, vel, c, c_bcs, t):
    """One linear backward-Euler advection-dispersion step for concentration."""
    from skfem import BilinearForm, LinearForm, condense, solve
    from skfem.helpers import dot, grad

    # dispersion tensor at quad points: core expects components on the last axis
    v_last = np.moveaxis(vel, 0, -1)                       # (ne, nq, d)
    D = tr.dispersion_tensor(
        v_last, tp.alpha_L, tp.alpha_T, D_m=tp.D_m, tortuosity=tp.tortuosity
    )                                                      # (ne, nq, d, d)
    D = np.moveaxis(D, [-2, -1], [0, 1])                   # (d, d, ne, nq)

    @BilinearForm
    def lhs(c_, w_, w):
        adv = dot(w["vel"], grad(c_)) * w_                 # (v . grad c) test
        flux = np.einsum("ij...,j...->i...", w["D"], grad(c_))
        return c_ * w_ / dt + adv + dot(flux, grad(w_))

    @LinearForm
    def rhs(w_, w):
        return w["c_old"] / dt * w_

    K = lhs.assemble(cbasis, vel=vel, D=D)
    f = rhs.assemble(cbasis, c_old=cbasis.interpolate(c))

    cnew = c.copy()
    dofs_all = []
    for bc in c_bcs:
        dofs = resolve_dofs(cbasis, bc.where)
        x = cbasis.doflocs[:, dofs]
        val = eval_bc_data(bc.value, x, t)
        cnew[dofs] = np.broadcast_to(np.asarray(val, float), dofs.shape)
        dofs_all.append(dofs)
    D_dofs = np.concatenate(dofs_all) if dofs_all else np.array([], dtype=int)
    return solve(*condense(K, f, cnew, D=D_dofs))


def solve_biot(
    pbasis,
    ubasis,
    model: BiotModel | None = None,
    *,
    flow_bcs,
    u_fixed,
    u_traction=(),
    ic=-1.0,
    dt=600.0,
    nsteps=5,
    t0=0.0,
    newton_tol=1e-9,
    newton_maxit=30,
    damping=True,
    jacobian="analytic",
    linear_solver="direct",
    fd_eps=1e-7,
    transport: TransportParams | None = None,
    c_bcs=(),
    c_init=0.0,
    return_history=False,
):
    r"""Solve the coupled Biot system on any-dimension mesh; return ``(psi, u)``.

    Parameters
    ----------
    pbasis, ubasis
        Matched scalar/vector bases from :func:`biot_bases`.
    model
        :class:`BiotModel` (defaults to a sensible set).
    flow_bcs
        Iterable of :class:`~capyllary.adapters.boundary.DirichletBC` /
        :class:`~capyllary.adapters.boundary.NeumannBC` on the head field.
    u_fixed
        Predicate ``x -> bool`` selecting the boundary where displacement is
        clamped to zero (all components).
    ic
        Initial head: scalar, nodal array, or callable ``x -> array``.
    jacobian
        ``"analytic"`` (default, block assembly) or ``"fd"`` (finite-difference
        tangent, for verification).

    Returns
    -------
    (psi, u) final fields, or ``(psi_hist, u_hist)`` if ``return_history``.
    """
    require_skfem()
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    if model is None:
        model = BiotModel()

    Np, Nu = pbasis.N, ubasis.N
    ez = gravity_field(pbasis, model.gravity_dir)

    dir_bcs = [b for b in flow_bcs if isinstance(b, DirichletBC)]
    neu_bcs = [b for b in flow_bcs if isinstance(b, NeumannBC)]
    dir_dofs = [resolve_dofs(pbasis, b.where) for b in dir_bcs]
    ufix = np.unique(ubasis.get_dofs(u_fixed).flatten())

    def residual(U, U_old, t):
        psi, u = U[:Np], U[Np:]
        Rpsi, Ru = _residual_blocks(
            model, pbasis, ubasis, ez, dt, psi, u, U_old[:Np], U_old[Np:]
        )
        Rpsi = Rpsi + _neumann_load(pbasis, neu_bcs, t)
        Ru = Ru - _traction_load(ubasis, u_traction, t)
        R = np.concatenate([Rpsi, Ru])
        for bc, dofs in zip(dir_bcs, dir_dofs):
            x = pbasis.doflocs[:, dofs]
            val = eval_bc_data(bc.value, x, t)
            R[dofs] = psi[dofs] - np.broadcast_to(np.asarray(val, float), dofs.shape)
        R[Np + ufix] = u[ufix]
        return R

    dir_all = np.concatenate([np.concatenate(dir_dofs) if dir_dofs else
                              np.array([], dtype=int), Np + ufix]).astype(int)

    # The elasticity stiffness is state-independent — assemble it once and reuse
    # it for every Newton iteration of every time step.
    A_uu_const = _elasticity_stiffness(model, ubasis)

    def tangent(U):
        psi, u = U[:Np], U[Np:]
        A_pp, A_pu, A_up, A_uu = _tangent_blocks(
            model, pbasis, ubasis, ez, dt, psi, u, A_uu=A_uu_const
        )
        J = sp.bmat([[A_pp, A_pu], [A_up, A_uu]], format="csr")
        return _enforce_dirichlet_rows(J, dir_all)

    def fd_tangent(U, U_old, t):
        R0 = residual(U, U_old, t)
        ndof = U.size
        Jac = np.zeros((ndof, ndof))
        for j in range(ndof):
            h = fd_eps * max(1.0, abs(U[j]))
            Up = U.copy()
            Up[j] += h
            Jac[:, j] = (residual(Up, U_old, t) - R0) / h
        return Jac

    # initial state: head IC honouring flow Dirichlet at t0; displacement at rest
    if callable(ic):
        psi0 = np.asarray(ic(pbasis.doflocs), dtype=float)
    else:
        arr = np.asarray(ic, dtype=float)
        psi0 = np.full(Np, float(arr)) if arr.ndim == 0 else arr.copy()
    for bc, dofs in zip(dir_bcs, dir_dofs):
        x = pbasis.doflocs[:, dofs]
        psi0[dofs] = np.broadcast_to(
            np.asarray(eval_bc_data(bc.value, x, t0), float), dofs.shape
        )
    U = np.concatenate([psi0, np.zeros(Nu)])

    # optional one-way coupled species concentration (shares the head basis)
    do_transport = transport is not None
    if do_transport:
        carr = np.asarray(c_init, dtype=float)
        c = np.full(Np, float(carr)) if carr.ndim == 0 else carr.copy()
        for bc in c_bcs:
            dofs = resolve_dofs(pbasis, bc.where)
            x = pbasis.doflocs[:, dofs]
            c[dofs] = np.broadcast_to(
                np.asarray(eval_bc_data(bc.value, x, t0), float), dofs.shape
            )
        c_hist = [c.copy()]

    psi_hist, u_hist = [U[:Np].copy()], [U[Np:].copy()]
    for step in range(nsteps):
        t = t0 + (step + 1) * dt
        U_old = U.copy()
        for _it in range(newton_maxit):
            R = residual(U, U_old, t)
            r0 = np.linalg.norm(R)
            if r0 < newton_tol:
                break
            if jacobian == "fd":
                dU = np.linalg.solve(fd_tangent(U, U_old, t), -R)
            else:
                dU = _solve_linear(tangent(U), -R, Np, linear_solver)
            # Damping only kicks in on a *bad* full step (non-finite or residual
            # increase) — a few halvings then.  Near convergence the full step is
            # accepted (no thrashing against the E~1e7 mechanics residual floor).
            # ``damping=False`` gives pure Newton, needed to expose the inf-sup
            # checkerboard of an unstable element pair (a line search would hide
            # it by refusing the spurious step).
            step = 1.0
            if damping:
                rfull = np.linalg.norm(residual(U + dU, U_old, t))
                if not np.isfinite(rfull) or rfull > r0:
                    step = 0.5
                    for _ls in range(8):
                        rt = np.linalg.norm(residual(U + step * dU, U_old, t))
                        if np.isfinite(rt) and rt < r0:
                            break
                        step *= 0.5
            U = U + step * dU
            if step * np.linalg.norm(dU) < newton_tol * (1.0 + np.linalg.norm(U)):
                break
        psi_hist.append(U[:Np].copy())
        u_hist.append(U[Np:].copy())

        if do_transport:
            vel = seepage_velocity(model, pbasis, ubasis, ez, U[:Np], U[Np:])
            c = _solve_transport_step(pbasis, transport, ez, dt, vel, c, c_bcs, t)
            c_hist.append(c.copy())

    if return_history:
        if do_transport:
            return np.array(psi_hist), np.array(u_hist), np.array(c_hist)
        return np.array(psi_hist), np.array(u_hist)
    if do_transport:
        return U[:Np], U[Np:], c
    return U[:Np], U[Np:]
