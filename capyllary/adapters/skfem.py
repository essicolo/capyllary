r"""scikit-fem adapter — marshalling only, no physics.

This adapter pulls fields (pressure head, strain, spatially-variable material
realisations) at the **quadrature points** out of scikit-fem's ``w`` bundle,
calls :mod:`capyllary.core`, and returns the coefficients of
``@BilinearForm`` / ``@LinearForm`` (spec §7).  It contains **no constitutive
physics**: every material response comes from the core.

A fully-implicit **Newton** loop for 1-D Richards' equation is provided as the
reference driver — the place where the local capacity/conductivity from the core
are consumed inside the residual + tangent assembly.

scikit-fem is an *optional* dependency (the ``fem`` / ``dev`` extras); it is
imported lazily so that importing the rest of ``capyllary`` stays light and
WASM-friendly.
"""

from __future__ import annotations

import numpy as np

from ..backends import diff
from ..core import conductivity as cond
from ..core import retention as ret
from .boundary import DirichletBC, NeumannBC, SeepageBC  # re-exported for convenience

__all__ = [
    "require_skfem",
    "quad_field",
    "gravity_field",
    "darcy_flux_elements",
    "RichardsModel",
    "GardnerModel",
    "BrooksCoreyModel",
    "make_line_basis",
    "solve_richards",
    "solve_richards_1d",
    "solve_richards_steady",
    "DirichletBC",
    "NeumannBC",
    "SeepageBC",
]


def require_skfem():
    """Import and return the ``skfem`` module, with a helpful error if absent."""
    try:
        import skfem  # noqa: F401

        return skfem
    except ImportError as exc:  # pragma: no cover - exercised only without dep
        raise ImportError(
            "The scikit-fem adapter needs the 'fem' extra: "
            "`uv sync --extra fem` (or `pip install scikit-fem`)."
        ) from exc


# Compiled scikit-fem forms are *pure arithmetic* on precomputed quadrature
# fields (K, C, dK, dtheta, head_grad), so they are state-agnostic and can be
# built once and reused for every Newton iteration / line-search evaluation /
# time step.  They are cached lazily (NOT at module import) so that ``import
# capyllary`` never pulls in scikit-fem — the WASM-tier contract.
_RICHARDS_FORMS = {}


def _richards_forms():
    """The cached ``(tangent, residual)`` Richards forms (built once, lazily)."""
    if not _RICHARDS_FORMS:
        require_skfem()
        from skfem import BilinearForm, LinearForm
        from skfem.helpers import dot, grad

        @BilinearForm
        def tangent(u, v, w):
            # storage + diffusion + gravity-coupled conductivity sensitivity
            return (
                (w["C"] / w["dt"]) * u * v
                + w["K"] * dot(grad(u), grad(v))
                + w["dK"] * u * dot(w["head_grad"], grad(v))
            )

        @LinearForm
        def residual(v, w):
            return (w["dtheta"] / w["dt"]) * v + w["K"] * dot(w["head_grad"], grad(v))

        _RICHARDS_FORMS["tangent"] = tangent
        _RICHARDS_FORMS["residual"] = residual
    return _RICHARDS_FORMS["tangent"], _RICHARDS_FORMS["residual"]


def gravity_field(basis, gravity_dir):
    """Unit *upward* vector at quadrature points, shape ``(dim, nelems, nqp)``.

    ``gravity_dir`` is an axis index or an explicit unit vector.  This is the
    only place the gravity orientation enters the otherwise dimension-agnostic
    flow assembly (the head gradient ``grad(psi) + e_up``).
    """
    x = np.asarray(basis.global_coordinates())
    g = np.zeros_like(x)
    if np.ndim(gravity_dir) == 0:
        g[int(gravity_dir)] = 1.0
    else:
        vec = np.asarray(gravity_dir, dtype=float)
        for i in range(x.shape[0]):
            g[i] = vec[i]
    return g


def darcy_flux_elements(basis, model, psi):
    r"""Element-wise Darcy flux ``q = -K(psi) grad(psi + z)``.

    Returns ``(centroids, flux)`` with shapes ``(dim, nelems)`` each — handy for
    quiver / streamline plots.  Works with homogeneous *or* per-element
    (heterogeneous) material parameters.
    """
    pf = basis.interpolate(psi)
    psi_q = np.asarray(pf)
    K = model.conductivity(psi_q)                 # (nelems, nqp)
    head_grad = np.asarray(pf.grad) + gravity_field(basis, model.gravity_dir)
    q = (-K * head_grad).mean(axis=-1)            # (dim, nelems)
    mesh = basis.mesh
    centroids = mesh.p[:, mesh.t].mean(axis=1)    # (dim, nelems)
    return centroids, q


def quad_field(w, key, default=None):
    """Fetch a field from a scikit-fem form bundle ``w`` at quadrature points.

    ``w[key]`` may be a DiscreteField (use its ``.value``) or a raw array.
    """
    if key in w:
        field = w[key]
        return getattr(field, "value", field)
    return default


# --------------------------------------------------------------------------- #
# 1-D Richards, fully implicit (backward Euler + Newton)
# --------------------------------------------------------------------------- #
class RichardsModel:
    r"""Mixed-form-free, head-based Richards' equation on a 1-D column.

    Mass-conservative backward-Euler weak residual for unknown head :math:`\psi`:

    .. math::
        R(\psi; v) = \int \frac{\theta(\psi) - \theta(\psi^{\rm old})}{\Delta t}\,v
            + \int K(\psi)\,\partial_z(\psi + z)\,\partial_z v ,

    with consistent tangent (Newton):

    .. math::
        J(\psi; u, v) = \int \frac{C(\psi)}{\Delta t}\,u\,v
            + \int K(\psi)\,\partial_z u\,\partial_z v
            + \int \frac{dK}{d\psi}\,u\,\partial_z(\psi+z)\,\partial_z v .

    The constitutive responses ``theta``, ``K``, ``C`` and ``dK/dpsi`` are taken
    from the core (van Genuchten + Mualem); :math:`dK/d\psi` is obtained from the
    analytic ``C`` and ``dkr/dSe`` chain — verified by gradcheck.  ``z`` points
    up; gravity enters through the ``+z`` head gradient.
    """

    def __init__(self, alpha, n, k_s, theta_r, theta_s, *, L=0.5, gravity_dir=0):
        self.alpha = alpha
        self.n = n
        self.k_s = k_s
        self.theta_r = theta_r
        self.theta_s = theta_s
        self.L = L
        # ``gravity_dir`` is the *upward* (elevation) direction the head ``psi+z``
        # is measured along: an axis index (0 for a 1-D column, 1 for 2-D with y
        # up, 2 for 3-D with z up) or an explicit unit vector.  The whole solver
        # is otherwise dimension-agnostic.
        self.gravity_dir = gravity_dir

    # -- local constitutive responses (delegated to the core) ------------- #
    def theta(self, psi):
        return ret.vg_water_content(
            psi, self.alpha, self.n, self.theta_r, self.theta_s
        )

    def capacity(self, psi):
        return ret.vg_capacity(psi, self.alpha, self.n, self.theta_r, self.theta_s)

    def conductivity(self, psi):
        se = ret.vg_effective_saturation(psi, self.alpha, self.n)
        return cond.hydraulic_conductivity(se, self.n, self.k_s, L=self.L)

    def dK_dpsi(self, psi):
        r""":math:`dK/d\psi = K_s\,(dk_r/dS_e)\,(dS_e/d\psi)`.

        :math:`dk_r/dS_e` diverges as :math:`S_e \to 1` (a genuine MvG feature),
        and :math:`dS_e/d\psi = 0` for :math:`\psi \ge 0`, so a naive product is
        ``inf * 0 = nan`` at saturation.  We evaluate the unsaturated chain on a
        safe negative head and zero the result on the saturated branch.
        """
        psi_neg = np.where(psi < 0.0, psi, -1.0)  # safe unsaturated head
        se = ret.vg_effective_saturation(psi_neg, self.alpha, self.n)
        dkr_dse = cond.mvg_dkr_dse(se, self.n, L=self.L)
        dse_dpsi = self.capacity(psi_neg) / (self.theta_s - self.theta_r)
        return np.where(psi < 0.0, self.k_s * dkr_dse * dse_dpsi, 0.0)

    # -- local parameter sensitivities (dual numbers through the core) ----- #
    PARAMS = ("alpha", "n", "k_s", "theta_r", "theta_s")

    def dtheta_dparam(self, psi, param):
        r"""``d theta / d param`` at quadrature points via forward-mode AD.

        Demonstrates spec §6: the core only exposes *local* derivatives, reused
        inside the adapter's adjoint rule.
        """
        args = dict(
            psi=psi,
            alpha=self.alpha,
            n=self.n,
            theta_r=self.theta_r,
            theta_s=self.theta_s,
        )
        if param not in args:
            return np.zeros_like(psi)

        def fn(psi, alpha, n, theta_r, theta_s, *, xp=np):
            return ret.vg_water_content(psi, alpha, n, theta_r, theta_s, xp=xp)

        _, d = diff.partial_derivative(fn, args, param)
        return d

    def dK_dparam(self, psi, param):
        r"""``dK / d param`` at quadrature points via forward-mode AD."""
        args = dict(psi=psi, alpha=self.alpha, n=self.n, k_s=self.k_s)
        if param not in args:
            return np.zeros_like(psi)
        L = self.L

        def fn(psi, alpha, n, k_s, *, xp=np):
            se = ret.vg_effective_saturation(psi, alpha, n, xp=xp)
            return cond.hydraulic_conductivity(se, n, k_s, L=L, xp=xp)

        _, d = diff.partial_derivative(fn, args, param)
        return d

    # -- assembly --------------------------------------------------------- #
    def _quad_state(self, basis, psi, psi_old, dt):
        r"""Evaluate every constitutive field once at the quadrature points.

        Returns the dict of precomputed fields the cached forms consume.  The
        head is interpolated *once* and each core law (``K``, ``C``, ``dK``,
        ``theta``) is evaluated *once* per state — the residual and tangent then
        share ``K`` and ``head_grad`` rather than recomputing the van Genuchten
        chain twice.
        """
        pf = basis.interpolate(psi)
        psi_q = np.asarray(pf)
        ez = gravity_field(basis, self.gravity_dir)
        head_grad = np.asarray(pf.grad) + ez
        theta = self.theta(psi_q)
        theta_old = self.theta(np.asarray(basis.interpolate(psi_old)))
        return dict(
            K=self.conductivity(psi_q),
            C=self.capacity(psi_q),
            dK=self.dK_dpsi(psi_q),
            dtheta=theta - theta_old,
            head_grad=head_grad,
            dt=dt,
        )

    def assemble(self, basis, psi, psi_old, dt):
        r"""Assemble the Newton tangent ``J`` and residual ``b`` at state ``psi``.

        Returns ``(J, b)`` with ``J`` a sparse matrix and ``b`` the residual
        vector, such that the Newton update solves ``J dpsi = -b``.
        """
        tangent, residual = _richards_forms()
        s = self._quad_state(basis, psi, psi_old, dt)
        J = tangent.assemble(basis, C=s["C"], K=s["K"], dK=s["dK"],
                             head_grad=s["head_grad"], dt=s["dt"])
        b = residual.assemble(basis, K=s["K"], dtheta=s["dtheta"],
                              head_grad=s["head_grad"], dt=s["dt"])
        return J, b

    def residual(self, basis, psi, psi_old, dt):
        r"""Assemble *only* the residual vector ``b`` at state ``psi``.

        The full tangent is the dominant assembly cost; the backtracking line
        search and the seepage reaction check need only the residual, so they
        take this path instead of throwing away a tangent each evaluation.
        """
        _, residual = _richards_forms()
        pf = basis.interpolate(psi)
        psi_q = np.asarray(pf)
        head_grad = np.asarray(pf.grad) + gravity_field(basis, self.gravity_dir)
        dtheta = self.theta(psi_q) - self.theta(np.asarray(basis.interpolate(psi_old)))
        return residual.assemble(basis, K=self.conductivity(psi_q),
                                 dtheta=dtheta, head_grad=head_grad, dt=dt)

    def assemble_param_sensitivity(self, basis, psi, param, dt, psi_old=None):
        r"""Assemble the *explicit* residual sensitivity ``dF/dm`` (states fixed).

        .. math::
            \frac{\partial F_i}{\partial m}
              = \int \frac{1}{\Delta t}\Bigl(
                    \frac{\partial\theta}{\partial m}\Big|_{\psi}
                  - \frac{\partial\theta}{\partial m}\Big|_{\psi^{\rm old}}\Bigr) v_i
              + \int \frac{\partial K}{\partial m}\,\partial_z(\psi + z)\,
                     \partial_z v_i .

        Both the new and old states' water content carry explicit parameter
        dependence, so the storage term contributes *both* sensitivities — the
        :math:`\psi^{\rm old}` term matters for transient adjoints (it vanishes
        as :math:`\Delta t \to \infty`, hence is absent in the steady case).
        The local ``dtheta/dm`` and ``dK/dm`` come from the core by forward-mode
        AD.  Returns a length-``N`` numpy array.
        """
        require_skfem()
        from skfem import LinearForm
        from skfem.helpers import dot, grad

        psi_q = np.asarray(basis.interpolate(psi))
        dtheta = self.dtheta_dparam(psi_q, param)
        dK = self.dK_dparam(psi_q, param)
        if psi_old is not None:
            dtheta = dtheta - self.dtheta_dparam(
                np.asarray(basis.interpolate(psi_old)), param
            )

        @LinearForm
        def dres_dm(v, w):
            head_grad = w["psi"].grad + w["ez"]
            return (w["dtheta"] / w["dt"]) * v + w["dK"] * dot(head_grad, grad(v))

        ez = gravity_field(basis, self.gravity_dir)
        return dres_dm.assemble(
            basis,
            psi=basis.interpolate(psi),
            dtheta=dtheta,
            dK=dK,
            ez=ez,
            dt=dt,
        )

    def capacity_mass(self, basis, psi, dt):
        r"""Storage coupling matrix ``(1/dt) M[C(psi)]`` (capacity-weighted mass).

        This is ``-∂F_{k+1}/∂ψ_k`` for backward Euler: step ``k+1``'s storage
        term ``∫(θ(ψ_{k+1})-θ(ψ_k))/dt v`` depends on the previous state ``ψ_k``
        only through ``θ``, whose derivative is the capacity ``C``.  The
        transient adjoint recursion uses it to carry information backward in
        time.  Returns a sparse matrix.
        """
        require_skfem()
        from skfem import BilinearForm

        C = self.capacity(np.asarray(basis.interpolate(psi)))

        @BilinearForm
        def mass(u, v, w):
            return (w["C"] / w["dt"]) * u * v

        return mass.assemble(basis, C=C, dt=dt)


class GardnerModel(RichardsModel):
    r"""Gardner (1958) exponential model: :math:`K = K_s e^{a\psi}` (:math:`\psi<0`).

    A drop-in :class:`RichardsModel` whose constitutive laws use Gardner's
    exponential conductivity and the matching retention
    :math:`S_e = e^{a\psi}`.  Its value is that the steady flux-vs-head profile
    has the **closed form** of :func:`capyllary.validate.oracle.gardner_steady_head`
    (the Gardner/Kisch solution), so a numerical solve can be verified directly.
    """

    def __init__(self, a, k_s, theta_r, theta_s, *, gravity_dir=0):
        self.a = a
        self.k_s = k_s
        self.theta_r = theta_r
        self.theta_s = theta_s
        self.gravity_dir = gravity_dir

    def _se(self, psi):
        return np.where(psi < 0.0, np.exp(self.a * np.minimum(psi, 0.0)), 1.0)

    def theta(self, psi):
        return self.theta_r + (self.theta_s - self.theta_r) * self._se(psi)

    def capacity(self, psi):
        return np.where(
            psi < 0.0,
            (self.theta_s - self.theta_r) * self.a * np.exp(self.a * psi),
            0.0,
        )

    def conductivity(self, psi):
        return self.k_s * self._se(psi)

    def dK_dpsi(self, psi):
        return np.where(psi < 0.0, self.a * self.k_s * np.exp(self.a * psi), 0.0)


class BrooksCoreyModel(RichardsModel):
    r"""Brooks-Corey retention with the Brooks-Corey-Mualem conductivity.

    A drop-in :class:`RichardsModel` using
    :func:`capyllary.core.retention.bc_*` and
    :func:`capyllary.core.conductivity.bc_relative_conductivity`.
    """

    def __init__(self, alpha, lam, k_s, theta_r, theta_s, *, L=0.5, gravity_dir=0):
        self.alpha = alpha
        self.lam = lam
        self.k_s = k_s
        self.theta_r = theta_r
        self.theta_s = theta_s
        self.L = L
        self.gravity_dir = gravity_dir

    def _se(self, psi):
        return ret.bc_effective_saturation(psi, self.alpha, self.lam)

    def theta(self, psi):
        return ret.bc_water_content(
            psi, self.alpha, self.lam, self.theta_r, self.theta_s
        )

    def capacity(self, psi):
        return ret.bc_capacity(
            psi, self.alpha, self.lam, self.theta_r, self.theta_s
        )

    def conductivity(self, psi):
        return self.k_s * cond.bc_relative_conductivity(self._se(psi), self.lam, L=self.L)

    def dK_dpsi(self, psi):
        # dK/dpsi = Ks (dkr/dSe)(dSe/dpsi); guard the saturated branch (Se=1).
        psi_neg = np.where(psi < 0.0, psi, -1.0 / np.where(
            np.asarray(self.alpha) > 0, self.alpha, 1.0) - 1e-6)
        se = self._se(psi_neg)
        exp = self.L + 2.0 + 2.0 / self.lam
        dkr_dse = exp * np.power(se, exp - 1.0)
        dse_dpsi = self.capacity(psi_neg) / (self.theta_s - self.theta_r)
        unsat = (psi < 0.0) & (np.abs(self.alpha * psi) > 1.0)
        return np.where(unsat, self.k_s * dkr_dse * dse_dpsi, 0.0)


def _residual(model, basis, psi, psi_old, dt, extra_load):
    """Full residual ``F = interior + Neumann load`` (tangent + vector)."""
    J, b = model.assemble(basis, psi, psi_old, dt)
    if extra_load is not None:
        b = b + extra_load
    return J, b


def _residual_vec(model, basis, psi, psi_old, dt, extra_load):
    """Residual vector only (no tangent) — for the line search / seepage check."""
    b = model.residual(basis, psi, psi_old, dt)
    if extra_load is not None:
        b = b + extra_load
    return b


def _newton_solve(
    model, basis, psi, psi_old, dirichlet, dt, tol, maxit, extra_load=None
):
    """Damped Newton iteration; returns converged ``psi`` (Dirichlet fixed).

    A residual-decrease backtracking line search makes the stiff regimes (steady
    ``dt -> inf`` with no storage, or sharp near-saturated fronts) robust to
    overshoot.  ``extra_load`` is the (psi-independent) Neumann boundary load
    added to the residual.  An empty ``dirichlet`` set is allowed (pure
    Neumann/seepage problems), solved without condensation.
    """
    from skfem import condense, solve

    dirichlet = np.asarray(dirichlet, dtype=int)
    free = np.setdiff1d(np.arange(basis.N), dirichlet)

    def resnorm(p):
        bb = _residual_vec(model, basis, p, psi_old, dt, extra_load)
        return np.linalg.norm(bb[free])

    for _it in range(maxit):
        J, b = _residual(model, basis, psi, psi_old, dt, extra_load)
        r0 = np.linalg.norm(b[free])
        if r0 < 1e-14:  # already a root
            break
        if dirichlet.size:
            dpsi = solve(*condense(J, -b, D=dirichlet))
        else:
            import scipy.sparse.linalg as spla

            dpsi = spla.spsolve(J.tocsr(), -b)
        step = 1.0
        for _ls in range(20):  # backtracking on the free-residual norm
            r = resnorm(psi + step * dpsi)
            if np.isfinite(r) and r < (1.0 - 1e-4 * step) * r0:
                break
            step *= 0.5
        psi = psi + step * dpsi
        # Convergence on the FULL Newton update (head units): scale-correct and
        # immune to a small damping factor masquerading as convergence.
        if np.linalg.norm(dpsi) < tol:
            break
    return psi


# --------------------------------------------------------------------------- #
# Boundary-condition aware transient driver
# --------------------------------------------------------------------------- #
def _eval_ic(ic, basis):
    if callable(ic):
        return np.asarray(ic(basis.doflocs), dtype=float)
    arr = np.asarray(ic, dtype=float)
    if arr.ndim == 0:
        return np.full(basis.N, float(arr))
    return arr.copy()


def _neumann_load(basis, neumann_bcs, t):
    """Assemble the natural boundary load ``sum_i int_Gamma q_n v ds``."""
    from skfem import FacetBasis, LinearForm

    from .boundary import eval_bc_data

    load = np.zeros(basis.N)
    if not neumann_bcs:
        return load
    mesh, elem = basis.mesh, basis.elem
    for bc in neumann_bcs:
        facets = mesh.facets_satisfying(bc.where)
        fb = FacetBasis(mesh, elem, facets=facets)
        xq = np.asarray(fb.global_coordinates())
        qn = eval_bc_data(bc.flux, xq, t)
        qn = np.broadcast_to(np.asarray(qn, dtype=float), xq[0].shape)

        @LinearForm
        def _lf(v, w):
            return w["qn"] * v

        load = load + _lf.assemble(fb, qn=qn)
    return load


def _solve_timestep(
    model, basis, psi, psi_old, dt, ddofs, dvals, neumann_load, seepage,
    tol, maxit, max_active,
):
    """One backward-Euler step with a seepage-face active-set iteration.

    ``seepage`` is a list of ``(dofs, threshold)``.  A seepage node drains (acts
    as Dirichlet ``psi = threshold``) only while it would otherwise be in
    tension-free compression (``psi > threshold``) *and* the constraint is
    pushing water out, not in (outward reaction ``-F_d >= 0``).
    """
    # initialise the active drainage set from the current state
    active = {}
    for dofs, thr in seepage:
        for d in dofs:
            if psi[d] > thr:
                active[d] = thr

    for _ in range(max_active + 1):
        act_dofs = np.array(sorted(active), dtype=int)
        D = np.concatenate([ddofs, act_dofs]).astype(int)
        psi = psi.copy()
        psi[ddofs] = dvals
        for d, thr in active.items():
            psi[d] = thr

        psi = _newton_solve(
            model, basis, psi, psi_old, D, dt, tol, maxit, extra_load=neumann_load
        )

        # reaction (interior residual) at constrained nodes: outward flux = -F_d
        F = _residual_vec(model, basis, psi, psi_old, dt, neumann_load)
        changed = False
        new_active = dict(active)
        for dofs, thr in seepage:
            for d in dofs:
                if d not in new_active and psi[d] > thr + 1e-12:
                    new_active[d] = thr            # tension-free -> open drain
                    changed = True
        for d in list(new_active):
            if F[d] > 1e-13:                        # reaction pulls water IN
                del new_active[d]                  # -> close (no-flow)
                changed = True
        active = new_active
        if not changed:
            break
    return psi


def solve_richards(
    basis,
    model,
    bcs,
    *,
    ic,
    dt,
    nsteps,
    t0=0.0,
    steady=False,
    newton_tol=1e-8,
    newton_maxit=30,
    max_active_iter=25,
    return_history=False,
):
    r"""Transient Richards solve with a flexible boundary-condition API.

    Parameters
    ----------
    basis
        A scikit-fem ``Basis`` (any dimension / element).
    model
        :class:`RichardsModel`.
    bcs
        Iterable of :class:`~capyllary.adapters.boundary.DirichletBC`,
        :class:`~capyllary.adapters.boundary.NeumannBC` and
        :class:`~capyllary.adapters.boundary.SeepageBC`.  BC data may be
        time-dependent (callables of ``t`` or ``(x, t)``).
    ic
        Initial head: scalar, nodal array, or callable ``x -> array``.
    dt, nsteps, t0
        Backward-Euler step, number of steps, start time.
    return_history
        If true, return the full ``(nsteps+1, N)`` head history; else the final
        head.

    Returns
    -------
    psi : final head array, or the history if ``return_history``.
    """
    require_skfem()
    from .boundary import DirichletBC, NeumannBC, SeepageBC, eval_bc_data, resolve_dofs

    bcs = list(bcs)
    dir_bcs = [b for b in bcs if isinstance(b, DirichletBC)]
    neu_bcs = [b for b in bcs if isinstance(b, NeumannBC)]
    seep = [(resolve_dofs(basis, b.where), b.threshold)
            for b in bcs if isinstance(b, SeepageBC)]
    dir_dofs = [resolve_dofs(basis, b.where) for b in dir_bcs]

    psi = _eval_ic(ic, basis)
    # The initial condition must honour the Dirichlet data at t0, else the first
    # step's storage term theta(psi_old) is inconsistent at the boundary.
    for bc, dofs in zip(dir_bcs, dir_dofs):
        x = basis.doflocs[:, dofs]
        val = eval_bc_data(bc.value, x, t0)
        psi[dofs] = np.broadcast_to(np.asarray(val, dtype=float), dofs.shape)
    history = [psi.copy()]

    # ``steady`` collapses the storage term (dt -> infinity) for a single solve.
    step_dt = np.inf if steady else dt
    nsteps = 1 if steady else nsteps

    for step in range(nsteps):
        t = t0 if steady else t0 + (step + 1) * dt
        psi_old = psi.copy()

        ddofs_list, dvals_list = [], []
        for bc, dofs in zip(dir_bcs, dir_dofs):
            x = basis.doflocs[:, dofs]
            val = eval_bc_data(bc.value, x, t)
            ddofs_list.append(dofs)
            dvals_list.append(np.broadcast_to(np.asarray(val, dtype=float), dofs.shape))
        ddofs = (np.concatenate(ddofs_list).astype(int)
                 if ddofs_list else np.array([], dtype=int))
        dvals = np.concatenate(dvals_list) if dvals_list else np.array([])

        neumann_load = _neumann_load(basis, neu_bcs, t)
        psi = _solve_timestep(
            model, basis, psi, psi_old, step_dt, ddofs, dvals, neumann_load, seep,
            newton_tol, newton_maxit, max_active_iter,
        )
        history.append(psi.copy())

    if steady:
        _check_steady_physical(psi)
    return np.array(history) if return_history else psi


# A steady Richards solve is ill-posed wherever the conductivity falls to ~0
# (very dry soil, or the dry side of a strong fine/coarse contrast): there is no
# storage term to constrain the head, so ``K * grad(psi) ~ 0`` for *any* head and
# Newton can "converge" (tiny flux residual) to absurd suctions.  A converged
# head this large is therefore non-physical, not a tight solution.
_STEADY_HEAD_LIMIT = 1.0e4  # |psi| [m] beyond any physical suction (~150 m)


def _check_steady_physical(psi):
    """Raise if a steady solve converged to a non-physical (ill-posed) head."""
    peak = float(np.max(np.abs(psi)))
    if not np.isfinite(peak) or peak > _STEADY_HEAD_LIMIT:
        raise RuntimeError(
            f"steady Richards solve produced a non-physical head (max|psi| = "
            f"{peak:.3g} m). The steady problem is ill-posed where conductivity "
            "-> 0 (very dry soil or the dry side of a strong fine/coarse "
            "contrast): the head there is unconstrained. Solve transient-to-"
            "steady instead — `solve(steady=False, dt=..., steps=...)` — whose "
            "storage term regularises the dry regions."
        )
    return psi


def solve_richards_steady(
    basis,
    model,
    dirichlet,
    *,
    psi_init,
    neumann_load=None,
    newton_tol=1e-9,
    newton_maxit=50,
):
    r"""Steady-state Richards solve (``dt -> infinity`` kills the storage term).

    ``dirichlet`` is the array of constrained dof indices (their values must be
    preset in ``psi_init``).  Returns the converged head ``psi`` — the forward
    state whose parameter-gradient the adjoint rule differentiates.  Raises if
    the steady problem is ill-posed (non-physical head; see
    :func:`_check_steady_physical`).
    """
    require_skfem()
    psi = np.asarray(psi_init, dtype=float).copy()
    return _check_steady_physical(_newton_solve(
        model, basis, psi, psi, dirichlet, np.inf, newton_tol, newton_maxit,
        extra_load=neumann_load,
    ))


def make_line_basis(length=1.0, nelems=40):
    """Convenience: a 1-D P1 ``Basis`` on ``[0, length]`` and the node coords."""
    skfem = require_skfem()
    from skfem import Basis, ElementLineP1, MeshLine

    mesh = MeshLine(np.linspace(0.0, length, nelems + 1))
    basis = Basis(mesh, ElementLineP1())
    return basis, mesh.p[0]


def solve_richards_1d(
    *,
    length=1.0,
    nelems=40,
    alpha=2.0,
    n=1.6,
    k_s=1e-5,
    theta_r=0.05,
    theta_s=0.40,
    psi_top=-0.1,
    psi_bottom=-2.0,
    psi_init=-2.0,
    dt=600.0,
    nsteps=20,
    newton_tol=1e-8,
    newton_maxit=25,
    L=0.5,
):
    r"""Reference driver: infiltration into a 1-D column, fully-implicit Newton.

    Thin convenience wrapper over :func:`solve_richards` with a Dirichlet head
    at each end (``psi_top`` at ``z = length``, ``psi_bottom`` at ``z = 0``) and
    a uniform initial head.  Returns ``(z_nodes, psi)`` after ``nsteps`` steps.
    """
    from .boundary import DirichletBC

    basis, z = make_line_basis(length, nelems)
    model = RichardsModel(alpha, n, k_s, theta_r, theta_s, L=L)
    bcs = [
        DirichletBC(lambda x: np.isclose(x[0], length), psi_top),
        DirichletBC(lambda x: np.isclose(x[0], 0.0), psi_bottom),
    ]
    psi = solve_richards(
        basis, model, bcs, ic=psi_init, dt=dt, nsteps=nsteps,
        newton_tol=newton_tol, newton_maxit=newton_maxit,
    )
    return z, psi
