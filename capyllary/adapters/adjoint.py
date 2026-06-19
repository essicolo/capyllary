r"""PDE-level implicit-differentiation (adjoint) rule.

This is where the inverse problem lives (spec §6): we differentiate the
*converged* discrete system :math:`F(u, m) = 0` with respect to parameters
:math:`m` **without unrolling Newton or the time stepping**.  For an objective
:math:`J(u(m), m)`,

.. math::
    \frac{dJ}{dm}
      = \frac{\partial J}{\partial m}
      - \lambda^{\mathsf T}\,\frac{\partial F}{\partial m}, \qquad
    \Bigl(\frac{\partial F}{\partial u}\Bigr)^{\!\mathsf T}\!\lambda
      = \frac{\partial J}{\partial u},

solving one transposed-tangent linear system (the adjoint state).  The tangent
:math:`\partial F/\partial u` is exactly the Newton matrix already assembled by
the forward model; :math:`\partial F/\partial m` comes from the core's local
sensitivities (forward-mode AD through the constitutive laws).  Dirichlet dofs
are removed: the prescribed boundary head does not depend on :math:`m`, so
:math:`du/dm = 0` there.

The pattern is generic (a ``custom_vjp`` at the solve level, in adapter land,
not in the core); :func:`steady_parameter_gradient` instantiates it for the
steady Richards model.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "implicit_adjoint",
    "steady_parameter_gradient",
    "transient_parameter_gradient",
]


def implicit_adjoint(tangent, dJ_du, dF_dm, dirichlet, *, dJ_dm=None):
    r"""Generic discrete implicit-function gradient.

    Parameters
    ----------
    tangent
        Sparse matrix :math:`\partial F/\partial u` (the Newton tangent at the
        converged state).
    dJ_du
        Dense vector :math:`\partial J/\partial u`, length ``N``.
    dF_dm
        Mapping ``name -> dF/dm`` vectors (length ``N`` each).
    dirichlet
        Indices of constrained dofs (excluded from the adjoint solve).
    dJ_dm
        Optional mapping ``name -> explicit dJ/dm`` (when ``J`` depends on ``m``
        directly).

    Returns
    -------
    grads : dict ``name -> dJ/dm``
    adjoint_state : the adjoint vector :math:`\lambda` (zero on Dirichlet dofs)
    """
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    tangent = sp.csr_matrix(tangent)
    n = tangent.shape[0]
    free = np.setdiff1d(np.arange(n), np.asarray(dirichlet, dtype=int))

    # (partial F/partial u)^T restricted to free dofs: (J_ff)^T = (J^T)_ff
    jff_t = tangent[free][:, free].T.tocsc()
    lam = np.zeros(n)
    lam[free] = spla.spsolve(jff_t, np.asarray(dJ_du)[free])

    grads = {}
    for name, dfdm in dF_dm.items():
        g = -lam[free] @ np.asarray(dfdm)[free]
        if dJ_dm is not None and name in dJ_dm:
            g = g + dJ_dm[name]
        grads[name] = float(g)
    return grads, lam


def steady_parameter_gradient(
    basis, model, psi, dirichlet, dJ_du, params, *, dJ_dm=None
):
    r"""Adjoint gradient of an objective w.r.t. steady-Richards parameters.

    ``psi`` must be the converged steady solution (see
    :func:`capyllary.adapters.skfem.solve_richards_steady`).  ``params`` is the
    iterable of scalar parameter names (subset of ``RichardsModel.PARAMS``).
    ``dJ_du`` is :math:`\partial J/\partial u` evaluated at ``psi``.

    Returns ``(grads, adjoint_state)`` — see :func:`implicit_adjoint`.
    """
    # Steady tangent: dt -> inf removes the storage block.
    tangent, _ = model.assemble(basis, psi, psi, np.inf)
    dF_dm = {
        p: model.assemble_param_sensitivity(basis, psi, p, np.inf) for p in params
    }
    return implicit_adjoint(tangent, dJ_du, dF_dm, dirichlet, dJ_dm=dJ_dm)


def transient_parameter_gradient(
    basis, model, history, dirichlet, dJ_dpsi, params, dt
):
    r"""Discrete time-reversed adjoint for a backward-Euler Richards trajectory.

    For steps :math:`k = 1\ldots K` with residual
    :math:`F_k(\psi_k, \psi_{k-1}, m) = 0` and objective
    :math:`J = \sum_k J_k(\psi_k)`, the adjoint states satisfy the backward
    recursion

    .. math::
        \Bigl(\frac{\partial F_k}{\partial \psi_k}\Bigr)^{\!\mathsf T}\lambda_k
          = -\frac{\partial J}{\partial \psi_k}
            + \frac{1}{\Delta t} M[C(\psi_k)]\,\lambda_{k+1},

    (the storage coupling :math:`\partial F_{k+1}/\partial\psi_k =
    -\tfrac1{\Delta t} M[C(\psi_k)]`), and

    .. math:: \frac{dJ}{dm} = \sum_k \lambda_k^{\mathsf T}\,
                              \frac{\partial F_k}{\partial m}.

    The whole sweep costs **one transposed-tangent solve per step**, no Newton
    or time-step unrolling.  Reduces exactly to :func:`steady_parameter_gradient`
    for ``K = 1``.

    Parameters
    ----------
    history
        Array ``(K+1, N)`` of states; ``history[0]`` is the initial condition,
        ``history[k]`` the converged head at step ``k``.
    dirichlet
        Constrained dof indices (assumed constant in time here).
    dJ_dpsi
        Array ``(K, N)``: ``dJ_dpsi[k-1] = ∂J/∂ψ_k`` for ``k = 1..K``.
    params
        Iterable of scalar parameter names.
    dt
        Backward-Euler step.

    Returns
    -------
    grads : dict ``name -> dJ/dm``
    """
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    history = np.asarray(history)
    K = history.shape[0] - 1
    n = history.shape[1]
    free = np.setdiff1d(np.arange(n), np.asarray(dirichlet, dtype=int))

    grads = {p: 0.0 for p in params}
    lam_next = np.zeros(n)

    for k in range(K, 0, -1):
        psi_k = history[k]
        psi_km1 = history[k - 1]
        tangent, _ = model.assemble(basis, psi_k, psi_km1, dt)
        tangent = sp.csr_matrix(tangent)

        rhs = -np.asarray(dJ_dpsi[k - 1], dtype=float).copy()
        if k < K:
            mc = model.capacity_mass(basis, psi_k, dt)  # (1/dt) M[C(psi_k)]
            rhs = rhs + mc @ lam_next

        lam = np.zeros(n)
        tff_t = tangent[free][:, free].T.tocsc()
        lam[free] = spla.spsolve(tff_t, rhs[free])

        for p in params:
            dfdm = model.assemble_param_sensitivity(basis, psi_k, p, dt, psi_km1)
            grads[p] += float(lam[free] @ dfdm[free])

        lam_next = lam

    return grads
