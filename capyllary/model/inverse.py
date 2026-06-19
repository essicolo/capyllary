"""Adjoint-based calibration — an sklearn-style inverse estimator.

:class:`Inversion` fits a homogeneous van Genuchten soil's parameters to head
observations with **L-BFGS-B** in *unconstrained* (``log``) space — positivity by
construction — the gradient supplied each iteration by the **PDE adjoint** (one
transposed-tangent solve, no finite differences).  This is the
:mod:`capyllary.core.params` philosophy applied to calibration.

::

    inv = Inversion(model, unknowns=["alpha", "n"], observe=idx, data=obs)
    inv.fit()
    inv.soil_                 # calibrated material
    inv.params_, inv.loss_
"""

from __future__ import annotations

import numpy as np

from ..adapters import adjoint
from ..adapters.boundary import DirichletBC, resolve_dofs
from ..adapters.skfem import solve_richards
from .materials import VanGenuchten

__all__ = ["Inversion"]

# Soil parameter name -> RichardsModel/adjoint attribute name
_ADJ = {"Ks": "k_s"}


def _to_u(name, v):
    return np.log(v - 1.0) if name == "n" else np.log(v)


def _from_u(name, u):
    return 1.0 + np.exp(u) if name == "n" else np.exp(u)


def _dv_du(name, v):
    return (v - 1.0) if name == "n" else v          # dparam/d(unconstrained)


class Inversion:
    """Calibrate a homogeneous van Genuchten soil to head observations.

    Minimises the head misfit with **L-BFGS-B** in unconstrained (``log``) space,
    the gradient supplied by the PDE adjoint each iteration.
    """

    def __init__(self, model, unknowns, observe, data, *, max_iter=50):
        if not isinstance(model.material, VanGenuchten):
            raise TypeError("Inversion currently calibrates a VanGenuchten soil")
        self.model = model
        self.unknowns = list(unknowns)
        self.observe = np.asarray(observe, dtype=int)
        self.data = np.asarray(data, dtype=float)
        self.max_iter = max_iter

    # -- forward solve at a given soil ----------------------------------- #
    def _forward(self, soil, basis, flow_bcs, gdir):
        rmodel = soil.lower(gravity_dir=gdir)
        psi = solve_richards(basis, rmodel, flow_bcs, ic=self.model.ic,
                             dt=1.0, nsteps=1, steady=True,
                             newton_tol=1e-9, newton_maxit=80)
        return rmodel, psi

    def fit(self):
        from scipy.optimize import minimize

        m = self.model
        basis = m.domain.basis()
        gdir = m._gravity_dir()
        flow_bcs = m._flow_bcs()
        dirichlet = np.concatenate([resolve_dofs(basis, bc.where)
                                    for bc in flow_bcs
                                    if isinstance(bc, DirichletBC)])
        names = self.unknowns
        soil0 = m.material
        u0 = np.array([_to_u(p, getattr(soil0, p)) for p in names])
        self.loss_ = []

        def soil_of(u):
            return soil0.set_params(
                **{p: float(_from_u(p, u[i])) for i, p in enumerate(names)})

        def objective(u):
            soil = soil_of(u)
            rmodel, psi = self._forward(soil, basis, flow_bcs, gdir)
            resid = psi[self.observe] - self.data
            J = 0.5 * float(resid @ resid)
            dJ_du = np.zeros(basis.N)
            dJ_du[self.observe] = resid
            grads, _ = adjoint.steady_parameter_gradient(
                basis, rmodel, psi, dirichlet, dJ_du,
                [_ADJ.get(p, p) for p in names])
            # chain to unconstrained space: dJ/du = dJ/dp * dp/du
            g = np.array([grads[_ADJ.get(p, p)] * _dv_du(p, getattr(soil, p))
                          for p in names])
            self.loss_.append(J)
            return J, g

        res = minimize(objective, u0, jac=True, method="L-BFGS-B",
                       options={"maxiter": self.max_iter})
        self.soil_ = soil_of(res.x)
        self.params_ = {p: getattr(self.soil_, p) for p in names}
        self.loss_ = np.array(self.loss_)
        self.result_ = res
        return self

    def predict(self):
        """Head field at the calibrated soil."""
        m = self.model
        basis = m.domain.basis()
        _, psi = self._forward(self.soil_, basis, m._flow_bcs(), m._gravity_dir())
        return psi
