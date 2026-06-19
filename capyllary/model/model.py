"""The :class:`Model` estimator and its :class:`Solution`.

``Model`` bundles a domain, material(s), physics and boundary conditions and
compiles them to the differentiable adapters.  ``.solve()`` is the "fit": it
runs ``solve_richards`` (flow only) or ``solve_biot`` (when mechanics/transport
are present) and returns a :class:`Solution` with lazy field accessors and a
``.plot``.

``get_params`` / ``set_params`` expose the material parameters as a flat dict —
the hook :mod:`capyllary.model.inverse` calibrates through.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import physics as phys
from .materials import VanGenuchten, lower_field, material_field

__all__ = ["Model", "Solution"]


@dataclass
class Model:
    """A declarative unsaturated-flow / poromechanics / transport problem."""

    domain: object
    physics: object = field(default_factory=phys.Richards)
    bcs: tuple = ()
    ic: object = -1.0
    material: object = None          # a Soil (homogeneous domains)
    name: str | None = None

    # -- sklearn-style params (the material is the calibration target) ---- #
    def get_params(self) -> dict:
        if self.material is not None:
            return dict(self.material.get_params())
        soils, _ = self.domain.materials()
        return {lab: dict(s.get_params()) for lab, s in soils.items()}

    def set_params(self, **changes) -> "Model":
        if self.material is None:
            raise ValueError("set_params needs a homogeneous `material=`")
        return Model(self.domain, self.physics, self.bcs, self.ic,
                     self.material.set_params(**changes), self.name)

    # -- gravity / flow-model lowering ----------------------------------- #
    def _gravity_dir(self):
        r = self.physics.find(phys.Richards)
        g = r.gravity if r is not None else None
        return self.domain.up_axis if g is None else g

    def _flow_model(self, gravity_dir):
        mats = self.domain.materials()
        if mats is None:
            if self.material is None:
                raise ValueError("provide material= for a homogeneous domain")
            return self.material.lower(gravity_dir=gravity_dir)
        soils, labels = mats
        params, family = material_field(soils, labels)
        return lower_field(family, params, gravity_dir)

    # -- solve ----------------------------------------------------------- #
    def solve(self, *, steady=False, dt=None, steps=1, t0=0.0,
              return_history=False, **solver_kw):
        if (self.physics.find(phys.Poromechanics) is not None
                or self.physics.find(phys.Transport) is not None):
            return self._solve_coupled(dt=dt, steps=steps, t0=t0,
                                       return_history=return_history, **solver_kw)
        return self._solve_flow(steady=steady, dt=dt, steps=steps, t0=t0,
                                return_history=return_history, **solver_kw)

    def _flow_bcs(self):
        return [bc.lower(self.domain) for bc in self.bcs if bc.field == "head"]

    def _solve_flow(self, *, steady, dt, steps, t0, return_history, **kw):
        from ..adapters.skfem import solve_richards
        basis = self.domain.basis()
        model = self._flow_model(self._gravity_dir())
        out = solve_richards(basis, model, self._flow_bcs(), ic=self.ic,
                             dt=dt or 1.0, nsteps=steps, t0=t0, steady=steady,
                             return_history=return_history, **kw)
        if return_history:
            return Solution(self, basis=basis, flow_model=model, head=out[-1],
                            head_history=out)
        return Solution(self, basis=basis, flow_model=model, head=out)

    def _solve_coupled(self, *, dt, steps, t0, return_history, **kw):
        from ..adapters import poromechanics as pm
        if not isinstance(self.material, VanGenuchten):
            raise TypeError("coupled physics currently needs a VanGenuchten "
                            "material (BiotModel is van Genuchten based)")
        gdir = self._gravity_dir()
        stable = kw.pop("stable", False)
        pbasis, ubasis = self.domain.biot_bases(stable=stable)
        s = self.material
        mech = self.physics.find(phys.Poromechanics) or phys.Poromechanics(biot=0.0)
        model = pm.BiotModel(
            alpha=s.alpha, n=s.n, k_s=s.Ks, theta_r=s.theta_r, theta_s=s.theta_s,
            L=s.L, young=mech.young, poisson=mech.poisson, biot=mech.biot,
            n0=mech.n0, rho_g=mech.rho_g, perm_feedback=mech.perm_feedback,
            gravity_dir=gdir)

        flow_bcs = [bc.lower(self.domain) for bc in self.bcs if bc.field == "head"]
        fixed = [bc for bc in self.bcs if isinstance(bc, _is_fixed())]
        if not fixed:
            raise ValueError("coupled physics needs a Fixed(...) displacement BC")
        u_fixed = fixed[0].lower(self.domain)
        u_traction = [bc.lower(self.domain) for bc in self.bcs
                      if bc.field == "displacement" and not isinstance(bc, _is_fixed())]
        c_bcs = [bc.lower(self.domain) for bc in self.bcs
                 if bc.field == "concentration"]
        tphys = self.physics.find(phys.Transport)
        transport = (pm.TransportParams(tphys.alpha_L, tphys.alpha_T,
                                        tphys.D_m, tphys.tortuosity)
                     if tphys is not None else None)

        out = pm.solve_biot(
            pbasis, ubasis, model, flow_bcs=flow_bcs, u_fixed=u_fixed,
            u_traction=u_traction, ic=self.ic, dt=dt or 600.0, nsteps=steps,
            t0=t0, transport=transport, c_bcs=c_bcs,
            return_history=return_history, **kw)

        if transport is not None:
            if return_history:
                ph, uh, ch = out
                return Solution(self, basis=pbasis, ubasis=ubasis, flow_model=model,
                                head=ph[-1], displacement=uh[-1], concentration=ch[-1],
                                head_history=ph, displacement_history=uh,
                                concentration_history=ch)
            psi, u, c = out
            return Solution(self, basis=pbasis, ubasis=ubasis, flow_model=model,
                            head=psi, displacement=u, concentration=c)
        if return_history:
            ph, uh = out
            return Solution(self, basis=pbasis, ubasis=ubasis, flow_model=model,
                            head=ph[-1], displacement=uh[-1],
                            head_history=ph, displacement_history=uh)
        psi, u = out
        return Solution(self, basis=pbasis, ubasis=ubasis, flow_model=model,
                        head=psi, displacement=u)


def _is_fixed():
    from .bcs import Fixed
    return Fixed


class Solution:
    """Result of :meth:`Model.solve` — fields + a ``.plot``."""

    def __init__(self, model, *, basis, flow_model, head, ubasis=None,
                 displacement=None, concentration=None, head_history=None,
                 displacement_history=None, concentration_history=None):
        self.model = model
        self.basis = basis
        self.ubasis = ubasis
        self._flow_model = flow_model
        self.head = np.asarray(head)
        self.displacement = displacement
        self.concentration = concentration
        self.head_history = head_history
        self.displacement_history = displacement_history
        self.concentration_history = concentration_history

    # -- derived fields -------------------------------------------------- #
    @property
    def mesh(self):
        return self.basis.mesh

    @property
    def coords(self):
        return self.basis.mesh.p

    def _nodal_soil(self):
        """(family, dict of per-node params) for retention evaluation."""
        from .materials import VanGenuchten, Gardner, BrooksCorey
        mats = self.model.domain.materials()
        if mats is None:
            s = self.model.material
            return type(s), {k: getattr(s, k) for k in s.param_names()}
        soils, labels = mats
        # nodal material = the finest (largest label) adjacent element
        nn = self.mesh.p.shape[1]
        nodemat = np.full(nn, -1)
        t = self.mesh.t
        for e in range(t.shape[1]):
            for ni in t[:, e]:
                nodemat[ni] = max(nodemat[ni], labels[e])
        family = type(soils[next(iter(soils))])
        keys = soils[next(iter(soils))].param_names()
        tab = {k: np.array([getattr(soils[m], k) for m in sorted(soils)])
               for k in keys}
        order = {m: i for i, m in enumerate(sorted(soils))}
        rows = np.array([order[m] for m in nodemat])
        return family, {k: tab[k][rows] for k in keys}

    @property
    def saturation(self):
        from .materials import VanGenuchten, Gardner, BrooksCorey
        from ..core import retention as ret
        fam, p = self._nodal_soil()
        if fam is VanGenuchten:
            return ret.vg_effective_saturation(self.head, p["alpha"], p["n"])
        if fam is BrooksCorey:
            return ret.bc_effective_saturation(self.head, p["alpha"], p["lam"])
        return np.where(self.head < 0, np.exp(p["a"] * np.minimum(self.head, 0)), 1.0)

    @property
    def water_content(self):
        fam, p = self._nodal_soil()
        return p["theta_r"] + (p["theta_s"] - p["theta_r"]) * self.saturation

    @property
    def flux(self):
        """Element-wise Darcy flux ``(centroids, q)``."""
        from ..adapters.skfem import darcy_flux_elements
        return darcy_flux_elements(self.basis, self._flow_model, self.head)

    # -- plotting -------------------------------------------------------- #
    def plot(self, field="head", ax=None, **kw):
        import matplotlib.pyplot as plt
        vals = getattr(self, field) if isinstance(field, str) else field
        x = self.coords
        if ax is None:
            _, ax = plt.subplots(figsize=(5, 4) if self.mesh.p.shape[0] == 1
                                 else (8, 4))
        if self.mesh.p.shape[0] == 1:
            ax.plot(np.asarray(vals), x[0], **kw)
            ax.set(xlabel=field if isinstance(field, str) else "value", ylabel="z")
        else:
            # ``extend="both"`` fills regions at/above the top level (and below
            # the bottom) — without it, fully-saturated triangles (S_e == 1 at
            # all nodes) sit exactly on the top level and render as white holes.
            tpc = ax.tricontourf(x[0], x[1], self.mesh.t.T, np.asarray(vals),
                                 levels=kw.pop("levels", 20),
                                 extend=kw.pop("extend", "both"),
                                 cmap=kw.pop("cmap", "viridis"))
            ax.set(aspect="equal", xlabel="x", ylabel="y",
                   title=field if isinstance(field, str) else "")
            plt.colorbar(tpc, ax=ax, shrink=0.8)
        return ax
