r"""FE **stress-based** slope stability — a cross-check on the slice method.

Rather than assume interslice forces (the slice methods) or reduce strength to
failure (SRM, which needs plasticity), this solves the **elastic self-weight
stress field** once and reads the factor of safety straight off it:

.. math::
    \mathrm{FS} = \frac{\int_\Gamma \bigl(c' + \sigma'_n\tan\phi'\bigr)\,\mathrm dl}
                       {\int_\Gamma |\tau|\,\mathrm dl},

with the **total** normal/shear stress on the trial surface :math:`\Gamma` taken
from the FE field and the effective normal stress
:math:`\sigma'_n = \sigma_n - u` using the pore pressure from the flow solution
(drained, effective-stress principle).  Optimising :math:`\Gamma` gives the FE
critical surface, compared against the Janbu critical surface.

Plane-strain linear elasticity (the skeleton), self-weight body force
:math:`(0,-\gamma)`, base fixed and sides on rollers.  Stress is recovered per
element and interpolated.  (The other FE route — strength reduction — needs a
Mohr-Coulomb elastoplastic solver and is noted as future work.)
"""

from __future__ import annotations

import numpy as np

__all__ = ["elastic_stress_field", "fem_stress_fs", "fem_functional"]


def _lame(E, nu):
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    return lam, mu


def elastic_stress_field(mesh, *, E=2.0e7, nu=0.3, gamma=19e3):
    r"""Solve plane-strain self-weight elasticity; return stress interpolators.

    Returns ``(sxx, syy, sxy)`` callables of ``(x, y)`` giving the **total**
    stress (tension-positive) anywhere in the domain, plus the centroid stress
    arrays for inspection.
    """
    from scipy.interpolate import LinearNDInterpolator
    from skfem import (
        Basis, BilinearForm, ElementTriP1, ElementVector, LinearForm, condense,
        solve,
    )
    from skfem.helpers import ddot, eye, sym_grad, trace

    ub = Basis(mesh, ElementVector(ElementTriP1()))
    lam, mu = _lame(E, nu)

    @BilinearForm
    def stiffness(u, v, w):
        e = sym_grad(u)
        s = 2.0 * mu * e + eye(lam * trace(e), 2)
        return ddot(s, sym_grad(v))

    @LinearForm
    def body(v, w):
        return -gamma * v[1]          # gravity (0, -gamma) . v

    K = stiffness.assemble(ub)
    f = body.assemble(ub)

    # BCs from the bounding box: base fixed (both comps), sides on x-rollers.
    x, y = mesh.p
    xlo, xhi, ylo = x.min(), x.max(), y.min()
    base = ub.get_dofs(lambda p: np.isclose(p[1], ylo))
    sides = ub.get_dofs(lambda p: np.isclose(p[0], xlo) | np.isclose(p[0], xhi))
    D = np.unique(np.concatenate([
        base.flatten(),                       # base: all components fixed
        sides.nodal["u^1"],                   # sides: x-component (roller)
    ]))
    u = solve(*condense(K, f, D=D))

    # element-centroid total stress (tension-positive)
    uf = ub.interpolate(u)
    g = np.asarray(uf.grad)                    # (2, 2, nelem, nqp)
    exx = g[0, 0].mean(1)
    eyy = g[1, 1].mean(1)
    exy = 0.5 * (g[0, 1] + g[1, 0]).mean(1)
    tr = exx + eyy
    sxx = 2 * mu * exx + lam * tr
    syy = 2 * mu * eyy + lam * tr
    sxy = 2 * mu * exy
    cent = mesh.p[:, mesh.t].mean(axis=1).T    # (nelem, 2)
    Ixx = LinearNDInterpolator(cent, sxx)
    Iyy = LinearNDInterpolator(cent, syy)
    Ixy = LinearNDInterpolator(cent, sxy)

    def fld(I):
        return lambda xx, yy: np.nan_to_num(I(xx, yy), nan=0.0)

    return fld(Ixx), fld(Iyy), fld(Ixy), (cent, sxx, syy, sxy)


def fem_stress_fs(surface, stress, strength, pore_pressure=None, *,
                  nseg=80, ignore_suction=True):
    r"""Stress-based FS of ``surface`` from the FE stress field.

    ``stress`` is ``(sxx, syy, sxy)`` of ``(x, y)`` (tension-positive).
    """
    sxx, syy, sxy = stress
    xe, xx = surface.x_entry, surface.x_exit
    if not xx > xe:
        return np.inf
    xs = np.linspace(xe, xx, nseg + 1)
    ys = surface(xs)
    dx = np.diff(xs)
    dy = np.diff(ys)
    dl = np.hypot(dx, dy)
    txu, tyu = dx / dl, dy / dl                      # unit tangent (entry->exit)
    nxu, nyu = -tyu, txu                             # unit normal (rotate +90)

    xm = 0.5 * (xs[:-1] + xs[1:])
    ym = 0.5 * (ys[:-1] + ys[1:])
    Sxx, Syy, Sxy = sxx(xm, ym), syy(xm, ym), sxy(xm, ym)
    # traction t = sigma . n  (tension-positive)
    tx = Sxx * nxu + Sxy * nyu
    ty = Sxy * nxu + Syy * nyu
    sn = tx * nxu + ty * nyu                          # normal stress (tension +)
    tau = tx * txu + ty * tyu                         # shear stress along base

    sn_comp = -sn                                     # compression-positive
    if pore_pressure is not None:
        u = np.asarray(pore_pressure(xm, ym), dtype=float)
        if ignore_suction:
            u = np.maximum(u, 0.0)
        sn_comp = sn_comp - u                         # effective normal stress

    resist = np.sum((strength.c + np.maximum(sn_comp, 0.0) * strength.tan_phi) * dl)
    drive = np.sum(np.abs(tau) * dl)
    if drive <= 1e-9:
        return np.inf
    return float(resist / drive)


def fem_functional(domain, strength, pore_pressure=None, *,
                   E=2.0e7, nu=0.3, **kw):
    """Build an ``fs_of_surface`` from a one-off elastic self-weight solve."""
    sxx, syy, sxy, _ = elastic_stress_field(
        domain.mesh, E=E, nu=nu, gamma=strength.gamma)
    stress = (sxx, syy, sxy)

    def fs_of_surface(surface):
        return fem_stress_fs(surface, stress, strength, pore_pressure, **kw)

    return fs_of_surface
