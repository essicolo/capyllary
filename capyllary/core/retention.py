r"""Water-retention laws: effective saturation, water content, capillary capacity.

Backend-neutral and pure (spec §3).  Branching at the saturation knot
:math:`\psi = 0` is done with ``xp.where`` (never a Python ``if`` on array
values), and bounds come from the parametrisation in :mod:`capyllary.core.params`
(never from ``clip``).

van Genuchten (1980), :math:`\psi < 0`:

.. math::

    S_e = \bigl(1 + |\alpha\psi|^{n}\bigr)^{-m}, \quad m = 1 - 1/n, \qquad
    \theta = \theta_r + (\theta_s - \theta_r)\, S_e .

The specific moisture capacity :math:`C(\psi) = d\theta/d\psi` is exposed
explicitly (the storage term of Richards' equation) with an analytic form, and
parameter sensitivities :math:`\partial\theta/\partial\alpha`,
:math:`\partial\theta/\partial n` are available either analytically or by AD.

.. note::
   :math:`S_e(\psi)` has a derivative *kink* at :math:`\psi = 0` (the vG knot):
   :math:`C` jumps from a positive value to 0 across saturation.  This is the
   physically correct discontinuity; an optional smoothing is left to the
   adapter, not baked into the law.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "vg_m",
    "vg_effective_saturation",
    "vg_water_content",
    "vg_capacity",
    "bc_effective_saturation",
    "bc_water_content",
    "bc_capacity",
]


# --------------------------------------------------------------------------- #
# van Genuchten
# --------------------------------------------------------------------------- #
def vg_m(n, *, xp=np):
    """Mualem closure ``m = 1 - 1/n``."""
    return 1.0 - 1.0 / n


def vg_effective_saturation(psi, alpha, n, *, xp=np):
    r"""van Genuchten effective saturation :math:`S_e(\psi) \in (0, 1]`.

    ``psi < 0`` is unsaturated; ``psi >= 0`` returns ``Se = 1``.
    """
    m = vg_m(n, xp=xp)
    au = xp.abs(alpha * psi)
    se_unsat = xp.power(1.0 + xp.power(au, n), -m)
    return xp.where(psi < 0.0, se_unsat, xp.ones_like(se_unsat))


def vg_water_content(psi, alpha, n, theta_r, theta_s, *, xp=np):
    r""":math:`\theta(\psi) = \theta_r + (\theta_s - \theta_r) S_e(\psi)`."""
    se = vg_effective_saturation(psi, alpha, n, xp=xp)
    return theta_r + (theta_s - theta_r) * se


def vg_capacity(psi, alpha, n, theta_r, theta_s, *, xp=np):
    r"""Specific moisture capacity :math:`C(\psi) = d\theta/d\psi` (analytic).

    With :math:`a = |\alpha\psi|^{n}` and :math:`m = 1 - 1/n`,

    .. math::
        \frac{dS_e}{d\psi}
          = -\,\frac{m\,n\,a}{\psi}\,(1 + a)^{-m-1}, \qquad \psi < 0,

    and :math:`C = (\theta_s - \theta_r)\, dS_e/d\psi`.  Returns 0 for
    :math:`\psi \ge 0` (saturated branch).
    """
    m = vg_m(n, xp=xp)
    au = xp.abs(alpha * psi)
    a = xp.power(au, n)
    # guard psi==0 in the division; the saturated branch is selected there anyway
    psi_safe = xp.where(psi < 0.0, psi, -xp.ones_like(psi))
    dse_dpsi = -m * n * a / psi_safe * xp.power(1.0 + a, -m - 1.0)
    cap = (theta_s - theta_r) * dse_dpsi
    return xp.where(psi < 0.0, cap, xp.zeros_like(cap))


# --------------------------------------------------------------------------- #
# Brooks-Corey (alternative law; same interface)
# --------------------------------------------------------------------------- #
def bc_effective_saturation(psi, alpha, lam, *, xp=np):
    r"""Brooks-Corey effective saturation.

    Air-entry head :math:`\psi_b = 1/\alpha`.  For suction beyond air entry
    (:math:`\alpha|\psi| > 1`): :math:`S_e = (\alpha|\psi|)^{-\lambda}`,
    else :math:`S_e = 1`.
    """
    au = xp.abs(alpha * psi)
    se_unsat = xp.power(au, -lam)
    unsat = (psi < 0.0) & (au > 1.0)
    return xp.where(unsat, se_unsat, xp.ones_like(se_unsat))


def bc_water_content(psi, alpha, lam, theta_r, theta_s, *, xp=np):
    r""":math:`\theta(\psi)` for Brooks-Corey."""
    se = bc_effective_saturation(psi, alpha, lam, xp=xp)
    return theta_r + (theta_s - theta_r) * se


def bc_capacity(psi, alpha, lam, theta_r, theta_s, *, xp=np):
    r"""Specific moisture capacity for Brooks-Corey (analytic).

    For :math:`\alpha|\psi| > 1`:
    :math:`dS_e/d\psi = -\lambda (\alpha|\psi|)^{-\lambda}/\psi`; 0 otherwise.
    """
    au = xp.abs(alpha * psi)
    se = xp.power(au, -lam)
    psi_safe = xp.where(psi < 0.0, psi, -xp.ones_like(psi))
    dse_dpsi = -lam * se / psi_safe
    cap = (theta_s - theta_r) * dse_dpsi
    unsat = (psi < 0.0) & (au > 1.0)
    return xp.where(unsat, cap, xp.zeros_like(cap))
