r"""Relative hydraulic conductivity laws :math:`k_r(S_e)`.

Mualem-van Genuchten:

.. math::
    k_r = S_e^{L}\,\bigl[\,1 - (1 - S_e^{1/m})^{m}\,\bigr]^2, \qquad L \approx 1/2 .

The hand derivation of :math:`dk_r/d\psi` is the classic bug nest (spec §5):
we therefore expose :math:`k_r(S_e)` as a clean pure function and obtain its
derivative by AD (dual numbers), verified in :mod:`capyllary.validate`.
A guarded analytic ``dkr/dSe`` is also provided where a local derivative is
convenient.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "mvg_relative_conductivity",
    "mvg_dkr_dse",
    "bc_relative_conductivity",
    "hydraulic_conductivity",
]


# --------------------------------------------------------------------------- #
# Mualem-van Genuchten
# --------------------------------------------------------------------------- #
def mvg_relative_conductivity(se, n, *, L=0.5, xp=np):
    r"""Mualem-van Genuchten :math:`k_r(S_e)`.

    ``se`` is the effective saturation (use
    :func:`capyllary.core.retention.vg_effective_saturation`); ``n`` sets
    ``m = 1 - 1/n``.  Result lies in ``(0, 1]``.
    """
    m = 1.0 - 1.0 / n
    inner = 1.0 - xp.power(1.0 - xp.power(se, 1.0 / m), m)
    return xp.power(se, L) * xp.square(inner)


def mvg_dkr_dse(se, n, *, L=0.5, xp=np):
    r"""Analytic :math:`dk_r/dS_e` for Mualem-van Genuchten (WASM convenience).

    Prefer AD in general; this closed form is provided for the dual-number tier
    and is gradient-checked against AD in :mod:`capyllary.validate.gradcheck`.
    """
    m = 1.0 - 1.0 / n
    s1m = xp.power(se, 1.0 / m)               # Se^(1/m)
    g = 1.0 - s1m                              # 1 - Se^(1/m)
    gm = xp.power(g, m)                        # (1 - Se^(1/m))^m
    f = 1.0 - gm                               # bracket
    # d(s1m)/dSe = (1/m) Se^(1/m - 1)
    ds1m = (1.0 / m) * xp.power(se, 1.0 / m - 1.0)
    # d(gm)/dSe = m g^(m-1) * (-ds1m)
    dgm = m * xp.power(g, m - 1.0) * (-ds1m)
    df = -dgm
    # kr = Se^L * f^2  ->  dkr = L Se^(L-1) f^2 + Se^L * 2 f df
    return L * xp.power(se, L - 1.0) * xp.square(f) + xp.power(se, L) * 2.0 * f * df


# --------------------------------------------------------------------------- #
# Brooks-Corey (Mualem form)
# --------------------------------------------------------------------------- #
def bc_relative_conductivity(se, lam, *, L=0.5, xp=np):
    r"""Brooks-Corey-Mualem :math:`k_r = S_e^{\,L + 2 + 2/\lambda}`."""
    return xp.power(se, L + 2.0 + 2.0 / lam)


# --------------------------------------------------------------------------- #
# Absolute conductivity
# --------------------------------------------------------------------------- #
def hydraulic_conductivity(se, n, k_s, *, L=0.5, xp=np):
    r"""Unsaturated conductivity :math:`K = K_s\, k_r(S_e)` (Mualem-vG)."""
    return k_s * mvg_relative_conductivity(se, n, L=L, xp=xp)
