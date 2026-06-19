r"""Analytic / oracle references for direct validation (spec §9).

* :func:`gardner_steady_head` — closed-form steady vertical head profile for the
  Gardner (1958) exponential conductivity model :math:`K = K_s e^{a\psi}`, a
  clean analytic oracle for 1-D unsaturated flow.
* :func:`retention_roundtrip` — checks :math:`\theta(\psi)` against a tabulated
  reference and the capacity against finite differences of :math:`\theta`.

Heavier oracles (FiPy bilayer capillary barrier, pygeotech cross-checks) plug in
through the same comparison helpers; they are gated behind optional deps.
"""

from __future__ import annotations

import numpy as np

from ..core import retention as ret

__all__ = ["gardner_steady_head", "gardner_conductivity", "capacity_fd_check"]


def gardner_conductivity(psi, k_s, a):
    r"""Gardner exponential conductivity :math:`K(\psi) = K_s e^{a\psi}` (psi<=0)."""
    return k_s * np.exp(a * np.minimum(psi, 0.0))


def gardner_steady_head(z, *, q, k_s, a, psi_bottom, z_bottom=0.0):
    r"""Closed-form steady head for Gardner soil under constant flux ``q``.

    Steady 1-D Richards with :math:`K=K_s e^{a\psi}` and Darcy flux
    :math:`q = -K(\psi)(\partial_z\psi + 1)` (``q`` upward positive) integrates to

    .. math::
        e^{a\psi(z)} = -\frac{q}{K_s}
            + \Bigl(e^{a\psi_b} + \frac{q}{K_s}\Bigr)\,e^{-a (z - z_b)} .

    Returns ``psi(z)``.  This is an exact reference to check a numerical solver's
    steady state against (spec §9).
    """
    qstar = q / k_s
    e_b = np.exp(a * psi_bottom)
    e_psi = -qstar + (e_b + qstar) * np.exp(-a * (z - z_bottom))
    return np.log(e_psi) / a


def capacity_fd_check(psi, alpha, n, theta_r, theta_s, *, eps=1e-6):
    r"""Compare analytic vG capacity to a central difference of ``theta``.

    Returns ``(C_analytic, C_fd)`` arrays for inspection / assertion.
    """
    C = ret.vg_capacity(psi, alpha, n, theta_r, theta_s)
    th_p = ret.vg_water_content(psi + eps, alpha, n, theta_r, theta_s)
    th_m = ret.vg_water_content(psi - eps, alpha, n, theta_r, theta_s)
    C_fd = (th_p - th_m) / (2.0 * eps)
    return C, C_fd
