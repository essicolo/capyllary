r"""Unsaturated poromechanics constitutive relations.

Bishop effective stress (spec §5):

.. math::
    \boldsymbol\sigma' = (\boldsymbol\sigma - u_a \mathbf I)
        + \chi\,(u_a - u_w)\,\mathbf I, \qquad \chi \approx S_e .

plus Biot coupling: the porosity evolves with volumetric strain
:math:`n(\varepsilon_v)`, permeability follows porosity :math:`k(n)`
(Kozeny-Carman, optional), and the **full pore simplex stays alive** — the
solid fraction :math:`1-n` moves with :math:`\varepsilon_v` (spec §5).

Sign convention: ``eps_v`` is the volumetric strain, *positive in extension*
(dilation).  Compression therefore reduces porosity.  All functions pure and
backend-neutral.
"""

from __future__ import annotations

import numpy as np

from . import compositional as comp

__all__ = [
    "chi_bishop",
    "suction",
    "effective_stress_scalar",
    "biot_effective_stress_scalar",
    "porosity_from_strain",
    "kozeny_carman",
    "pore_simplex",
    "pore_ilr",
]


def chi_bishop(se, *, xp=np):
    r"""Bishop effective-stress parameter, default :math:`\chi = S_e`."""
    return se


def suction(u_a, u_w, *, xp=np):
    r"""Matric suction :math:`s = u_a - u_w`."""
    return u_a - u_w


def effective_stress_scalar(sigma, u_a, u_w, se, *, chi=None, xp=np):
    r"""Bishop effective (mean) stress for a scalar/array stress measure.

    .. math:: \sigma' = (\sigma - u_a) + \chi (u_a - u_w).

    ``chi`` defaults to :func:`chi_bishop` (i.e. ``Se``).  Pass a precomputed
    ``chi`` array to override (spec: "surchargeable").
    """
    if chi is None:
        chi = chi_bishop(se, xp=xp)
    return (sigma - u_a) + chi * (u_a - u_w)


def biot_effective_stress_scalar(sigma, p, b, *, xp=np):
    r"""Biot effective (mean) stress :math:`\sigma' = \sigma + b\,p`.

    ``p`` is pore pressure (here the equivalent pore pressure, e.g.
    :math:`p = u_a - \chi s` for the unsaturated case), ``b`` the Biot
    coefficient.  Tension-positive convention.
    """
    return sigma + b * p


def porosity_from_strain(n0, eps_v, *, xp=np):
    r"""Porosity update under volumetric strain (mass-conserving solid).

    The solid volume is conserved, so :math:`(1-n) = (1-n_0)/(1+\varepsilon_v)`,
    giving

    .. math:: n = 1 - \frac{1 - n_0}{1 + \varepsilon_v}.

    Reduces to :math:`n \approx n_0 + (1-n_0)\varepsilon_v` for small strain.
    """
    return 1.0 - (1.0 - n0) / (1.0 + eps_v)


def kozeny_carman(k0, n, n0, *, xp=np):
    r"""Kozeny-Carman permeability-porosity update.

    .. math::
        k = k_0\,\Bigl(\frac{n}{n_0}\Bigr)^{3}
                 \Bigl(\frac{1-n_0}{1-n}\Bigr)^{2}.
    """
    return k0 * xp.power(n / n0, 3.0) * xp.power((1.0 - n0) / (1.0 - n), 2.0)


def pore_simplex(n, theta, *, xp=np):
    r"""Assemble the pore-phase composition ``[solid, water, air]``.

    With porosity ``n`` and volumetric water content ``theta``:
    solid ``= 1 - n``, water ``= theta``, air ``= n - theta``.  Returns an
    array with the three parts stacked on the last axis (already a closed
    composition since the parts sum to 1).
    """
    solid = 1.0 - n
    water = theta
    air = n - theta
    return xp.stack([solid, water, air], axis=-1)


def pore_ilr(n, theta, psi=None, *, xp=np):
    r"""ilr coordinates of the pore simplex ``[solid, water, air]``.

    ``psi`` defaults to the standard 3-part SBP basis.  This is the coupled
    hydromechanical state in Aitchison coordinates (spec §4).
    """
    if psi is None:
        psi = comp.sbp_basis(D=3)
    x = pore_simplex(n, theta, xp=xp)
    return comp.ilr(x, psi, xp=xp)
