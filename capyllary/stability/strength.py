"""Drained shear-strength model for slope stability (Mohr-Coulomb)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["MohrCoulomb"]


@dataclass(frozen=True)
class MohrCoulomb:
    r"""Drained Mohr-Coulomb strength: :math:`\tau_f = c' + \sigma'_n\tan\phi'`.

    Parameters
    ----------
    c
        Effective cohesion :math:`c'` [Pa].
    phi
        Effective friction angle :math:`\phi'` [degrees].
    gamma
        Bulk unit weight :math:`\gamma` [N/m^3] (used to weigh the slices).
    """

    c: float
    phi: float
    gamma: float

    @property
    def tan_phi(self) -> float:
        return float(np.tan(np.radians(self.phi)))

    def tau_f(self, sigma_n_eff):
        r"""Shear strength at an effective normal stress ``sigma_n_eff`` [Pa].

        ``sigma_n_eff`` is **compression-positive**; tension carries no friction.
        """
        sn = np.maximum(np.asarray(sigma_n_eff, dtype=float), 0.0)
        return self.c + sn * self.tan_phi
