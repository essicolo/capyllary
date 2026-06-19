r"""Contaminant transport closures: hydrodynamic dispersion + species simplex.

Hydrodynamic dispersion tensor (Bear) on a velocity field :math:`\mathbf v`:

.. math::
    \mathbf D = (\alpha_T |\mathbf v| + D_m \tau)\,\mathbf I
        + (\alpha_L - \alpha_T)\,\frac{\mathbf v \otimes \mathbf v}{|\mathbf v|},

with longitudinal/transverse dispersivities :math:`\alpha_L, \alpha_T`,
molecular diffusion :math:`D_m` and tortuosity :math:`\tau`.

The species composition (phases / solutes of the contaminant) is a simplex
carried in the same ilr coordinates as everything else (spec §4).  The
*stabilised advection scheme* (SUPG/upwind) lives in a neighbouring module, not
here (spec §5, §10): this layer only evaluates differentiable closures.
"""

from __future__ import annotations

import numpy as np

from . import compositional as comp

__all__ = [
    "velocity_norm",
    "dispersion_tensor",
    "close_species",
    "species_ilr",
    "species_from_ilr",
]


def velocity_norm(v, *, eps=1e-30, xp=np):
    r"""Smooth Euclidean norm :math:`\sqrt{\mathbf v\cdot\mathbf v + \epsilon}`.

    The ``eps`` floor keeps the gradient finite at :math:`\mathbf v = 0` without
    a branch (spec §3: bounds by smoothing, not truncation).  ``v`` has the
    spatial components on the last axis.
    """
    return xp.sqrt(xp.sum(v * v, axis=-1) + eps)


def dispersion_tensor(v, alpha_L, alpha_T, *, D_m=0.0, tortuosity=1.0, eps=1e-30, xp=np):
    r"""Hydrodynamic dispersion tensor, shape ``(..., d, d)`` for ``d``-D ``v``.

    Parameters
    ----------
    v
        Darcy/seepage velocity, shape ``(..., d)``.
    alpha_L, alpha_T
        Longitudinal / transverse dispersivities.
    D_m, tortuosity
        Molecular diffusion and tortuosity factor (effective diffusion
        ``D_m * tortuosity``).
    """
    vnorm = velocity_norm(v, eps=eps, xp=xp)              # (...,)
    d = v.shape[-1]
    eye = xp.asarray(np.eye(d))
    # isotropic part: (alpha_T |v| + D_m tau) I
    iso = (alpha_T * vnorm + D_m * tortuosity)[..., None, None] * eye
    # anisotropic part: (alpha_L - alpha_T) v v^T / |v|
    vvt = v[..., :, None] * v[..., None, :]               # (..., d, d)
    aniso = (alpha_L - alpha_T) / vnorm[..., None, None] * vvt
    return iso + aniso


def close_species(parts, *, xp=np):
    """Close a species composition onto the simplex (sum to 1, last axis)."""
    return comp.closure(parts, xp=xp)


def species_ilr(parts, psi=None, *, xp=np):
    r"""ilr coordinates of a species composition of ``D`` parts.

    ``psi`` defaults to the standard ``D``-part SBP basis.
    """
    if psi is None:
        psi = comp.sbp_basis(D=parts.shape[-1])
    return comp.ilr(parts, psi, xp=xp)


def species_from_ilr(z, psi, *, xp=np, total=1.0):
    """Reconstruct a closed species composition from ilr coordinates."""
    return comp.ilr_inv(z, psi, xp=xp, total=total)
