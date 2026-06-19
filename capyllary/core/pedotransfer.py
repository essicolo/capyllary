r"""Compositional pedotransfer: texture (ilr) -> hydraulic parameters.

A differentiable chain ``texture(ilr) -> (alpha, n, Ks)`` so the inverse problem
can propagate from observed water contents all the way back to the
*grain-size composition*, through a coherent Aitchison geometry (spec §5 — the
distinctive geotechnics x CoDa x differentiable-physics angle).

The default model is a transparent log-linear regression on the texture ilr
coordinates ``z = ilr([sand, silt, clay])`` (2-D)::

    log(alpha) = a0 + a . z
    log(n - 1) = b0 + b . z       (guarantees n > 1)
    log(Ks)    = c0 + c . z

This is intentionally simple and fully differentiable; published
pedotransfer-function coefficients can be dropped in via :class:`PTFCoeffs`.
The point here is the *plumbing*, not a calibrated PTF.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import compositional as comp

__all__ = ["PTFCoeffs", "default_coeffs", "texture_to_vg"]


@dataclass(frozen=True)
class PTFCoeffs:
    """Log-linear coefficients mapping texture ilr coords -> (alpha, n, Ks).

    Each ``*_w`` is a length-2 vector (one weight per ilr balance); each
    ``*_b`` is the intercept on the log scale.
    """

    alpha_b: float
    alpha_w: np.ndarray
    n_b: float
    n_w: np.ndarray
    ks_b: float
    ks_w: np.ndarray
    psi: np.ndarray = field(default_factory=lambda: comp.sbp_basis(D=3))


def default_coeffs() -> PTFCoeffs:
    """A plausible, monotone demo coefficient set (NOT a calibrated PTF).

    Signs follow soil intuition on the [sand, silt, clay] ilr balances: more
    sand -> larger alpha (coarser pores), larger Ks, n closer to coarse values.
    """
    return PTFCoeffs(
        alpha_b=np.log(2.0),      # ~2 1/m baseline
        alpha_w=np.array([0.8, 0.1]),
        n_b=np.log(0.6),          # n ~ 1.6 baseline (log(n-1))
        n_w=np.array([0.5, 0.05]),
        ks_b=np.log(1e-5),        # ~1e-5 m/s baseline
        ks_w=np.array([1.5, 0.2]),
    )


def texture_to_vg(texture, coeffs: PTFCoeffs | None = None, *, xp=np):
    r"""Map a texture composition ``[sand, silt, clay]`` to ``(alpha, n, Ks)``.

    Parameters
    ----------
    texture
        Composition(s), shape ``(..., 3)``; need not be closed.
    coeffs
        :class:`PTFCoeffs`; defaults to :func:`default_coeffs`.

    Returns
    -------
    (alpha, n, k_s) : tuple of arrays, shape ``(...,)`` each.
        ``n > 1`` and ``alpha, k_s > 0`` hold by construction.
    """
    if coeffs is None:
        coeffs = default_coeffs()
    z = comp.ilr(texture, coeffs.psi, xp=xp)  # (..., 2)
    aw = xp.asarray(coeffs.alpha_w)
    nw = xp.asarray(coeffs.n_w)
    cw = xp.asarray(coeffs.ks_w)

    log_alpha = coeffs.alpha_b + xp.sum(z * aw, axis=-1)
    log_nm1 = coeffs.n_b + xp.sum(z * nw, axis=-1)
    log_ks = coeffs.ks_b + xp.sum(z * cw, axis=-1)

    alpha = xp.exp(log_alpha)
    n = 1.0 + xp.exp(log_nm1)     # n > 1 guaranteed
    k_s = xp.exp(log_ks)
    return alpha, n, k_s
