"""Compositional algebra in Aitchison geometry (ilr / clr / closure).

Three simplexes in the model — pore phase, texture, transported species — are
all carried in **isometric log-ratio (ilr)** coordinates.  The ilr space is
Euclidean and unconstrained, so an adjoint gradient taken there *is* the
Aitchison gradient (spec §4): positivity and the constant-sum constraint are
satisfied by construction, never by clipping.

The contrast (basis) matrix is built from an explicit **sequential binary
partition (SBP)**.  The default SBP is the standard "pivot" sequence
(part 1 vs the rest, then part 2 vs the rest, …), documented in
:func:`default_sbp`.

All functions are pure: pass ``xp=numpy`` (the default) to evaluate, or the
dual-number namespace to differentiate externally.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "default_sbp",
    "sbp_basis",
    "closure",
    "clr",
    "clr_inv",
    "ilr",
    "ilr_inv",
    "ilr_jacobian",
]


def default_sbp(D: int) -> np.ndarray:
    """Standard sequential binary partition sign matrix, shape ``(D-1, D)``.

    Row ``i`` (0-based) isolates part ``i`` (sign ``+1``) from all later parts
    (sign ``-1``); earlier parts carry ``0``.  This is the canonical "pivot"
    ilr basis (Egozcue & Pawlowsky-Glahn, 2005).
    """
    if D < 2:
        raise ValueError("composition needs at least 2 parts")
    theta = np.zeros((D - 1, D))
    for i in range(D - 1):
        theta[i, i] = 1.0
        theta[i, i + 1 :] = -1.0
    return theta


def sbp_basis(sbp: np.ndarray | None = None, D: int | None = None) -> np.ndarray:
    """Orthonormal contrast matrix ``Psi`` of shape ``(D-1, D)`` from an SBP.

    Given a sign matrix with entries in ``{+1, -1, 0}``, build the balance basis
    (Egozcue et al. 2003)::

        Psi[i, j] = +sqrt(s / (r (r+s)))   if sbp[i, j] = +1   (r = #'+', s = #'-')
                  = -sqrt(r / (s (r+s)))   if sbp[i, j] = -1
                  =  0                      otherwise

    Rows are orthonormal and sum to zero, so ``Psi @ ln(x) == Psi @ clr(x)``.
    Pass either an explicit ``sbp`` or a dimension ``D`` to use the default SBP.
    """
    if sbp is None:
        if D is None:
            raise ValueError("provide either `sbp` or `D`")
        sbp = default_sbp(D)
    sbp = np.asarray(sbp, dtype=float)
    nbal, D = sbp.shape
    psi = np.zeros_like(sbp)
    for i in range(nbal):
        row = sbp[i]
        r = int(np.sum(row > 0))
        s = int(np.sum(row < 0))
        if r == 0 or s == 0:
            raise ValueError(f"SBP row {i} must contain both + and - parts")
        psi[i, row > 0] = np.sqrt(s / (r * (r + s)))
        psi[i, row < 0] = -np.sqrt(r / (s * (r + s)))
    return psi


def closure(x, *, xp=np, total: float = 1.0):
    """Project onto the simplex: ``x / sum(x) * total`` along the last axis."""
    s = xp.sum(x, axis=-1, keepdims=True)
    return x / s * total


def clr(x, *, xp=np):
    """Centered log-ratio: ``ln(x) - mean(ln(x))`` along the last axis."""
    lx = xp.log(x)
    return lx - xp.mean(lx, axis=-1, keepdims=True)


def clr_inv(y, *, xp=np):
    """Inverse clr: ``closure(exp(y))``."""
    return closure(xp.exp(y), xp=xp)


def ilr(x, psi, *, xp=np):
    """Isometric log-ratio coordinates ``z = ln(x) @ Psi^T``.

    Parameters
    ----------
    x
        Composition(s), shape ``(..., D)``.  Need not be closed.
    psi
        Contrast matrix from :func:`sbp_basis`, shape ``(D-1, D)``.

    Returns
    -------
    z : array, shape ``(..., D-1)``
    """
    psi_t = xp.asarray(np.asarray(psi).T)
    return xp.matmul(xp.log(x), psi_t)


def ilr_inv(z, psi, *, xp=np, total: float = 1.0):
    """Inverse ilr: ``closure(exp(z @ Psi))``, shape ``(..., D)``."""
    psi_a = xp.asarray(np.asarray(psi))
    return closure(xp.exp(xp.matmul(z, psi_a)), xp=xp, total=total)


def ilr_jacobian(x, psi, *, xp=np):
    """Analytic Jacobian ``dz/dx`` of :func:`ilr`, shape ``(..., D-1, D)``.

    Since ``z_i = sum_j Psi[i,j] ln x_j``, we have ``dz_i/dx_j = Psi[i,j]/x_j``.
    """
    psi_a = np.asarray(psi)
    inv_x = 1.0 / x  # shape (..., D)
    # broadcast Psi (D-1, D) against 1/x (..., D) -> (..., D-1, D)
    return psi_a * inv_x[..., None, :]
