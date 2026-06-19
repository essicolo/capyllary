r"""Limit-equilibrium factor of safety by **Janbu's simplified** method.

Force-equilibrium method of slices, valid for a **general (non-circular)** slip
surface.  For slices of width :math:`b_i`, base angle :math:`\alpha_i`, weight
:math:`W_i`, base pore pressure :math:`u_i` and Mohr-Coulomb strength
:math:`(c', \phi')`:

.. math::
    \mathrm{FS} = f_0\,
    \frac{\sum \bigl[c'b_i + (W_i - u_i b_i)\tan\phi'\bigr] / n_{\alpha,i}}
         {\sum W_i \tan\alpha_i},
    \qquad
    n_{\alpha,i} = \cos^2\alpha_i\Bigl(1 + \tfrac{\tan\alpha_i\tan\phi'}{\mathrm{FS}}\Bigr).

FS appears on both sides through :math:`n_\alpha`, so it is found by fixed-point
iteration.  :math:`f_0` is Janbu's empirical correction for the neglected
interslice shear (depends on the surface depth-to-length ratio).

**Sign convention.** Slices are traversed from ``x_entry`` to ``x_exit`` (the
assumed sliding direction).  ``alpha`` is positive where the base **descends**
in that direction — so the upper slices drive (``+``) and the toe slices resist
(``-``).  ``Sum W*tan(alpha) > 0`` is required for a kinematically valid surface.
"""

from __future__ import annotations

import numpy as np

__all__ = ["janbu_fs"]


def _janbu_f0(surface, depth_to_length_b1=0.5):
    """Janbu correction factor f0 from the depth-to-length ratio of the surface.

    The empirical fit ``1 + b1(d/L - 1.4(d/L)^2)`` is only meaningful for the
    usual shallow surfaces; it is clamped to its physical range ``[1, 1.2]`` so
    an optimiser cannot exploit the parabola turning negative for an implausibly
    short/deep trial.
    """
    x0, x1 = surface.x_entry, surface.x_exit
    L = np.hypot(x1 - x0, surface(x1) - surface(x0))
    chord = np.interp(surface.x, [x0, x1], [surface(x0), surface(x1)])
    d = max(float(np.max(chord - surface.y)), 0.0)  # max depth below the chord
    dl = min(d / L, 0.357) if L > 0 else 0.0        # cap at the parabola peak
    return float(np.clip(1.0 + depth_to_length_b1 * (dl - 1.4 * dl * dl), 1.0, 1.2))


def janbu_fs(surface, ground, strength, pore_pressure=None, *,
             nslice=50, f0=True, ignore_suction=True, max_iter=100, tol=1e-6):
    r"""Factor of safety of ``surface`` by Janbu's simplified method.

    Parameters
    ----------
    surface
        A :class:`~capyllary.stability.surface.SlipSurface`.
    ground
        Callable ``x -> ground elevation``.
    strength
        A :class:`~capyllary.stability.strength.MohrCoulomb`.
    pore_pressure
        Callable ``(x, y) -> u`` [Pa] at the slip base, or ``None`` (dry).
    f0
        Apply Janbu's f0 interslice-shear correction.
    ignore_suction
        Clamp negative pore pressure (suction) to 0 — the conservative,
        standard drained choice.

    Returns
    -------
    The factor of safety, or ``inf`` for a kinematically invalid surface
    (slip above ground, no net driving force).
    """
    xe, xx = surface.x_entry, surface.x_exit
    if not xx > xe:
        return np.inf
    edges = np.linspace(xe, xx, nslice + 1)
    xm = 0.5 * (edges[:-1] + edges[1:])
    b = (xx - xe) / nslice

    yb = surface(xm)                       # slip-base elevation at slice mids
    yt = ground(xm)                        # ground elevation
    h = yt - yb
    if np.any(h <= 1e-9):                  # surface must lie below the ground
        return np.inf

    ybe = surface(edges)
    # alpha > 0 where the base DESCENDS in the entry->exit direction
    alpha = np.arctan2(-(ybe[1:] - ybe[:-1]), edges[1:] - edges[:-1])
    if np.any(np.abs(alpha) > np.radians(70.0)):   # near-vertical base: implausible
        return np.inf

    W = strength.gamma * h * b
    if pore_pressure is not None:
        u = np.asarray(pore_pressure(xm, yb), dtype=float)
        if ignore_suction:
            u = np.maximum(u, 0.0)
    else:
        u = np.zeros_like(xm)

    tan_phi, c = strength.tan_phi, strength.c
    cos_a, tan_a = np.cos(alpha), np.tan(alpha)
    drive = float(np.sum(W * tan_a))
    if drive <= 0.0:                       # no net driving -> not a failure mode
        return np.inf

    resist0 = c * b + (W - u * b) * tan_phi   # numerator (FS-independent part)
    fs = 1.0
    for _ in range(max_iter):
        # m_alpha must stay well clear of zero, else the slice method is invalid
        # (the classic Bishop/Janbu steep-slice singularity).
        m_alpha = cos_a * (1.0 + tan_a * tan_phi / fs)
        if np.any(m_alpha < 0.2):
            return np.inf
        fs_new = float(np.sum(resist0 / (cos_a * m_alpha))) / drive
        if not np.isfinite(fs_new) or fs_new <= 0.0:
            return np.inf
        if abs(fs_new - fs) < tol:
            fs = fs_new
            break
        fs = fs_new
    if f0:
        fs *= _janbu_f0(surface)
    return fs if fs > 0.0 else np.inf
