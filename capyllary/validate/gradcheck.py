"""Gradient checks: analytic vs dual-number vs finite-difference.

Used to certify that the constitutive derivatives agree to tolerance (spec §9):
the analytic capacity / sensitivity forms and the dual-number forward mode must
match each other, and both match a central finite difference.
"""

from __future__ import annotations

import numpy as np

from ..backends import diff

__all__ = [
    "finite_difference",
    "dual_derivative",
    "max_rel_error",
    "check_close",
]


def finite_difference(f, x, *, eps=1e-6, **kwargs):
    """Central finite-difference derivative ``df/dx`` (elementwise)."""
    x = np.asarray(x, dtype=float)
    return (f(x + eps, **kwargs) - f(x - eps, **kwargs)) / (2.0 * eps)


def dual_derivative(f, x, **kwargs):
    """Forward-mode dual-number derivative ``df/dx`` (elementwise).

    ``f`` must accept ``xp``; it is called with the dual namespace.
    """
    _, d = diff.derivative(f, x, **kwargs)
    return d


def max_rel_error(a, b, *, atol=1e-9):
    """Maximum relative error between two arrays (atol-regularised denominator)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    denom = np.maximum(np.abs(a), np.abs(b)) + atol
    return float(np.max(np.abs(a - b) / denom))


def check_close(a, b, *, rtol=1e-5, atol=1e-8, label=""):
    """Assert two arrays match; return the max relative error for reporting."""
    err = max_rel_error(a, b, atol=atol)
    if not np.allclose(a, b, rtol=rtol, atol=atol):
        raise AssertionError(
            f"gradcheck failed{' for ' + label if label else ''}: "
            f"max_rel_error={err:.3e} (rtol={rtol}, atol={atol})"
        )
    return err
