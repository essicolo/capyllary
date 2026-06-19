"""Differentiation backend.

A single forward-mode AD engine, *external* to the core:

* **Dual numbers** (:class:`Dual` + the :data:`dual` namespace) — a pure
  numpy forward-mode AD that needs no compiler and runs anywhere numpy runs
  (including the browser / Pyodide).  A core function written against the
  Array-API subset differentiates by simply passing ``xp=dual`` and seeding one
  input with :func:`seed`.

The core never imports this module; it only ever sees an ``xp`` namespace.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "Dual",
    "dual",
    "seed",
    "constant",
    "derivative",
    "partial_derivative",
]


# --------------------------------------------------------------------------- #
# Forward-mode dual numbers
# --------------------------------------------------------------------------- #
class Dual:
    """Forward-mode dual number backed by numpy arrays.

    Carries a primal ``value`` and a single tangent ``deriv`` of the same shape.
    Comparisons act on the primal and return plain boolean arrays, so core code
    written with ``xp.where(psi < 0, ...)`` works unchanged with ``psi`` a Dual.
    """

    __slots__ = ("value", "deriv")
    # Make numpy defer to our reflected operators (e.g. ndarray + Dual).
    __array_priority__ = 1000

    def __init__(self, value, deriv=None):
        self.value = np.asarray(value, dtype=float)
        if deriv is None:
            self.deriv = np.zeros_like(self.value)
        else:
            self.deriv = np.broadcast_to(
                np.asarray(deriv, dtype=float), self.value.shape
            ).copy()

    # -- helpers ----------------------------------------------------------- #
    @staticmethod
    def _val(x):
        return x.value if isinstance(x, Dual) else np.asarray(x, dtype=float)

    @staticmethod
    def _der(x):
        return x.deriv if isinstance(x, Dual) else 0.0

    def __repr__(self):  # pragma: no cover - debug aid
        return f"Dual(value={self.value!r}, deriv={self.deriv!r})"

    # -- arithmetic -------------------------------------------------------- #
    def __add__(self, o):
        return Dual(self.value + self._val(o), self.deriv + self._der(o))

    __radd__ = __add__

    def __sub__(self, o):
        return Dual(self.value - self._val(o), self.deriv - self._der(o))

    def __rsub__(self, o):
        return Dual(self._val(o) - self.value, self._der(o) - self.deriv)

    def __mul__(self, o):
        ov, od = self._val(o), self._der(o)
        return Dual(self.value * ov, self.deriv * ov + self.value * od)

    __rmul__ = __mul__

    def __truediv__(self, o):
        ov, od = self._val(o), self._der(o)
        v = self.value / ov
        return Dual(v, (self.deriv - v * od) / ov)

    def __rtruediv__(self, o):
        ov, od = self._val(o), self._der(o)
        v = ov / self.value
        return Dual(v, (od - v * self.deriv) / self.value)

    def __neg__(self):
        return Dual(-self.value, -self.deriv)

    def __pow__(self, p):
        if isinstance(p, Dual):
            return dual.power(self, p)
        v = self.value**p
        return Dual(v, p * self.value ** (p - 1) * self.deriv)

    def __rpow__(self, base):
        # base ** self  with base a plain array/scalar
        bv = np.asarray(base, dtype=float)
        v = bv**self.value
        return Dual(v, v * np.log(bv) * self.deriv)

    # -- comparisons act on the primal ------------------------------------ #
    def __lt__(self, o):
        return self.value < self._val(o)

    def __le__(self, o):
        return self.value <= self._val(o)

    def __gt__(self, o):
        return self.value > self._val(o)

    def __ge__(self, o):
        return self.value >= self._val(o)

    def __eq__(self, o):  # pragma: no cover
        return self.value == self._val(o)

    def __ne__(self, o):  # pragma: no cover
        return self.value != self._val(o)

    __hash__ = None

    # -- shape sugar ------------------------------------------------------- #
    @property
    def shape(self):
        return self.value.shape

    def __getitem__(self, idx):
        return Dual(self.value[idx], self.deriv[idx])


def _as_dual(x):
    return x if isinstance(x, Dual) else Dual(x)


class _DualNamespace:
    """A minimal Array-API-shaped namespace operating on :class:`Dual`.

    Pass this as ``xp`` to any core function to obtain forward-mode derivatives
    with no compiler.  Only the subset used by the core is implemented.
    """

    __name__ = "capyllary.dual"

    # constants ---------------------------------------------------------- #
    pi = np.pi
    inf = np.inf
    newaxis = np.newaxis

    # constructors ------------------------------------------------------- #
    @staticmethod
    def asarray(x):
        return _as_dual(x)

    @staticmethod
    def zeros_like(x):
        return Dual(np.zeros_like(Dual._val(x)))

    @staticmethod
    def ones_like(x):
        return Dual(np.ones_like(Dual._val(x)))

    @staticmethod
    def full_like(x, fill):
        return Dual(np.full_like(Dual._val(x), Dual._val(fill)))

    # elementwise unary -------------------------------------------------- #
    @staticmethod
    def abs(x):
        x = _as_dual(x)
        return Dual(np.abs(x.value), np.sign(x.value) * x.deriv)

    @staticmethod
    def exp(x):
        x = _as_dual(x)
        v = np.exp(x.value)
        return Dual(v, v * x.deriv)

    @staticmethod
    def log(x):
        x = _as_dual(x)
        return Dual(np.log(x.value), x.deriv / x.value)

    @staticmethod
    def log1p(x):
        x = _as_dual(x)
        return Dual(np.log1p(x.value), x.deriv / (1.0 + x.value))

    @staticmethod
    def sqrt(x):
        x = _as_dual(x)
        v = np.sqrt(x.value)
        return Dual(v, x.deriv / (2.0 * v))

    @staticmethod
    def square(x):
        x = _as_dual(x)
        return Dual(x.value**2, 2.0 * x.value * x.deriv)

    @staticmethod
    def sign(x):
        # piecewise-constant: zero tangent
        return Dual(np.sign(Dual._val(x)))

    # elementwise binary ------------------------------------------------- #
    @staticmethod
    def power(a, b):
        a, b = _as_dual(a), _as_dual(b)
        v = a.value**b.value
        # d(a^b) = a^b (b' ln a + b a'/a)
        log_a = np.where(a.value > 0, np.log(np.where(a.value > 0, a.value, 1.0)), 0.0)
        da = b.value * a.deriv / np.where(a.value != 0, a.value, 1.0)
        db = b.deriv * log_a
        return Dual(v, v * (da + db))

    @staticmethod
    def maximum(a, b):
        a, b = _as_dual(a), _as_dual(b)
        pick_a = a.value >= b.value
        return Dual(
            np.where(pick_a, a.value, b.value),
            np.where(pick_a, a.deriv, b.deriv),
        )

    @staticmethod
    def minimum(a, b):
        a, b = _as_dual(a), _as_dual(b)
        pick_a = a.value <= b.value
        return Dual(
            np.where(pick_a, a.value, b.value),
            np.where(pick_a, a.deriv, b.deriv),
        )

    @staticmethod
    def where(cond, a, b):
        a, b = _as_dual(a), _as_dual(b)
        cond = np.asarray(cond)
        return Dual(
            np.where(cond, a.value, b.value),
            np.where(cond, a.deriv, b.deriv),
        )

    # reductions --------------------------------------------------------- #
    @staticmethod
    def sum(x, axis=None, keepdims=False):
        x = _as_dual(x)
        return Dual(
            np.sum(x.value, axis=axis, keepdims=keepdims),
            np.sum(x.deriv, axis=axis, keepdims=keepdims),
        )

    @staticmethod
    def mean(x, axis=None, keepdims=False):
        x = _as_dual(x)
        return Dual(
            np.mean(x.value, axis=axis, keepdims=keepdims),
            np.mean(x.deriv, axis=axis, keepdims=keepdims),
        )

    # array manipulation ------------------------------------------------- #
    @staticmethod
    def stack(arrays, axis=0):
        arrays = [_as_dual(a) for a in arrays]
        return Dual(
            np.stack([a.value for a in arrays], axis=axis),
            np.stack([a.deriv for a in arrays], axis=axis),
        )

    @staticmethod
    def concatenate(arrays, axis=0):
        arrays = [_as_dual(a) for a in arrays]
        return Dual(
            np.concatenate([a.value for a in arrays], axis=axis),
            np.concatenate([a.deriv for a in arrays], axis=axis),
        )

    # linear algebra (small) -------------------------------------------- #
    @staticmethod
    def matmul(a, b):
        a, b = _as_dual(a), _as_dual(b)
        return Dual(
            a.value @ b.value,
            a.deriv @ b.value + a.value @ b.deriv,
        )


dual = _DualNamespace()


# --------------------------------------------------------------------------- #
# Convenience seeding / derivative drivers
# --------------------------------------------------------------------------- #
def seed(x):
    """Wrap ``x`` as a Dual with unit tangent (the variable being differentiated)."""
    x = np.asarray(x, dtype=float)
    return Dual(x, np.ones_like(x))


def constant(x):
    """Wrap ``x`` as a Dual with zero tangent (held fixed)."""
    return Dual(x)


def derivative(f, x, **kwargs):
    """Elementwise derivative ``df/dx`` of an Array-API core function.

    ``f`` must accept ``xp`` and operate elementwise.  ``x`` is seeded with a
    unit tangent; all other arguments pass through as constants.  Returns
    ``(value, derivative)`` as numpy arrays.
    """
    out = f(seed(x), xp=dual, **kwargs)
    out = _as_dual(out)
    return out.value, out.deriv


def partial_derivative(f, args: dict, name: str, **kwargs):
    """Elementwise partial derivative ``d f / d args[name]``.

    All entries of ``args`` are passed as keyword arguments; the one named
    ``name`` is seeded.  Returns ``(value, derivative)``.
    """
    seeded = {k: (seed(v) if k == name else constant(v)) for k, v in args.items()}
    out = _as_dual(f(xp=dual, **seeded, **kwargs))
    return out.value, out.deriv
