"""Parameter <-> unconstrained-space maps for the inverse problem.

The adjoint optimiser works in unconstrained R^k *without walls* (spec §4):
constraints are absorbed into the parametrisation so positivity, closure and
box bounds hold by construction.

* positive scalars (alpha, Ks, n-1)         -> ``log``          (a 1-balance ilr)
* compositions (texture, pore state)        -> ``ilr``          (see compositional)
* box-bounded scalars (theta in [thr, ths]) -> ``logit``

A :class:`ParamSpec` describes one parameter's transform; :func:`pack` /
:func:`unpack` flatten a dict of parameters to/from a single vector for the
optimiser.  Everything is backend-neutral (pass ``xp``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import compositional as comp

__all__ = [
    "log_to_unconstrained",
    "log_from_unconstrained",
    "shifted_log_to_unconstrained",
    "shifted_log_from_unconstrained",
    "logit_to_unconstrained",
    "logit_from_unconstrained",
    "ParamSpec",
    "pack",
    "unpack",
]


# --------------------------------------------------------------------------- #
# Elementary maps (each a bijection R^k -> constrained set)
# --------------------------------------------------------------------------- #
def log_to_unconstrained(p, *, xp=np):
    """Positive ``p`` -> unconstrained ``log(p)``."""
    return xp.log(p)


def log_from_unconstrained(u, *, xp=np):
    """Unconstrained ``u`` -> positive ``exp(u)``."""
    return xp.exp(u)


def shifted_log_to_unconstrained(p, *, shift=1.0, xp=np):
    """``p > shift`` -> ``log(p - shift)``.  Use ``shift=1`` for vG ``n``."""
    return xp.log(p - shift)


def shifted_log_from_unconstrained(u, *, shift=1.0, xp=np):
    """Inverse of :func:`shifted_log_to_unconstrained`: ``shift + exp(u)``."""
    return shift + xp.exp(u)


def logit_to_unconstrained(p, *, lo=0.0, hi=1.0, xp=np):
    """Box-bounded ``p in (lo, hi)`` -> unconstrained logit."""
    t = (p - lo) / (hi - lo)
    return xp.log(t) - xp.log(1.0 - t)


def logit_from_unconstrained(u, *, lo=0.0, hi=1.0, xp=np):
    """Unconstrained ``u`` -> ``p in (lo, hi)`` via the logistic."""
    t = 1.0 / (1.0 + xp.exp(-u))
    return lo + (hi - lo) * t


# --------------------------------------------------------------------------- #
# Declarative parameter specs + (un)packing
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ParamSpec:
    """How one named parameter maps to/from unconstrained coordinates.

    kind
        ``"positive"`` (log), ``"shifted_positive"`` (log of p-shift),
        ``"bounded"`` (logit in [lo, hi]), ``"composition"`` (ilr), or
        ``"free"`` (identity).
    size
        Number of *unconstrained* coordinates this parameter occupies.  For a
        composition of ``D`` parts this is ``D-1``; for scalars, 1 (or the
        array length).
    """

    name: str
    kind: str = "positive"
    size: int = 1
    shift: float = 1.0
    lo: float = 0.0
    hi: float = 1.0
    psi: np.ndarray | None = None  # contrast matrix for compositions

    def to_unconstrained(self, value, *, xp=np):
        if self.kind == "positive":
            return log_to_unconstrained(value, xp=xp)
        if self.kind == "shifted_positive":
            return shifted_log_to_unconstrained(value, shift=self.shift, xp=xp)
        if self.kind == "bounded":
            return logit_to_unconstrained(value, lo=self.lo, hi=self.hi, xp=xp)
        if self.kind == "composition":
            return comp.ilr(value, self.psi, xp=xp)
        if self.kind == "free":
            return value
        raise ValueError(f"unknown ParamSpec.kind: {self.kind!r}")

    def from_unconstrained(self, u, *, xp=np):
        if self.kind == "positive":
            return log_from_unconstrained(u, xp=xp)
        if self.kind == "shifted_positive":
            return shifted_log_from_unconstrained(u, shift=self.shift, xp=xp)
        if self.kind == "bounded":
            return logit_from_unconstrained(u, lo=self.lo, hi=self.hi, xp=xp)
        if self.kind == "composition":
            return comp.ilr_inv(u, self.psi, xp=xp)
        if self.kind == "free":
            return u
        raise ValueError(f"unknown ParamSpec.kind: {self.kind!r}")


def pack(params: dict, specs, *, xp=np):
    """Flatten a dict of constrained parameters into one unconstrained vector.

    ``specs`` is an ordered iterable of :class:`ParamSpec`.  Returns a 1-D array
    formed by concatenating each parameter's unconstrained coordinates.
    """
    chunks = []
    for spec in specs:
        u = spec.to_unconstrained(params[spec.name], xp=xp)
        chunks.append(xp.asarray(u).reshape(-1))
    return _concat(chunks, xp=xp)


def unpack(vector, specs, *, xp=np) -> dict:
    """Inverse of :func:`pack`: split a vector back into constrained parameters."""
    out = {}
    i = 0
    for spec in specs:
        chunk = vector[i : i + spec.size]
        if spec.size == 1 and spec.kind != "composition":
            chunk = chunk[0]
        out[spec.name] = spec.from_unconstrained(chunk, xp=xp)
        i += spec.size
    return out


def _concat(chunks, *, xp=np):
    if hasattr(xp, "concatenate"):
        return xp.concatenate(chunks)
    return np.concatenate([np.asarray(c) for c in chunks])
