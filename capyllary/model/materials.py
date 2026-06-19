"""Declarative soil materials — the data half of the model spec.

A :class:`Soil` is an immutable description of a hydraulic material (a retention
law + a conductivity law + their parameters).  It carries **no solver state**;
:meth:`Soil.lower` compiles it to the differentiable adapter model
(:class:`capyllary.adapters.skfem.RichardsModel` and friends), so the pure core
stays the substrate.

sklearn-style introspection (:meth:`get_params` / :meth:`set_params`) exposes a
flat parameter dict — the hook the inverse problem calibrates through.

Use the explicit classes::

    VanGenuchten(alpha=2.0, n=1.6, Ks=1e-5, theta_r=0.05, theta_s=0.40)
    Gardner(a=2.0, Ks=1e-5, theta_r=0.05, theta_s=0.40)
    BrooksCorey(alpha=2.0, lam=0.5, Ks=1e-5, theta_r=0.05, theta_s=0.40)
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

import numpy as np

__all__ = ["Soil", "VanGenuchten", "Gardner", "BrooksCorey",
           "lower_field", "material_field"]


@dataclass(frozen=True)
class Soil:
    """Base soil spec.  Subclasses add the law-specific parameters."""

    Ks: float
    theta_r: float
    theta_s: float
    name: str | None = None

    # -- sklearn-style introspection ------------------------------------- #
    def get_params(self) -> dict:
        """Flat dict of this soil's numeric parameters (excludes ``name``)."""
        return {f.name: getattr(self, f.name)
                for f in fields(self) if f.name != "name"}

    def set_params(self, **changes) -> "Soil":
        """Return a new soil with parameters replaced (immutable update)."""
        return replace(self, **changes)

    def param_names(self):
        return [f.name for f in fields(self) if f.name != "name"]

    # -- lowering to the differentiable adapter -------------------------- #
    def lower(self, *, gravity_dir=0):
        """Compile this homogeneous soil to an adapter flow model."""
        return lower_field(type(self), self.get_params(), gravity_dir)


@dataclass(frozen=True)
class VanGenuchten(Soil):
    """van Genuchten retention with Mualem conductivity (the default soil)."""

    alpha: float = 2.0
    n: float = 1.5
    L: float = 0.5


@dataclass(frozen=True)
class Gardner(Soil):
    """Gardner exponential model ``K = Ks e^{a psi}`` (analytic Kisch profile)."""

    a: float = 2.0


@dataclass(frozen=True)
class BrooksCorey(Soil):
    """Brooks-Corey retention with the Brooks-Corey-Mualem conductivity."""

    alpha: float = 2.0
    lam: float = 0.5
    L: float = 0.5


def lower_field(family, params, gravity_dir):
    """Build the adapter flow model for a soil *family* from a parameter dict.

    ``params`` values may be scalars (homogeneous) or per-element ``(ne, 1)``
    arrays (heterogeneous / layered) — the core broadcasts either.
    """
    from ..adapters.skfem import BrooksCoreyModel, GardnerModel, RichardsModel

    p = params
    if family is VanGenuchten:
        return RichardsModel(p["alpha"], p["n"], p["Ks"], p["theta_r"],
                             p["theta_s"], L=p["L"], gravity_dir=gravity_dir)
    if family is Gardner:
        return GardnerModel(p["a"], p["Ks"], p["theta_r"], p["theta_s"],
                            gravity_dir=gravity_dir)
    if family is BrooksCorey:
        return BrooksCoreyModel(p["alpha"], p["lam"], p["Ks"], p["theta_r"],
                                p["theta_s"], L=p["L"], gravity_dir=gravity_dir)
    raise TypeError(f"unknown soil family: {family!r}")


def material_field(soils: dict, material_of_element):
    """Per-element parameter arrays for a layered domain.

    ``soils`` maps material label -> :class:`Soil` (all the same family).
    Returns ``(params, family)`` where ``params`` holds ``(ne, 1)`` arrays.
    """
    labels = list(soils)
    family = type(soils[labels[0]])
    if any(type(soils[k]) is not family for k in labels):
        raise TypeError("a layered domain needs all layers in the same soil "
                        "family (e.g. all VanGenuchten)")
    keys = soils[labels[0]].param_names()
    idx = {lab: i for i, lab in enumerate(labels)}
    rows = np.array([idx[m] for m in material_of_element])
    ne = len(material_of_element)
    params = {}
    for key in keys:
        table = np.array([getattr(soils[lab], key) for lab in labels], dtype=float)
        params[key] = table[rows].reshape(ne, 1)
    return params, family
