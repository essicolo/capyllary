"""Declarative boundary conditions, keyed by *named* boundaries.

Each condition names a boundary on the domain (``"top"``, ``"toe"``, …) and a
value; :meth:`lower` compiles it against a domain to the adapter-level BC.  Each
carries a class-level ``field`` tag (``"head"`` / ``"displacement"`` /
``"concentration"``) so the model routes it to the right block.

Flow:        :class:`Head`, :class:`Flux`, :class:`Rain`, :class:`Seepage`
Mechanics:   :class:`Fixed`, :class:`Traction`
Transport:   :class:`Concentration`
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Union

import numpy as np

from .regions import Region

__all__ = ["Head", "Flux", "Rain", "Seepage", "Fixed", "Traction", "Concentration"]


@dataclass(frozen=True)
class _BC:
    at: Union[str, Region]              # a named boundary, or a region directly
    field: ClassVar[str] = "head"      # ClassVar -> not a dataclass field

    def where(self, domain):
        # a Region is a domain-independent coordinate predicate; a string names
        # one of the domain's built-in boundaries.
        if isinstance(self.at, Region):
            return self.at
        return domain.where(self.at)


@dataclass(frozen=True)
class Head(_BC):
    """Prescribed pressure head (Dirichlet).  ``value`` may be a callable."""

    value: float = 0.0

    def lower(self, domain):
        from ..adapters.boundary import DirichletBC
        return DirichletBC(self.where(domain), self.value)


@dataclass(frozen=True)
class Flux(_BC):
    """Prescribed *outward* normal Darcy flux (positive drains water out)."""

    value: float = 0.0

    def lower(self, domain):
        from ..adapters.boundary import NeumannBC
        return NeumannBC(self.where(domain), self.value)


@dataclass(frozen=True)
class Rain(_BC):
    """Infiltration / recharge at ``rate`` (positive = water entering)."""

    rate: float = 0.0

    def lower(self, domain):
        from ..adapters.boundary import NeumannBC
        return NeumannBC(self.where(domain), -self.rate)     # inflow = -outward


@dataclass(frozen=True)
class Seepage(_BC):
    """Drainage / seepage face: water leaves only where ``psi > threshold``."""

    threshold: float = 0.0

    def lower(self, domain):
        from ..adapters.boundary import SeepageBC
        return SeepageBC(self.where(domain), threshold=self.threshold)


@dataclass(frozen=True)
class Fixed(_BC):
    """Clamp displacement (all components) on a boundary (mechanics)."""

    field: ClassVar[str] = "displacement"

    def lower(self, domain):
        return self.where(domain)            # solve_biot takes a predicate


@dataclass(frozen=True)
class Traction(_BC):
    """Surface traction vector (mechanics), e.g. ``Traction("top", (0, -1e4))``."""

    value: tuple = (0.0, 0.0)
    field: ClassVar[str] = "displacement"

    def lower(self, domain):
        return (self.where(domain), np.asarray(self.value, dtype=float))


@dataclass(frozen=True)
class Concentration(_BC):
    """Prescribed solute concentration (Dirichlet on the transported species)."""

    value: float = 1.0
    field: ClassVar[str] = "concentration"

    def lower(self, domain):
        from ..adapters.boundary import DirichletBC
        return DirichletBC(self.where(domain), self.value)
