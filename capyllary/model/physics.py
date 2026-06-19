"""Declarative physics — which equations are live, composed with ``+``.

``Richards()`` is unsaturated flow; ``+ Poromechanics(...)`` adds Biot mechanics;
``+ Transport(...)`` adds a solute species advected by the flow.  Composition
returns a :class:`Coupled` bundle the model lowers to the right assembly
(``solve_richards`` for flow alone, ``solve_biot`` when mechanics or transport
are present).
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["Richards", "Poromechanics", "Transport", "Coupled"]


class Physics:
    """Base; supports ``+`` to compose into a :class:`Coupled` bundle."""

    def _parts(self):
        return (self,)

    def __add__(self, other):
        return Coupled(tuple(self._parts()) + tuple(other._parts()))

    def find(self, cls):
        """Return the first part that is an instance of ``cls``, or ``None``."""
        for p in self._parts():
            if isinstance(p, cls):
                return p
        return None


@dataclass(frozen=True)
class Richards(Physics):
    """Unsaturated (Richards) flow.  ``gravity`` overrides the domain's up-axis."""

    gravity: object = None        # None -> use domain.up_axis; else axis index/vector


@dataclass(frozen=True)
class Poromechanics(Physics):
    """Linear Biot poromechanics (vector displacement, Bishop effective stress)."""

    young: float = 1e7
    poisson: float = 0.3
    biot: float = 1.0
    n0: float = 0.4
    rho_g: float = 9810.0
    perm_feedback: bool = True


@dataclass(frozen=True)
class Transport(Physics):
    """Advection-dispersion of a solute species on the flow velocity."""

    alpha_L: float = 0.05
    alpha_T: float = 0.005
    D_m: float = 1e-9
    tortuosity: float = 1.0


@dataclass(frozen=True)
class Coupled(Physics):
    """A composed bundle of physics parts (result of ``+``)."""

    parts: tuple

    def _parts(self):
        return self.parts
