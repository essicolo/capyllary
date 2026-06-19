"""Declarative, scikit-learn-style modelling API for capyllary.

A thin, immutable facade over the pure core + adapters: spec objects
(materials, domains, physics, boundary conditions) compose into a
:class:`~capyllary.model.model.Model` estimator whose ``.solve()`` returns a
:class:`~capyllary.model.model.Solution`.  :class:`~capyllary.model.inverse.Inversion`
calibrates materials through the PDE adjoint.

Example::

    from capyllary.model import *

    soil = VanGenuchten(alpha=2.0, n=1.6, Ks=1e-5, theta_r=0.05, theta_s=0.40)
    m = Model(domain=Column(height=1.0, nz=120), material=soil,
              physics=Richards(),
              bcs=[Head("bottom", 0.0), Rain("top", 5e-7)])
    sol = m.solve(steady=True)
    sol.plot("saturation")
"""

from __future__ import annotations

from .bcs import (
    Concentration,
    Fixed,
    Flux,
    Head,
    Rain,
    Seepage,
    Traction,
)
from .domains import Column, Domain, LayeredSection, Rectangle
from .inverse import Inversion
from .materials import BrooksCorey, Gardner, Soil, VanGenuchten
from .model import Model, Solution
from .physics import Coupled, Poromechanics, Richards, Transport
from .picker import boundary_figure, selection_region
from .regions import Box, Everywhere, Near, Nowhere, Region, Segment, X, Y, Z
from .sketch import Sketch, SketchDomain
from .stratigraphy import CrossSection, StratDomain, profile
from .viz import plot_domain

__all__ = [
    # materials
    "Soil", "VanGenuchten", "Gardner", "BrooksCorey",
    # domains
    "Domain", "Column", "Rectangle", "LayeredSection", "Sketch", "SketchDomain",
    "CrossSection", "StratDomain", "profile",
    # regions (boundary-selection algebra)
    "Region", "X", "Y", "Z", "Near", "Box", "Segment", "Everywhere", "Nowhere",
    # physics
    "Richards", "Poromechanics", "Transport", "Coupled",
    # boundary conditions
    "Head", "Flux", "Rain", "Seepage", "Fixed", "Traction", "Concentration",
    # model + inverse
    "Model", "Solution", "Inversion",
    # visualisation + interactive picking
    "plot_domain", "selection_region", "boundary_figure",
]
