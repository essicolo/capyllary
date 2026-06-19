"""Backend layer: array-namespace dispatch and the external differentiation engine.

``array_api`` resolves the ``xp`` namespace (numpy, the single backend).
``diff`` provides the pure-numpy dual-number forward-mode AD engine.  Importing
this package pulls in no solver and nothing beyond numpy.
"""

from __future__ import annotations

from . import array_api, diff

__all__ = ["array_api", "diff"]
