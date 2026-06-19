"""Pure constitutive laws — numpy-Array-API only, no solver, no AD import.

Every public function accepts a keyword-only ``xp`` (default :data:`numpy`) and
is free of in-place ops, data-dependent Python branches and bound truncation.
"""

from __future__ import annotations

from . import (
    compositional,
    conductivity,
    mechanics,
    params,
    pedotransfer,
    retention,
    transport,
)

__all__ = [
    "compositional",
    "conductivity",
    "mechanics",
    "params",
    "pedotransfer",
    "retention",
    "transport",
]
