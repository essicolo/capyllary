"""scikit-fem adapter: 1-D Richards Newton driver (skipped without skfem)."""

import numpy as np
import pytest

skfem = pytest.importorskip("skfem")

from capyllary.adapters import skfem as adapter  # noqa: E402


def test_richards_1d_runs_and_is_bounded():
    z, psi = adapter.solve_richards_1d(
        nelems=30, nsteps=10, dt=300.0, psi_top=-0.1, psi_bottom=-2.0, psi_init=-2.0
    )
    assert psi.shape == z.shape
    assert np.all(np.isfinite(psi))
    # Dirichlet conditions honored at the boundaries
    assert np.isclose(psi[np.argmax(z)], -0.1, atol=1e-6)
    assert np.isclose(psi[np.argmin(z)], -2.0, atol=1e-6)
    # head stays close to the imposed range; a small front overshoot is the
    # usual un-stabilized Galerkin artefact, not a blow-up.
    assert psi.min() >= -2.0 - 0.05
    assert psi.max() <= -0.1 + 1e-6


def test_richards_1d_wets_up_toward_top():
    # after infiltration the upper column should be wetter (higher head) than init
    z, psi = adapter.solve_richards_1d(
        nelems=30, nsteps=15, dt=600.0, psi_top=-0.1, psi_bottom=-2.0, psi_init=-2.0
    )
    top_half = psi[z > 0.5 * z.max()]
    assert top_half.mean() > -2.0
