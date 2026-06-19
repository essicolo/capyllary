"""Analytic oracles: Gardner steady head profile."""

import numpy as np

from capyllary.validate import oracle


def test_gardner_steady_head_satisfies_darcy():
    a, k_s, q = 1.0, 1e-5, -2e-6  # downward flux (negative, q upward-positive)
    z = np.linspace(0.0, 1.0, 50)
    psi = oracle.gardner_steady_head(z, q=q, k_s=k_s, a=a, psi_bottom=-2.0)

    # reconstruct Darcy flux q = -K (dpsi/dz + 1); should be constant == q
    dpsi = np.gradient(psi, z)
    K = oracle.gardner_conductivity(psi, k_s, a)
    q_num = -K * (dpsi + 1.0)
    # interior points (avoid one-sided gradient edge error)
    assert np.allclose(q_num[2:-2], q, rtol=5e-2)


def test_gardner_bottom_boundary():
    psi = oracle.gardner_steady_head(
        np.array([0.0]), q=-2e-6, k_s=1e-5, a=1.0, psi_bottom=-2.0
    )
    assert np.isclose(psi[0], -2.0)
