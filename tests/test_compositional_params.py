"""ilr/clr round-trips, jacobians, and parameter (un)constraining."""

import numpy as np

from capyllary.backends import diff
from capyllary.core import compositional as comp
from capyllary.core import params


def test_sbp_basis_orthonormal_and_zero_sum():
    for D in (2, 3, 5):
        psi = comp.sbp_basis(D=D)
        assert psi.shape == (D - 1, D)
        # rows sum to zero (clr contrast)
        assert np.allclose(psi.sum(axis=1), 0.0, atol=1e-12)
        # orthonormal rows
        assert np.allclose(psi @ psi.T, np.eye(D - 1), atol=1e-12)


def test_ilr_roundtrip():
    rng = np.random.default_rng(0)
    x = comp.closure(rng.uniform(0.1, 1.0, size=(7, 3)))
    psi = comp.sbp_basis(D=3)
    z = comp.ilr(x, psi)
    x_back = comp.ilr_inv(z, psi)
    assert np.allclose(x, x_back, atol=1e-12)


def test_ilr_jacobian_matches_dual():
    rng = np.random.default_rng(1)
    x = comp.closure(rng.uniform(0.1, 1.0, size=3))
    psi = comp.sbp_basis(D=3)
    J = comp.ilr_jacobian(x, psi)  # (2, 3)

    # forward-mode column-by-column via dual seeding of each x_j
    Jdual = np.zeros((2, 3))
    for j in range(3):
        d = np.zeros(3)
        d[j] = 1.0
        xj = diff.Dual(x, d)
        z = comp.ilr(xj, psi, xp=diff.dual)
        Jdual[:, j] = z.deriv
    assert np.allclose(J, Jdual, atol=1e-10)


def test_param_roundtrips():
    # positive
    p = np.array([1e-5, 2.0, 0.3])
    assert np.allclose(
        params.log_from_unconstrained(params.log_to_unconstrained(p)), p
    )
    # shifted positive (vG n > 1)
    n = np.array([1.2, 1.6, 3.0])
    u = params.shifted_log_to_unconstrained(n, shift=1.0)
    assert np.allclose(params.shifted_log_from_unconstrained(u, shift=1.0), n)
    assert np.all(params.shifted_log_from_unconstrained(u, shift=1.0) > 1.0)
    # bounded theta in [theta_r, theta_s]
    th = np.array([0.1, 0.25, 0.39])
    ub = params.logit_to_unconstrained(th, lo=0.05, hi=0.40)
    assert np.allclose(params.logit_from_unconstrained(ub, lo=0.05, hi=0.40), th)


def test_pack_unpack_roundtrip():
    psi = comp.sbp_basis(D=3)
    specs = [
        params.ParamSpec("alpha", "positive", size=1),
        params.ParamSpec("n", "shifted_positive", size=1, shift=1.0),
        params.ParamSpec("texture", "composition", size=2, psi=psi),
    ]
    p = {
        "alpha": 2.0,
        "n": 1.6,
        "texture": comp.closure(np.array([0.5, 0.3, 0.2])),
    }
    vec = params.pack(p, specs)
    assert vec.shape == (4,)
    back = params.unpack(vec, specs)
    assert np.isclose(back["alpha"], p["alpha"])
    assert np.isclose(back["n"], p["n"])
    assert np.allclose(back["texture"], p["texture"], atol=1e-12)
