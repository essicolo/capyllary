"""Mechanics, transport and pedotransfer closures."""

import numpy as np

from capyllary.backends import diff
from capyllary.core import mechanics as mech
from capyllary.core import pedotransfer as pedo
from capyllary.core import transport as tr


def test_pore_simplex_closed():
    n = np.array([0.4, 0.35])
    theta = np.array([0.2, 0.3])
    x = mech.pore_simplex(n, theta)
    assert x.shape == (2, 3)
    assert np.allclose(x.sum(axis=-1), 1.0)
    assert np.all(x > 0)


def test_porosity_from_strain_small_strain_limit():
    n0 = 0.4
    eps = 1e-6
    n = mech.porosity_from_strain(n0, eps)
    approx = n0 + (1 - n0) * eps
    assert np.isclose(n, approx, rtol=1e-4)


def test_kozeny_carman_identity_at_reference():
    assert np.isclose(mech.kozeny_carman(1e-12, 0.4, 0.4), 1e-12)


def test_effective_stress_chi_default_is_se():
    sigma, ua, uw, se = 100.0, 0.0, -50.0, 0.7
    sp = mech.effective_stress_scalar(sigma, ua, uw, se)
    assert np.isclose(sp, (sigma - ua) + se * (ua - uw))


def test_dispersion_tensor_symmetry_and_shape():
    v = np.array([[1.0, 0.0], [0.3, 0.4]])
    D = tr.dispersion_tensor(v, alpha_L=0.1, alpha_T=0.01, D_m=1e-9)
    assert D.shape == (2, 2, 2)
    assert np.allclose(D, np.swapaxes(D, -1, -2))  # symmetric
    # longitudinal > transverse along flow for first (axis-aligned) sample
    assert D[0, 0, 0] > D[0, 1, 1]


def test_dispersion_finite_at_zero_velocity():
    v = np.zeros((1, 2))
    D = tr.dispersion_tensor(v, alpha_L=0.1, alpha_T=0.01, D_m=1e-9)
    assert np.all(np.isfinite(D))


def test_pedotransfer_positivity_and_differentiable():
    texture = tr.close_species(np.array([0.5, 0.3, 0.2]))
    alpha, n, ks = pedo.texture_to_vg(texture)
    assert alpha > 0 and ks > 0 and n > 1

    # differentiable through the ilr chain (dual seeding of sand fraction)
    d = np.array([1.0, 0.0, 0.0])
    tex_dual = diff.Dual(texture, d)
    a_d, n_d, ks_d = pedo.texture_to_vg(tex_dual, xp=diff.dual)
    assert np.isfinite(a_d.deriv) and np.isfinite(n_d.deriv)
