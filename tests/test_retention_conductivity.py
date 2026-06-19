"""van Genuchten / Mualem laws: values, saturation branch, derivatives."""

import numpy as np
import pytest

from capyllary.backends import diff
from capyllary.core import conductivity as cond
from capyllary.core import retention as ret
from capyllary.validate import gradcheck, oracle

ALPHA, N, TR, TS = 2.0, 1.6, 0.05, 0.40


def test_saturated_branch():
    psi = np.array([0.0, 0.5, 1.0])
    se = ret.vg_effective_saturation(psi, ALPHA, N)
    assert np.allclose(se, 1.0)


def test_se_monotone_and_bounded():
    psi = np.linspace(-5.0, -1e-3, 50)
    se = ret.vg_effective_saturation(psi, ALPHA, N)
    assert np.all((se > 0) & (se <= 1))
    assert np.all(np.diff(se) > 0)  # increases toward saturation


def test_capacity_matches_finite_difference():
    psi = np.linspace(-3.0, -0.05, 40)
    C, C_fd = oracle.capacity_fd_check(psi, ALPHA, N, TR, TS)
    gradcheck.check_close(C, C_fd, rtol=1e-4, atol=1e-8, label="vg capacity vs FD")


def test_capacity_matches_dual():
    psi = np.linspace(-3.0, -0.05, 40)

    def theta(p, *, xp=np):
        return ret.vg_water_content(p, ALPHA, N, TR, TS, xp=xp)

    C_dual = gradcheck.dual_derivative(theta, psi)
    C = ret.vg_capacity(psi, ALPHA, N, TR, TS)
    gradcheck.check_close(C, C_dual, rtol=1e-7, atol=1e-10, label="vg capacity vs dual")


def test_dkr_dse_analytic_vs_dual():
    se = np.linspace(0.05, 0.999, 40)

    def kr(s, *, xp=np):
        return cond.mvg_relative_conductivity(s, N, xp=xp)

    dk_dual = gradcheck.dual_derivative(kr, se)
    dk_analytic = cond.mvg_dkr_dse(se, N)
    gradcheck.check_close(
        dk_analytic, dk_dual, rtol=1e-7, atol=1e-10, label="dkr/dSe analytic vs dual"
    )


def test_kr_bounds():
    se = np.linspace(1e-3, 1.0, 50)
    kr = cond.mvg_relative_conductivity(se, N)
    assert np.all((kr >= 0) & (kr <= 1 + 1e-12))
    assert kr[-1] == pytest.approx(1.0, abs=1e-9)


def test_backend_neutrality_numpy_vs_dual_value():
    # value path through the dual namespace must equal the numpy value.
    psi = np.linspace(-3.0, -0.05, 20)
    se_np = ret.vg_effective_saturation(psi, ALPHA, N)
    se_dual = ret.vg_effective_saturation(diff.constant(psi), ALPHA, N, xp=diff.dual)
    assert np.allclose(se_np, se_dual.value)


# --------------------------------------------------------------------------- #
# Brooks-Corey: pin the published forms (these laws were previously untested)
# --------------------------------------------------------------------------- #
LAM = 0.8  # pore-size distribution index


def test_bc_air_entry_branch():
    # air-entry head psi_b = 1/alpha: fully saturated for |psi| < psi_b, the
    # power law (alpha|psi|)^{-lambda} beyond it.
    psi_b = 1.0 / ALPHA
    psi = np.array([-0.1 * psi_b, -0.5 * psi_b, -psi_b, -2.0 * psi_b, -10.0 * psi_b])
    se = ret.bc_effective_saturation(psi, ALPHA, LAM)
    assert np.allclose(se[:3], 1.0)  # at/above air entry -> saturated
    expected = np.power(ALPHA * np.abs(psi[3:]), -LAM)
    assert np.allclose(se[3:], expected)
    assert np.all((se > 0) & (se <= 1.0))


def test_bc_capacity_matches_dual():
    # analytic Brooks-Corey capacity == d/dpsi of theta(psi) by dual numbers.
    psi = np.linspace(-3.0, -1.0 / ALPHA - 1e-3, 40)  # strictly past air entry

    def theta(p, *, xp=np):
        return ret.bc_water_content(p, ALPHA, LAM, TR, TS, xp=xp)

    C_dual = gradcheck.dual_derivative(theta, psi)
    C = ret.bc_capacity(psi, ALPHA, LAM, TR, TS)
    gradcheck.check_close(C, C_dual, rtol=1e-7, atol=1e-10, label="bc capacity vs dual")


def test_bc_relative_conductivity_mualem_exponent():
    # Pin the Brooks-Corey-Mualem exponent kr = Se^(L + 2 + 2/lambda).  A
    # Burdine mix-up (Se^(3 + 2/lambda)) would silently pass without this.
    se = np.linspace(0.05, 1.0, 30)
    L = 0.5
    kr = cond.bc_relative_conductivity(se, LAM, L=L)
    assert np.allclose(kr, np.power(se, L + 2.0 + 2.0 / LAM))
    assert np.all((kr >= 0) & (kr <= 1.0 + 1e-12))
    assert np.all(np.diff(kr) >= 0)  # monotone increasing toward saturation
    assert kr[-1] == pytest.approx(1.0, abs=1e-12)
