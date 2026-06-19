"""Boundary-condition API: Dirichlet (time-dependent), Neumann flux, seepage."""

import numpy as np
import pytest

skfem = pytest.importorskip("skfem")

from capyllary.adapters import skfem as A  # noqa: E402
from capyllary.adapters.boundary import DirichletBC, NeumannBC, SeepageBC  # noqa: E402
from capyllary.core import retention as ret  # noqa: E402

FLOW = dict(alpha=2.0, n=1.6, k_s=1e-5, theta_r=0.05, theta_s=0.40)


def _column(nelems=20, length=1.0):
    return A.make_line_basis(length, nelems)


def _stored_water(basis, psi, model):
    """Total water volume per unit area, int theta dz, via the FE mass vector."""
    from skfem import LinearForm

    @LinearForm
    def mass(v, w):
        return np.asarray(w["theta"]) * v

    theta = model.theta(np.asarray(basis.interpolate(psi)))
    return float(mass.assemble(basis, theta=theta).sum())


def test_neumann_flux_mass_balance():
    # Closed (no-flow) base + prescribed infiltration flux at the top.
    # outward-normal convention: inflow => negative flux at the top.
    basis, z = _column(nelems=20)
    model = A.RichardsModel(**FLOW)
    q_in = 2e-7  # m/s infiltration rate
    length = z.max()
    bcs = [NeumannBC(lambda x: np.isclose(x[0], length), flux=-q_in)]
    # base is left natural (no-flow) -> only the top exchanges water

    dt, nsteps = 600.0, 10
    hist = A.solve_richards(
        basis, model, bcs, ic=-1.0, dt=dt, nsteps=nsteps, return_history=True
    )
    s0 = _stored_water(basis, hist[0], model)
    s1 = _stored_water(basis, hist[-1], model)

    added = q_in * dt * nsteps  # 1-D column, unit cross-section
    assert (s1 - s0) == pytest.approx(added, rel=1e-3)


def test_seepage_face_drains_only_positive_pressure():
    # A saturated column (positive heads) with a seepage face at the base and a
    # no-flow top drains by gravity until the base pressure is <= 0.
    basis, z = _column(nelems=20)
    model = A.RichardsModel(**FLOW)
    length = z.max()
    bcs = [SeepageBC(lambda x: np.isclose(x[0], 0.0), threshold=0.0)]

    # initial hydrostatic positive pressure (water table above the column top)
    psi0 = 0.5 - z  # ranges +0.5 (base) .. -0.5 (top)
    hist = A.solve_richards(
        basis, model, bcs, ic=psi0, dt=600.0, nsteps=30, return_history=True
    )
    base = np.argmin(z)
    # the seepage face never holds tension-side water in: psi_base <= threshold(+eps)
    assert hist[-1][base] <= 1e-8
    # and it actually drained (stored water decreased)
    assert _stored_water(basis, hist[-1], model) < _stored_water(basis, hist[0], model)


def test_seepage_no_flow_when_unsaturated():
    # If the face is already in tension everywhere, seepage must behave as
    # no-flow (no spurious drainage / inflow).
    basis, z = _column(nelems=15)
    model = A.RichardsModel(**FLOW)
    bcs = [SeepageBC(lambda x: np.isclose(x[0], 0.0), threshold=0.0)]
    psi0 = -0.5 * np.ones(basis.N)
    hist = A.solve_richards(
        basis, model, bcs, ic=psi0, dt=600.0, nsteps=5, return_history=True
    )
    base = np.argmin(z)
    assert hist[-1][base] <= 0.0  # stays in tension, never pinned positive


def test_time_dependent_dirichlet():
    # A ramped top head: psi_top(t) rises linearly; final state must reflect the
    # last imposed value exactly.
    basis, z = _column(nelems=20)
    model = A.RichardsModel(**FLOW)
    length = z.max()
    dt, nsteps = 300.0, 8
    t_end = dt * nsteps

    def ramp(x, t):
        return -1.0 + 0.9 * (t / t_end)  # -1.0 -> -0.1

    bcs = [
        DirichletBC(lambda x: np.isclose(x[0], length), value=ramp),
        DirichletBC(lambda x: np.isclose(x[0], 0.0), value=-1.0),
    ]
    psi = A.solve_richards(basis, model, bcs, ic=-1.0, dt=dt, nsteps=nsteps)
    top = np.argmax(z)
    assert psi[top] == pytest.approx(ramp(None, t_end), abs=1e-9)
    assert psi[np.argmin(z)] == pytest.approx(-1.0, abs=1e-9)
