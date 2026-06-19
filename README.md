# capyllary

**Pure, backend-neutral, differentiable constitutive laws** for coupled
unsaturated hydromechanics and compositional contaminant transport — built for
adjoint-based *inverse* problems (calibrating hydraulic / textural properties).

The library provides only the **physics laws** (retention, conductivity,
effective stress, dispersion) in a form that is:

1. **pure** — stateless functions, no side effects, no solver knowledge;
2. **single-backend (numpy)** — one code path, runs anywhere numpy runs,
   including the browser (Pyodide / marimo-WASM);
3. **compositional** — pore state, texture and species are simplexes carried in
   **isometric log-ratio (ilr)** coordinates;
4. **traceable** — differentiable end-to-end by AD *or* dual numbers, with no
   branch or truncation that kills the gradient.

A separate adapter (`capyllary.adapters.skfem`) marshals these laws to
quadrature points and assembles the coupled system.

## Declarative API (scikit-learn style)

A thin, immutable facade (`capyllary.model`) composes **materials × domain ×
physics × boundary conditions** into a `Model` estimator that lowers to the pure
differentiable core. `.solve()` is the fit; `Inversion` calibrates through the
PDE adjoint.

```python
from capyllary.model import *

soil = VanGenuchten(alpha=2.0, n=1.6, Ks=1e-5, theta_r=0.05, theta_s=0.40)
model = Model(domain=Column(height=1.0, nz=120), material=soil,
              physics=Richards(),
              bcs=[Head("bottom", 0.0), Rain("top", rate=5e-7)])
sol = model.solve(steady=True)
sol.plot("saturation")

# layered domains by chaining; heterogeneity is automatic
cover = (LayeredSection(length=20, H=8, slope=1.0).body(loam)
         .cover(sand, 0.5).cover(silt, 0.8))

# arbitrary 2-D geometry, code-first: name corner points + edges, mesh in-browser
plot = (Sketch(up=1).point("A", 0, 0).point("B", 20, 0)
        .point("C", 20, 5).point("D", 0, 8)
        .edge("bed", "A", "B").edge("toe", "B", "C")
        .edge("slope", "C", "D").edge("crest", "D", "A")
        .mesh(h=0.5))                      # Qhull Delaunay + scikit-fem refine
# BCs attach to named edges by geometry, so they survive any remesh/refinement:
#   bcs=[Head("bed", -1.0), Rain("slope", 5e-7), Seepage("toe")]

# boundaries compose with a region algebra (& | ~) — no domain subclass needed
from capyllary.model import X, Y, Near
Rain(X(0.0) & Y.between(2, 5), 5e-7)     # infiltrate a sub-segment of one wall
Seepage(~X(0.0))                          # drainage on all walls but the left

# physics compose with +
coupled = Richards() + Poromechanics(young=1e7, biot=1.0) + Transport(alpha_L=0.03)

# calibration is an estimator — adjoint gradient, log-space L-BFGS
inv = Inversion(model, unknowns=["alpha", "n"], observe=idx, data=obs).fit()
inv.soil_, inv.params_, inv.loss_
```

`get_params`/`set_params` expose the material parameters as a flat dict; the
inverse problem steps in unconstrained (`log`) space so positivity holds by
construction. The facade builds the same `core` functions + `adapters` you can
still call directly — purity, backend-neutrality and differentiability are
untouched.

## Install (uv)

```bash
uv sync --extra dev                 # core + pytest + scikit-fem
```

Core depends only on **numpy + scipy** (importable under Pyodide).
`scikit-fem` is an optional extra (pure Python, also Pyodide-compatible),
imported lazily and never by the core. There is **no jax** and no second
backend — one numpy code path runs everywhere, including the browser.

## Layout

```
capyllary/
├── core/            # PURE — numpy-API only, no solver/AD import
│   ├── retention.py        # van Genuchten / Brooks-Corey: Se, theta, C
│   ├── conductivity.py     # Mualem-van Genuchten kr
│   ├── pedotransfer.py     # texture(ilr) -> (alpha, n, Ks)
│   ├── mechanics.py        # Bishop effective stress, Biot, n(eps_v), k(n)
│   ├── transport.py        # dispersion tensor, species simplex
│   ├── compositional.py    # ilr / clr / closure + jacobians (SBP basis)
│   └── params.py           # params <-> unconstrained (log / ilr / logit)
├── backends/
│   ├── array_api.py        # xp dispatch (numpy) — the autodiff seam
│   └── diff.py             # dual-number forward-mode AD (pure numpy)
├── adapters/
│   ├── skfem.py            # quadrature -> forms; transient + steady Richards Newton
│   ├── boundary.py         # Dirichlet / Neumann / seepage-face BC API
│   ├── adjoint.py          # PDE-level implicit-function (adjoint), steady + transient
│   ├── coupled.py          # 1-D flow⊕mechanics⊕transport demo (scalar mechanics)
│   └── poromechanics.py    # dimension-generic Biot flow⊕mechanics (d ∈ {1,2,3})
├── model/             # DECLARATIVE facade (sklearn-style) over core + adapters
│   ├── materials.py        # VanGenuchten / Gardner / BrooksCorey soils
│   ├── domains.py          # Column / Rectangle / LayeredSection (mesh + materials)
│   ├── regions.py          # boundary-selection algebra (X/Y/Near/Box/Segment, & | ~)
│   ├── sketch.py           # Sketch: code-first 2-D geometry + named-edge tags
│   ├── stratigraphy.py     # CrossSection: arbitrary topography over layered deposits
│   ├── physics.py          # Richards / Poromechanics / Transport (compose with +)
│   ├── bcs.py              # Head / Flux / Rain / Seepage / Fixed / Traction / Concentration
│   ├── model.py            # Model estimator (.solve, get/set_params) + Solution
│   ├── inverse.py          # Inversion: adjoint + L-BFGS calibration
│   ├── viz.py              # plot_domain (matplotlib, lazy)
│   └── picker.py           # boundary box-select -> region expression (plotly, lazy)
├── stability/          # slope stability — critical slip surface (general, optimised)
│   ├── strength.py         # Mohr-Coulomb drained strength
│   ├── surface.py          # SlipSurface (general/non-circular) + builders
│   ├── slices.py           # Janbu's simplified method of slices (limit equilibrium)
│   ├── search.py           # critical-surface search (differential_evolution)
│   └── fem.py              # FE stress-based FS (elastic self-weight) — the cross-check
└── validate/
    ├── gradcheck.py        # dual vs analytic vs FD
    └── oracle.py           # Gardner analytic steady head, capacity checks
```

**Dependency rule:** `core` knows only `backends.array_api`. `adapters` and
`validate` depend on `core`. `model` is a thin facade on top — it lowers to
`adapters` and never the reverse. `stability` consumes a flow `Solution` and the
mesh; it is an application layer, not part of the core contract.

## Array-API contract (the `xp` seam)

Every core function takes a keyword-only `xp` (default `numpy`):

```python
import numpy as np
from capyllary.core import retention

Se = retention.vg_effective_saturation(psi, alpha, n, xp=np)
```

`xp` is **not** a multi-backend switch — there is one backend, numpy. It is the
in-process **autodiff hook**: pass the default `numpy` to evaluate, or the
dual-number namespace to differentiate. Both are pure numpy and run in the
browser.

- branches via `xp.where` (never a Python `if` on array values);
- bounds by parametrisation (`params.py`), never by `clip`;
- differentiation is *external* and compiler-free — seed a dual number:

```python
from capyllary.backends import diff
from capyllary.core import retention

# dC/dpsi without a compiler, via forward-mode dual numbers:
theta = lambda p, *, xp: retention.vg_water_content(p, 2.0, 1.6, 0.05, 0.40, xp=xp)
value, dtheta_dpsi = diff.derivative(theta, psi)   # == capacity C(psi)
```

## Compositional contract (ilr)

| Simplex | Parts | ilr dim |
|---|---|---|
| Pore phase | solid (1−φ), water (θ), air (φ−θ) | 2 |
| Texture | sand, silt, clay | 2 |
| Species | contaminant phases / solutes | D−1 |

The contrast matrix comes from an explicit, documented **sequential binary
partition** (`compositional.default_sbp`). An adjoint gradient in ilr space *is*
the Aitchison gradient — the right geometry for compositional inference, for
free.

## Transient flow + boundary conditions

`solve_richards(basis, model, bcs, ic=…, dt=…, nsteps=…)` runs a fully-implicit
(backward-Euler + Newton) transient solve under a flexible BC list. BC data may
be time-dependent (a scalar, a callable `t`, or a callable `(x, t)`):

```python
from capyllary.adapters import skfem
from capyllary.adapters.boundary import DirichletBC, NeumannBC, SeepageBC

bcs = [
    DirichletBC(lambda x: np.isclose(x[0], L), value=lambda x, t: -1.0 + r*t),  # ramped head
    NeumannBC(lambda x: np.isclose(x[0], L), flux=-q_in),   # prescribed flux (see sign)
    SeepageBC(lambda x: np.isclose(x[0], 0.0), threshold=0.0),  # drainage face
]
psi = skfem.solve_richards(basis, model, bcs, ic=-1.0, dt=600.0, nsteps=50)
```

- **`DirichletBC`** — prescribed head `ψ = ψ_D`.
- **`NeumannBC`** — prescribed *outward* normal Darcy flux `q_n = q·n` (positive
  drains water out; **use a negative value for infiltration**). Enters as the
  natural term `∫_Γ q_n v ds`. Validated by a mass-balance test.
- **`SeepageBC`** — a *drainage / seepage face*: water may cross **only where the
  pressure is positive** (`ψ > threshold`). There the node drains as
  `ψ = threshold` (outflow only); where `ψ ≤ threshold` it is no-flow. The
  unilateral switch is resolved by an active-set iteration each step
  (activate on tension-free pressure, deactivate when the reaction would pull
  water *in*).

`solve_richards_1d(...)` is a thin convenience wrapper (two Dirichlet ends).

## Inverse problem: PDE-level adjoint

The adjoint is registered at the *solve* level (in the adapter, never the core,
spec §6). For a converged discrete system `F(u, m) = 0` and objective `J(u, m)`:

```
dJ/dm = ∂J/∂m − λᵀ ∂F/∂m,      (∂F/∂u)ᵀ λ = ∂J/∂u
```

one transposed-tangent solve, **without unrolling Newton or the time steps**.
The tangent `∂F/∂u` is the Newton matrix the forward model already assembles;
`∂F/∂m` reuses the core's *local* sensitivities (forward-mode AD through the
constitutive laws). Dirichlet dofs are removed (`du/dm = 0` there).

```python
from capyllary.adapters import skfem, adjoint

psi = skfem.solve_richards_steady(basis, model, dirichlet, psi_init=psi0)
grads, _ = adjoint.steady_parameter_gradient(
    basis, model, psi, dirichlet, dJ_du=psi - psi_target, params=["alpha", "n"]
)
```

For **transient** problems, `transient_parameter_gradient(...)` runs the
time-reversed adjoint recursion over the backward-Euler steps — one
transposed-tangent solve per step, no Newton/time unrolling, carrying
information backward through the capacity-weighted storage coupling
`∂F_{k+1}/∂ψ_k = −(1/Δt) M[C(ψ_k)]`. It reduces exactly to the steady rule for
one step.

Both adjoint gradients are checked against a finite difference of the full
nonlinear solve (`tests/test_adjoint.py`, `tests/test_adjoint_transient.py` —
the SimPEG-discipline check, spec §9).

## Coupled block assembly

`adapters/coupled.py` assembles a single monolithic residual over
`U = [ψ, u, c]` and drives it with Newton:

- **mechanics ← flow**: Bishop pore pressure `χ(Se)·ρg·(−ψ)` forces the skeleton;
- **flow ← mechanics**: porosity `n(εv)` + Kozeny-Carman feed back into `K_eff`;
- **transport ← flow**: Darcy/seepage velocity and dispersion from the flow.

With `biot=0` and the permeability feedback off, the flow block reproduces the
standalone Richards solver exactly — the consistency anchor in
`tests/test_coupled.py`. (Transport advection is intentionally un-stabilized
here; SUPG/upwind lives in a neighbouring module, spec §5/§10.)

## Dimensionality: 1-D / 2-D / 3-D

The core laws are pointwise or already tensor-valued (the dispersion tensor is
built from `v.shape[-1]`), and the flow solver, BC handling and adjoint are
written against a generic scikit-fem `basis` — so they run unchanged on a 1-D
column, a 2-D section or a 3-D block. The only orientation-specific input is the
gravity (elevation) direction:

```python
model = skfem.RichardsModel(..., gravity_dir=1)   # axis index, or a unit vector
```

`adapters/poromechanics.py` carries this through to the **coupled Biot system**
with a **vector displacement** and the **strain tensor** — the same weak form
for every dimension (only the component count changes):

```python
from capyllary.adapters import poromechanics as pm
from skfem import MeshTri   # or MeshLine / MeshTet

pbasis, ubasis = pm.biot_bases(MeshTri().refined(3))   # matched head + vector-u bases
model = pm.BiotModel(young=1e7, poisson=0.25, biot=1.0, gravity_dir=1)
psi, u = pm.solve_biot(pbasis, ubasis, model, flow_bcs=bcs, u_fixed=base, ic=-1.0,
                       dt=600.0, nsteps=5)
```

Coupling: mechanics ← flow (Bishop pore pressure `χ(Se)·ρg·ψ`), flow ←
mechanics (porosity `n(εv)` + Kozeny-Carman, `εv = ∇·u`), and optionally
transport ← flow. The dimension-dependent rewrite was *only* the mechanics block
(scalar → tensor); everything else was already dimension-generic.

**Analytic block Jacobian.** The coupled Newton tangent is assembled as a 2×2
block system (spec §7) — flow tangent `J_pp`, elasticity stiffness `J_uu`, and
the two coupling sensitivities `J_pu = ∂R_flow/∂u`, `J_up = ∂R_mech/∂ψ` as
*mixed* forms between the head and displacement bases. The local material
derivatives (`dK_eff/dψ`, `dK_eff/dεv`, `dp_eff/dψ`) come from the core by
forward-mode AD. It's verified block-by-block against a finite-difference
tangent (`jacobian="fd"` is kept for that), and is ~7× faster than the FD path.

Coupling is the full (symmetric) Biot: mechanics feels the pore pressure
(`b·p_eff·∇·v`) and flow feels the skeleton volume change
(`b·∂εv/∂t`). A surface load enters via `u_traction=[(where, t_vector)]`.

**Stable elements.** `biot_bases(mesh, stable=True)` gives **Taylor-Hood**
(P2 displacement / P1 head), inf-sup (LBB) stable in the undrained/incompressible
limit; `stable=False` (default) is equal-order P1-P1. The mixed-order
off-diagonal blocks assemble through the same analytic machinery. A test
demonstrates the instability directly: under an undrained surface-load step
(nondimensional units, so conditioning is *not* the issue) P1-P1 pressure blows
up to a ~10⁴× spurious checkerboard while Taylor-Hood stays physical and smooth.

**3-D scaling.** `linear_solver="iterative"` swaps the direct sparse solve for
**ILU-preconditioned GMRES** on the block-assembled tangent, with symmetric
diagonal (Jacobi) equilibration first — the flow (`K∼1e-5`) and mechanics
(`E∼1e7`) blocks differ by ~12 orders, which would otherwise make ILU underflow.
Verified to match the direct solve in 2-D, 3-D and with Taylor-Hood. (A pure
block-triangular preconditioner is *not* enough once the Biot coupling is
two-way — it leaves an uncaptured Schur term; AMG / approximate-Schur is the next
refinement for very large 3-D.)

The coupled Newton has an optional residual-backtracking line search
(`damping=True`, default) for robustness; `damping=False` gives pure Newton.

**Transport.** Pass `transport=TransportParams(...)` and `c_bcs=[...]` to add a
species advection-dispersion field. The flow→transport coupling is *one-way*
(spec §7), so it's exact: flow+mechanics solve monolithically, then one linear
dispersion solve per step on the converged seepage velocity (built with the core
dispersion tensor). A test confirms flow is bit-identical with/without transport.

## Single-backend contract

| | Everywhere (server *and* browser / marimo-WASM) |
|---|---|
| Core under | `numpy` |
| Differentiation | dual-number forward mode + PDE-level adjoint |
| FEM | scikit-fem (pure Python) |

One numpy code path, one differentiation engine, one adapter interface — the
same stack runs on a server and in the browser with no backend switch. Every
dependency (numpy, scipy, scikit-fem) is Pyodide-compatible.

## Examples

Runnable **marimo notebooks** in [examples/](examples/) — plain `.py`, reactive,
and browser/WASM-ready (install with `uv sync --extra examples`, then
`uv run marimo edit examples/01_flow_1d.py`):

All notebooks use the declarative `capyllary.model` API.

| Notebook | Covers |
|---|---|
| `01_flow_1d.py` | 1-D steady percolation — Kisch (1959) theory (`psi_K` asymptote), numerical vs analytical |
| `02_flow_2d.py` | 2-D steady capillary-barrier cover (silt/sand/loam) via chained `LayeredSection` |
| `03_slope_stability_2d.py` | loam cut slope: flow → pore pressures → method-of-slices critical slip surface |
| `04_solute_transport_2d.py` | contaminant plume advected/dispersed (`Richards() + Transport()`) |
| `05_inverse_problem.py` | calibrating a soil from head observations with `Inversion` (adjoint + L-BFGS) |
| `interactive_mesh_bc.py` | **interactive**: sliders re-mesh the geometry, box-select boundaries → region BCs (Sketch + plotly) |

Each runs in the browser (`marimo export html-wasm`) and is validated headless
in CI (`marimo export html`). See [examples/README.md](examples/README.md).

## Validation

```bash
uv run pytest
```

- `gradcheck`: analytic constitutive derivatives vs dual numbers vs finite
  differences agree to tolerance;
- `oracle`: numerical steady state vs the Gardner closed-form profile;
- ilr: round-trip `ilr_inv ∘ ilr ≈ id`, closure preserved, jacobians checked.

## Non-goals

Not a turnkey multiphysics suite, no PINNs, no transport scheme or mesher in the
constitutive layer. The core *evaluates* differentiable laws; it does not solve
or optimise.
