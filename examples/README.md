# capyllary examples

All examples are **marimo notebooks** — plain `.py` files that are reactive,
diff-able, and run **in the browser** (Pyodide / WASM), matching how capyllary
itself deploys. Install the tooling, then edit or run any of them:

```bash
uv sync --extra examples
uv run marimo edit examples/01_flow_1d.py        # interactive editor
uv run marimo run  examples/01_flow_1d.py        # app (read-only) view
```

Export a self-contained, no-server **WASM page** (opens in any browser):

```bash
uv run marimo export html-wasm examples/01_flow_1d.py -o site/
```

All notebooks use the declarative `capyllary.model` API.

| Notebook | What it shows |
|---|---|
| [`01_flow_1d.py`](01_flow_1d.py) | 1-D steady percolation — **Kisch (1959)** theory: the profile relaxes to the characteristic suction `psi_K` where `K(psi_K)=q`; numerical vs analytical |
| [`02_flow_2d.py`](02_flow_2d.py) | 2-D steady **capillary-barrier cover** (silt / sand / loam) via chained `LayeredSection().body().cover()` |
| [`03_slope_stability_2d.py`](03_slope_stability_2d.py) | loam **cut slope**: flow → pore pressures → method-of-slices search for the **critical slip surface** and factor of safety |
| [`04_solute_transport_2d.py`](04_solute_transport_2d.py) | a contaminant plume **advected** downward by a strong throughflow (`Richards() + Transport()`) |
| [`05_inverse_problem.py`](05_inverse_problem.py) | **calibrating** a soil from head observations with `Inversion` — the PDE adjoint + log-space L-BFGS recover the van Genuchten parameters |

## Interactive: sketch geometry + pick BCs in the browser

[`interactive_mesh_bc.py`](interactive_mesh_bc.py) is the **reactive** workflow:
drag sliders to re-sketch the geometry, re-mesh (Qhull Delaunay, in-browser), and
**box-select** boundary nodes — the chosen boundary materialises as a region
expression that drives the solve. See
[`../docs/mesh-bc-workflow.md`](../docs/mesh-bc-workflow.md).

```bash
uv run marimo edit examples/interactive_mesh_bc.py
```

Because they are plain Python, the notebooks are the editable source of truth —
no build step, no `.ipynb` to regenerate. CI validates each by executing it
headless (`marimo export html`).
