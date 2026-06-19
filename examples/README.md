# capyllary examples

Runnable notebooks demonstrating the package. Install the tooling and launch:

```bash
uv sync --extra examples
uv run jupyter lab        # or: uv run jupyter notebook
```

All notebooks use the declarative `capyllary.model` API.

| Notebook | What it shows |
|---|---|
| [`01_flow_1d.ipynb`](01_flow_1d.ipynb) | 1-D steady percolation — **Kisch (1959)** theory: the profile relaxes to the characteristic suction `psi_K` where `K(psi_K)=q`; numerical vs analytical |
| [`02_flow_2d.ipynb`](02_flow_2d.ipynb) | 2-D steady **capillary-barrier cover** (silt / sand / loam) via chained `LayeredSection().body().cover()` |
| [`03_slope_stability_2d.ipynb`](03_slope_stability_2d.ipynb) | loam **cut slope**: flow → pore pressures → method-of-slices search for the **critical slip surface** and factor of safety |
| [`04_solute_transport_2d.ipynb`](04_solute_transport_2d.ipynb) | a contaminant plume **advected** downward by a strong throughflow (`Richards() + Transport()`) |
| [`05_inverse_problem.ipynb`](05_inverse_problem.ipynb) | **calibrating** a soil from head observations with `Inversion` — the PDE adjoint + log-space L-BFGS recover the van Genuchten parameters |

The five `.ipynb` are generated from [`_build_notebooks.py`](_build_notebooks.py):

```bash
uv run python examples/_build_notebooks.py
```

Editing the notebooks? Prefer editing the cell sources in `_build_notebooks.py`
and regenerating, so the examples stay in sync with the API.

## Interactive (marimo, runs in the browser)

[`interactive_mesh_bc.py`](interactive_mesh_bc.py) is a **reactive marimo
notebook**: drag sliders to re-sketch the geometry, re-mesh (Qhull Delaunay,
in-browser), re-highlight the named boundaries, and re-solve — no kernel
round-trip. See [`../docs/mesh-bc-workflow.md`](../docs/mesh-bc-workflow.md).

```bash
uv sync --extra examples
uv run marimo edit examples/interactive_mesh_bc.py     # interactive editor
uv run marimo export html-wasm examples/interactive_mesh_bc.py -o site/  # WASM page
```
