# Mesh + BC attribution as a browser-native, code-first workflow

*Design note. Status: M1 (region algebra) + M2 (Sketch) + M3 (reactive marimo) implemented.*

Mesh construction and boundary-condition (BC) attribution are normally CAD-GUI
tasks. capyllary targets a different point in the design space: a **clear,
reproducible, code-first** workflow that is also **fluent and adaptable**, and
that runs **entirely in the browser** (Pyodide / marimo-WASM).

## The constraint that shapes everything

Pyodide has **no native mesh generator** — gmsh, triangle, tetgen, meshpy are
all native C/C++ with no WASM wheel. What is available in the browser:

- `numpy`, `scipy.sparse`, and **`scipy.spatial` (Qhull → Delaunay)**;
- `scikit-fem` (pure Python): structured meshes + **red–green `refined()`**;
- `matplotlib` (static) and `plotly` (interactive, via micropip).

So the browser workflow cannot be "import CAD → opaque unstructured mesh." It
must be **parametric geometry + Delaunay + refinement**. That is congruent with
a code-first preference: parametric geometry is reproducible and diff-able in a
way GUI state never is.

## The load-bearing invariant: tags are geometric, not mesh-bound

A BC must attach to **geometry, not to mesh entities**. capyllary's BC layer
already does this: `Head("bottom", 0)` resolves through `domain.where("bottom")`
to a *coordinate predicate* `λx → bool[]`, consumed by `get_dofs` /
`facets_satisfying`. A CAD GUI instead binds BCs to facet/edge IDs, so remeshing
renumbers entities and silently breaks attribution.

Because the tag is a predicate on coordinates, the **mesh is a disposable,
re-derivable artifact**: change the resolution, refine adaptively — every BC
still lands correctly. This is exactly what makes a *reactive* (slider-driven)
notebook workflow possible.

## Three composable moves

### M1 — A region algebra *(implemented)*

The lower-level primitive everything else is built from: a `Region` is a
coordinate predicate `x → bool[]` closed under `& | ~`, with geometric
constructors. Arbitrary boundaries — including sub-segments of a wall — need no
domain subclass:

```python
from capyllary.model import X, Y, Near, Box, Segment

inflow = X(0.0) & Y.between(2, 5)    # a sub-segment of the left wall
well   = Near((10.0, 4.0), r=0.3)    # a patch around a point
drain  = ~X(0.0)                     # everything but the left wall
```

A BC takes a name *or* a region (`_BC.at: str | Region`), so
`Head(X(0.0) & Y.between(2,5), -1.0)` just works. Regions are pure numpy
(Pyodide-safe) and carry no mesh state, so they are resolved against the mesh by
the same `get_dofs` / `facets_satisfying` path as every named boundary — and the
declarative domains *and* `Sketch` now express their named boundaries as regions
(`Rectangle.where("left")` is `X(0.0)`; a sketch edge is a `Segment`). See
`capyllary/model/regions.py` and `tests/test_regions.py`. (Note: a geometric
region like `X(0.0)` is implicitly boundary-restricted at resolution — scikit-fem
evaluates it over boundary facets — so no explicit `Boundary()` primitive is
needed.)

### M2 — `Sketch`: fluent parametric geometry with named edges *(implemented)*

Built on M1: a named edge resolves to a `Segment` region. Name corner points,
connect them with named edges forming a closed polygon, mesh the interior:

```python
soil = (Sketch(up=1)
        .point("A", 0, 0).point("B", 20, 0)
        .point("C", 20, 5).point("D", 0, 8)
        .edge("bed", "A", "B").edge("toe", "B", "C")
        .edge("slope", "C", "D").edge("crest", "D", "A")
        .mesh(h=0.5, refine=1))

Model(domain=soil, material=loam, physics=Richards(),
      bcs=[Head("bed", -1.0), Rain("slope", 5e-7), Seepage("toe")]).solve(...)
```

`.mesh()` seeds boundary-conforming nodes + an interior grid, triangulates with
Qhull Delaunay, drops triangles whose centroid is outside the outline (so simple
**non-convex** polygons work), and optionally refines. A named edge becomes the
geometric predicate "this coordinate lies on segment A→B" — so tags survive
refinement and partition the outline exactly. See `capyllary/model/sketch.py`
and `tests/test_sketch.py`. A sketched unit square solves a transient
infiltration problem to within ~0.02% of the native structured `Rectangle`.

**Limits (stated plainly):** 2-D only; single closed loop, no holes; quality
comes from refinement, not a quality mesher; 3-D stays mapped/extruded.

### M3 — A reactive marimo layer *(implemented)*

`examples/interactive_mesh_bc.py` is a marimo notebook: geometry parameters are
live `mo.ui` sliders; the mesh re-triangulates, the tagged boundaries re-render
(via `capyllary.model.viz.plot_domain`), and the transient Richards solve
re-runs on every change — entirely in the browser (Pyodide), no kernel
round-trip. Run it with `marimo edit examples/interactive_mesh_bc.py`, or export
a self-contained WASM page with `marimo export html-wasm`. `plot_domain`
(matplotlib, lazy import) overlays the facets each tag/region selects, so you
*see* where a BC lands before solving; it is covered by `tests/test_viz.py`, and
the whole notebook is validated headless in CI via `marimo export html`.

The bridge that keeps it code-first: **interactive selection materializes as
code**. The notebook includes a **plotly box-select picker**
(`capyllary.model.picker`): `boundary_figure(domain, names)` renders the
pickable boundary, and `selection_region(domain, xy, labels)` maps a box/lasso
selection to a *region expression* — the union of named edges it touches
(`dom.where('crest') | dom.where('slope')`), or a `Box((...),(...))` fallback —
returning both the live `Region` and the literal source string that rebuilds it.
The GUI is a code-generator for the `bcs=[...]` list, never the source of truth:
GUI ergonomics for *discovery*, a clear version-controllable artifact as the
*result*. The selection logic is pure numpy and unit-tested
(`tests/test_picker.py`); only `boundary_figure` touches plotly (lazy import).
