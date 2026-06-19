# Mesh + BC attribution as a browser-native, code-first workflow

*Design note. Status: M2 (Sketch) implemented; M1, M3 proposed.*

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

### M2 — `Sketch`: fluent parametric geometry with named edges *(implemented)*

Name corner points, connect them with named edges forming a closed polygon, mesh
the interior:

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

### M1 — A region algebra *(proposed)*

Replace per-domain hardcoded `where` dicts with a composable predicate DSL so
arbitrary boundaries need no subclassing:

```python
inflow = Boundary() & X(0.0) & Y.between(2, 5)   # a sub-segment of the left wall
well   = Near((10.0, 4.0), r=0.3)                # a patch around a point
drain  = Boundary() & ~X(0.0)
```

Each region is a pure-numpy `x → bool[]`, closed under `& | ~`. `_BC.at` would
widen from "a name" to "a name *or* a region object". ~50 lines, no new deps.

### M3 — A reactive marimo layer *(proposed)*

In a marimo-WASM notebook, geometry parameters become live `mo.ui` sliders;
mesh + tagged boundaries re-render on every change; the solve re-runs — no kernel
round-trip. The bridge that keeps it code-first: **interactive selection
materializes as code**. A plotly box-select over the boundary should emit the
*predicate / named tag* it corresponds to (e.g. `Box((0,0),(5,2)) & Boundary()`),
not hidden mesh-facet state. The GUI is a code-generator for the `bcs=[...]`
list, never the source of truth — GUI ergonomics for *discovery*, a clear
version-controllable artifact as the *result*.
