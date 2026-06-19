"""Interactive mesh + boundary-condition workflow (marimo, browser/Pyodide).

The M3 reactive layer from ``docs/mesh-bc-workflow.md``: geometry parameters are
live sliders; the mesh re-triangulates, the tagged boundaries re-render, and the
solve re-runs on every change — entirely in the browser, no kernel round-trip.

Run it:  ``marimo edit examples/interactive_mesh_bc.py``
or export to a self-contained WASM page:  ``marimo export html-wasm``.
"""

import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    return mo, np


@app.cell
def _(mo):
    mo.md(
        """
        # Sketch a cut slope, attach BCs, solve — reactively

        Drag the sliders: the geometry is re-sketched, re-meshed (Qhull Delaunay
        in the browser), the **named boundaries** re-highlight, and the transient
        Richards solve re-runs. Boundary conditions attach to *geometry*, so they
        survive every remesh.
        """
    )
    return


@app.cell
def _(mo):
    H = mo.ui.slider(4.0, 12.0, value=8.0, step=0.5, label="crest height H")
    slope = mo.ui.slider(0.3, 2.0, value=1.0, step=0.1, label="slope (v:h)")
    h = mo.ui.slider(0.3, 1.5, value=0.7, step=0.1, label="mesh size h")
    rate = mo.ui.slider(0.0, 1.0e-6, value=3.0e-7, step=2.0e-8, label="rain rate")
    mo.vstack([H, slope, h, rate])
    return H, h, rate, slope


@app.cell
def _(H, slope, h):
    from capyllary.model import Sketch

    # a plateau / slope / toe section, parametrised by the sliders
    L, x_crest = 20.0, 8.0
    h_low = max(0.5, H.value - slope.value * (L - x_crest))
    dom = (
        Sketch(up=1)
        .point("A", 0.0, 0.0).point("B", L, 0.0)
        .point("C", L, h_low).point("D", x_crest, H.value).point("E", 0.0, H.value)
        .edge("bed", "A", "B")        # base (water table)
        .edge("toe", "B", "C")        # downslope seepage face
        .edge("slope", "C", "D")      # the cut face
        .edge("crest", "D", "E")      # plateau top
        .edge("back", "E", "A")       # upslope (no-flow)
        .mesh(h=h.value, refine=0)
    )
    return (dom,)


@app.cell
def _():
    NAMES = ["bed", "toe", "slope", "crest", "back"]
    return (NAMES,)


@app.cell
def _(NAMES, dom, mo):
    from capyllary.model.picker import boundary_figure

    # GUI: box / lasso select boundary nodes to choose where rain falls.
    picker = mo.ui.plotly(boundary_figure(dom, NAMES))
    mo.vstack([
        mo.md("**Box-select** the boundary nodes where rain should fall "
              "(default: crest + slope):"),
        picker,
    ])
    return (picker,)


@app.cell
def _(dom, mo, np, picker):
    from capyllary.model.picker import selection_region

    # the selection MATERIALISES AS CODE: a region expression you could paste.
    pts = picker.value or []
    xs = [p["x"] for p in pts if p.get("x") is not None]
    ys = [p["y"] for p in pts if p.get("x") is not None]

    def _label(p):
        cd = p.get("customdata")
        if isinstance(cd, (list, tuple)):
            return cd[0] if cd else ""
        return cd or ""

    labels = [_label(p) for p in pts if p.get("x") is not None]
    xy = np.array([xs, ys]) if xs else np.empty((2, 0))
    rain_face, code = selection_region(dom, xy, labels=labels, mode="edges")
    if rain_face is None:                       # nothing selected -> default
        rain_face = dom.where("crest") | dom.where("slope")
        code = "dom.where('crest') | dom.where('slope')   # (default)"

    mo.md(f"Rain region (selection as code):\n\n```python\nRain({code}, rate)\n```")
    return (rain_face,)


@app.cell
def _(dom, rain_face, rate):
    from capyllary.model import (
        Head, Model, Rain, Richards, Seepage, VanGenuchten,
    )
    from capyllary.model.viz import plot_domain

    soil = VanGenuchten(alpha=2.0, n=1.6, Ks=1e-5, theta_r=0.05, theta_s=0.40)
    # water table at the bed; rain on the selected region; toe is a seepage face.
    model = Model(
        domain=dom, material=soil, physics=Richards(),
        bcs=[Head("bed", -0.5), Rain(rain_face, rate.value), Seepage("toe")],
        ic=-2.0,
    )
    sol = model.solve(dt=3600.0, steps=10)
    return plot_domain, sol


@app.cell
def _(dom, mo, plot_domain, sol):
    fig2 = plot_domain(dom, field=sol.head, title="pressure head ψ after 10 steps")
    mo.mpl.interactive(fig2)
    return


if __name__ == "__main__":
    app.run()
