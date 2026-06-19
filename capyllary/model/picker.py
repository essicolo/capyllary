r"""Turn a boundary selection into a *region expression* — selection as code.

The bridge between GUI ergonomics and a code-first workflow (M3 in
``docs/mesh-bc-workflow.md``): a box / lasso select over the domain boundary
should not store hidden mesh-facet state — it should emit the
:class:`~capyllary.model.regions.Region` it corresponds to, plus the literal
source that reproduces it, so the result is a clear, version-controllable line
you drop into ``bcs=[...]``.

The selection logic here is **pure numpy** (no plotly), so it is unit-tested
directly; :func:`boundary_figure` is the only plotly-touching part and imports
plotly lazily.  In a marimo notebook you wire ``mo.ui.plotly(boundary_figure(...))``
to :func:`selection_region` (see ``examples/interactive_mesh_bc.py``).
"""

from __future__ import annotations

import numpy as np

from .regions import Box

__all__ = ["boundary_table", "selection_region", "boundary_figure"]


def boundary_table(domain, names):
    """Boundary-facet midpoints and their edge label.

    Returns ``(mids, labels)`` where ``mids`` is ``(2, n_boundary_facets)`` and
    ``labels[i]`` is the first name in ``names`` whose region contains facet
    ``i`` (``""`` if none).  Used to colour the pickable scatter and to map a
    selection back to named edges.
    """
    mesh = domain.mesh
    bf = mesh.boundary_facets()
    fac = mesh.facets[:, bf]
    mids = mesh.p[:, fac].mean(axis=1)
    labels = np.array([""] * mids.shape[1], dtype=object)
    for nm in names:
        hit = np.asarray(domain.where(nm)(mids), dtype=bool) & (labels == "")
        labels[hit] = nm
    return mids, labels


def _fmt(v):
    return "(" + ", ".join(f"{float(c):.3g}" for c in v) + ")"


def selection_region(domain, xy, labels=None, *, mode="edges"):
    """Map a boundary selection to ``(Region, code)``.

    Parameters
    ----------
    xy
        Selected coordinates, shape ``(2, k)`` (empty ``(2, 0)`` if nothing is
        selected).
    labels
        Optional per-point edge labels (the scatter's ``customdata``).  When
        present and ``mode="edges"``, the selection snaps to the **union of the
        named edges** it touches — the cleanest, most semantic result.
    mode
        ``"edges"`` (snap to named edges, fall back to a box) or ``"box"`` (the
        bounding box of the selection, always).

    Returns
    -------
    ``(region, code)`` — a :class:`Region` and the source string that rebuilds
    it (``dom.where('crest') | dom.where('slope')`` or ``Box((...), (...))``).
    ``(None, "")`` if the selection is empty.
    """
    xy = np.asarray(xy, dtype=float)
    if xy.size == 0:
        return None, ""
    if mode == "edges" and labels is not None:
        names = sorted({lab for lab in labels if lab})
        if names:
            region = domain.where(names[0])
            for nm in names[1:]:
                region = region | domain.where(nm)
            code = " | ".join(f"dom.where({nm!r})" for nm in names)
            return region, code
    lo, hi = xy.min(axis=1), xy.max(axis=1)
    return Box(tuple(lo), tuple(hi)), f"Box({_fmt(lo)}, {_fmt(hi)})"


def boundary_figure(domain, names, *, marker_size=10, mesh_color="#cccccc"):
    """A plotly figure of the boundary, pickable by box / lasso select.

    Boundary nodes are drawn as one scatter trace per named edge (coloured,
    with ``customdata`` carrying the edge name), over a light wireframe of the
    mesh.  ``dragmode="select"`` so a drag is a box selection.  plotly is
    imported lazily (an ``examples`` extra; available in Pyodide via micropip).
    """
    import plotly.graph_objects as go

    mesh = domain.mesh
    mids, labels = boundary_table(domain, names)

    fig = go.Figure()
    # light mesh wireframe (edges drawn as one batched line trace)
    x, y = mesh.p
    fac = mesh.facets
    xs, ys = [], []
    for i in range(fac.shape[1]):
        a, b = fac[0, i], fac[1, i]
        xs += [x[a], x[b], None]
        ys += [y[a], y[b], None]
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", hoverinfo="skip",
                             line=dict(color=mesh_color, width=1),
                             showlegend=False))
    # pickable boundary nodes, coloured + labelled by edge
    for nm in names:
        sel = labels == nm
        if not sel.any():
            continue
        fig.add_trace(go.Scatter(
            x=mids[0, sel], y=mids[1, sel], mode="markers", name=nm,
            customdata=[nm] * int(sel.sum()),
            marker=dict(size=marker_size),
            hovertemplate=f"{nm}<br>(%{{x:.2f}}, %{{y:.2f}})<extra></extra>"))
    fig.update_layout(dragmode="select", legend_title="edge",
                      margin=dict(l=10, r=10, t=10, b=10))
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig
