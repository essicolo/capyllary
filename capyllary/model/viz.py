r"""Lightweight mesh / boundary / field visualisation (matplotlib, optional).

Renders a 2-D :class:`~capyllary.model.domains.Domain` so a notebook can *see*
the mesh, which boundaries a set of tags select, and a solved field — the visual
half of the reactive workflow (see ``docs/mesh-bc-workflow.md``).  matplotlib is
imported lazily (an ``examples`` extra), never by the core, and works under
Pyodide.

``tags`` may be boundary *names* (``"slope"``) or :class:`Region` objects
(``X(0.0) & Y.between(2, 5)``) — each is drawn as a coloured overlay on the
boundary facets it selects, so you can confirm a BC lands where you intend
*before* solving.
"""

from __future__ import annotations

import numpy as np

from .regions import Region

__all__ = ["plot_domain"]


def plot_domain(domain, *, tags=(), field=None, ax=None, cmap="viridis",
                mesh_color="0.6", title=None):
    """Plot a 2-D domain's mesh, highlight tagged boundaries, optionally a field.

    Parameters
    ----------
    domain
        A 2-D :class:`Domain` (Rectangle / LayeredSection / SketchDomain).
    tags
        Iterable of boundary names or :class:`Region` objects to overlay.
    field
        Optional nodal array (e.g. a solved head) drawn as a filled ``tripcolor``.
    ax
        Existing matplotlib ``Axes`` to draw into; a new figure is made if ``None``.

    Returns
    -------
    The matplotlib ``Figure``.
    """
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri
    from matplotlib.collections import LineCollection

    mesh = domain.mesh
    if mesh.p.shape[0] != 2:
        raise ValueError("plot_domain is for 2-D domains only")
    x, y = mesh.p
    tri = mtri.Triangulation(x, y, mesh.t.T)

    fig = ax.figure if ax is not None else plt.subplots()[1].figure
    if ax is None:
        ax = fig.axes[0]

    if field is not None:
        tpc = ax.tripcolor(tri, np.asarray(field, dtype=float),
                           shading="gouraud", cmap=cmap)
        fig.colorbar(tpc, ax=ax, shrink=0.8)
        ax.triplot(tri, color="k", lw=0.2, alpha=0.25)
    else:
        ax.triplot(tri, color=mesh_color, lw=0.4)

    # boundary facets and their midpoints (for evaluating the tag predicates)
    bf = mesh.boundary_facets()
    fac = mesh.facets[:, bf]                          # (2, nbf) node-id pairs
    mids = mesh.p[:, fac].mean(axis=1)                # (2, nbf)
    palette = plt.get_cmap("tab10").colors
    for k, tag in enumerate(tags):
        region = tag if isinstance(tag, Region) else domain.where(tag)
        label = tag.label if isinstance(tag, Region) else str(tag)
        sel = np.nonzero(np.asarray(region(mids), dtype=bool))[0]
        segs = [[(x[fac[0, i]], y[fac[0, i]]), (x[fac[1, i]], y[fac[1, i]])]
                for i in sel]
        ax.add_collection(LineCollection(
            segs, colors=[palette[k % len(palette)]], linewidths=3.0, label=label))
    if len(tags):
        ax.legend(loc="best", fontsize=8, framealpha=0.9)

    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    if title:
        ax.set_title(title)
    return fig
