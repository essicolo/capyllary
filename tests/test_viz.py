"""plot_domain renders mesh, tagged boundaries (names + regions), and a field."""

import numpy as np
import pytest

mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")  # headless

from capyllary.model import Rectangle, Sketch, X, Y  # noqa: E402
from capyllary.model.viz import plot_domain  # noqa: E402


def _square(h=0.2):
    return (Sketch(up=1)
            .point("A", 0, 0).point("B", 1, 0).point("C", 1, 1).point("D", 0, 1)
            .edge("bottom", "A", "B").edge("right", "B", "C")
            .edge("top", "C", "D").edge("left", "D", "A")
            .mesh(h=h))


def test_plot_domain_with_named_tags_returns_figure():
    dom = _square()
    fig = plot_domain(dom, tags=["bottom", "top", "left", "right"])
    ax = fig.axes[0]
    # one LineCollection overlay per tag
    from matplotlib.collections import LineCollection
    lcs = [c for c in ax.collections if isinstance(c, LineCollection)]
    assert len(lcs) == 4
    assert ax.get_legend() is not None
    import matplotlib.pyplot as plt
    plt.close(fig)


def test_plot_domain_accepts_region_tags():
    dom = Rectangle(width=1.0, height=1.0, nx=8, ny=8)
    fig = plot_domain(dom, tags=[X(0.0) & Y.between(0.25, 0.75)])
    import matplotlib.pyplot as plt
    assert fig is not None
    plt.close(fig)


def test_plot_domain_with_field():
    dom = _square(h=0.25)
    field = dom.mesh.p[1]  # any nodal field (here: y-coordinate)
    fig = plot_domain(dom, field=field, title="field")
    ax = fig.axes[0]
    assert ax.get_title() == "field"
    import matplotlib.pyplot as plt
    plt.close(fig)


def test_plot_domain_rejects_3d():
    pytest.importorskip("skfem")
    from skfem import Basis, ElementTetP1, MeshTet

    class _D:
        mesh = MeshTet()

    with pytest.raises(ValueError):
        plot_domain(_D())
