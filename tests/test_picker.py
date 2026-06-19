"""Boundary selection -> region expression (the 'selection as code' bridge)."""

import numpy as np
import pytest

from capyllary.model import Rectangle, Sketch
from capyllary.model.picker import boundary_table, selection_region
from capyllary.model.regions import Region


def _square(h=0.2):
    return (Sketch(up=1)
            .point("A", 0, 0).point("B", 1, 0).point("C", 1, 1).point("D", 0, 1)
            .edge("bottom", "A", "B").edge("right", "B", "C")
            .edge("top", "C", "D").edge("left", "D", "A")
            .mesh(h=h))


def test_boundary_table_labels_every_facet():
    dom = _square()
    names = ["bottom", "right", "top", "left"]
    mids, labels = boundary_table(dom, names)
    assert mids.shape[1] == labels.shape[0]
    assert set(labels) == set(names)                 # every edge represented
    assert "" not in labels                          # no unlabelled boundary facet
    # the 'bottom' facets really are on y=0
    assert np.allclose(mids[1, labels == "bottom"], 0.0)


def test_selection_snaps_to_named_edges():
    dom = _square()
    # a selection that touched the top and left edges
    xy = np.array([[0.5, 0.0], [1.0, 0.6]])          # (2, 2): two points
    region, code = selection_region(dom, xy, labels=["top", "left"], mode="edges")
    assert isinstance(region, Region)
    assert code == "dom.where('left') | dom.where('top')"   # sorted, union
    # the emitted region selects exactly the top+left boundary, not bottom/right
    mids, labels = boundary_table(dom, ["bottom", "right", "top", "left"])
    got = region(mids)
    assert np.array_equal(got, np.isin(labels, ["top", "left"]))


def test_selection_box_fallback():
    dom = _square()
    xy = np.array([[0.2, 0.6], [0.1, 0.4]])          # two corners of a box
    region, code = selection_region(dom, xy, labels=None, mode="box")
    assert code.startswith("Box(")
    # the Box spans the selection bounds
    assert region(np.array([[0.4], [0.25]]))[0]      # inside
    assert not region(np.array([[0.9], [0.9]]))[0]   # outside


def test_edges_mode_falls_back_to_box_without_labels():
    dom = _square()
    xy = np.array([[0.2, 0.6], [0.1, 0.4]])
    _, code = selection_region(dom, xy, labels=None, mode="edges")
    assert code.startswith("Box(")                   # no labels -> box


def test_empty_selection_is_none():
    dom = _square()
    region, code = selection_region(dom, np.empty((2, 0)), labels=[])
    assert region is None and code == ""


def test_works_on_native_rectangle_names():
    dom = Rectangle(width=1.0, height=1.0, nx=6, ny=6)
    region, code = selection_region(
        dom, np.array([[0.0], [0.5]]), labels=["left"], mode="edges")
    assert code == "dom.where('left')"
    mids, labels = boundary_table(dom, ["bottom", "right", "top", "left"])
    assert np.array_equal(region(mids), labels == "left")


def test_boundary_figure_builds_when_plotly_present():
    pytest.importorskip("plotly")
    from capyllary.model.picker import boundary_figure
    fig = boundary_figure(_square(), ["bottom", "right", "top", "left"])
    assert fig.layout.dragmode == "select"
    # one wireframe trace + one trace per non-empty edge
    assert len(fig.data) == 1 + 4
