"""Every block is set the same way, the Gradient's (the owner's rule): a change of a combination's recipe parameter, of
a Combine layers' values and of the Synthetic stars' method is a draft of its block when its results are up to date
(Apply, Try variant, Reset), never made at the click. On a scratch project (nothing computed): its results are said
up to date by the model's cost of a change."""
from __future__ import annotations

import pytest
from PySide6.QtWidgets import QDoubleSpinBox, QPushButton

from astro_gpu.client.blockdraft import DraftBar
from astro_gpu.client.graphmodel import ChangeCost
from astro_gpu.client.panel import MethodCard
from astro_gpu.client.post3 import ContSlider
from tests.client.graphview.legacy import World


@pytest.fixture()
def world(qapp, tmp_path):
    made = []

    def make(**kw):
        w = World(tmp_path / f"w{len(made)}", **kw)
        made.append(w)
        return w
    yield make
    for w in made:
        w.close()


def up_to_date(W, monkeypatch):
    """Its results said computed and up to date: a change of setting is a draft."""
    monkeypatch.setattr(W.m, "change_cost", lambda ch, paths=None: ChangeCost(["Block"], [(1, "x")], 60.0))


def bar(W):
    bars = [b for b in W.page.panel.findChildren(DraftBar) if b.isVisibleTo(W.page.panel)]
    return bars[0] if bars else None


def add_synth(W):
    W.choose(W.one("stars"))
    W.g.double_click_palette("synth")
    W.settle()
    return W.one("synth")


def test_a_recipe_parameter_is_a_draft_then_applied(world, monkeypatch):
    W = world(workflows=(), filters=("Ha", "OIII"))
    W.page.show_templates()
    card = W.page.templates.card("filters_full")
    card.set_palette("H-O")
    card.mousePressEvent(None)
    W.settle()
    up_to_date(W, monkeypatch)
    b = next(x for x in W.kinds("combine") if W.graph.blocks[x].params.get("combine_ho") is not None
             or "ho" in str(W.graph.blocks[x].source))
    monkeypatch.setattr(W.m, "recipe_parameters", lambda p: {"smoothing": {
        "label": "Colour smoothing", "min": 0, "max": 180, "step": 1, "default": 0,
        "value": (W.graph.blocks[b].params.get("combine_ho") or {}).get("smoothing", 0)}})
    W.choose(b)
    sp = next(x for x in W.page.panel.findChildren(QDoubleSpinBox) if x.maximum() == 180)
    sp.setValue(12)
    sp.editingFinished.emit()
    W.settle(2)
    d = W.m.pending_change
    assert d and [e["ch"]["kind"] for e in d.vals.values()] == ["recipe"]
    assert bar(W) is not None
    W.page.panel.draft_reset()
    W.settle(2)
    # its intensity, as every setting of the combination: a draft, then applied in one step (the panel sums the
    # settings up, the family's one layout: an intensity is proposed as the editor would)
    assert not [x for x in W.page.panel.findChildren(QDoubleSpinBox) if x.objectName() == "intensity"]
    W.page.panel.propose_weight(W.page.panel.node.paths[0], "OIII", 0.5, 1.0)
    W.settle(2)
    d = W.m.pending_change
    assert d and [e["ch"]["kind"] for e in d.vals.values()] == ["combine"]
    assert not (W.graph.blocks[b].params.get("combine_ho") or {}).get("weights")      # nothing made at the click
    assert bar(W).b_variant.isEnabled(), bar(W).b_variant.toolTip()     # a variant: a second combination
    assert W.page.panel.draft_apply()
    W.settle(2)
    assert W.graph.blocks[b].params["combine_ho"]["weights"] and not W.m.pending_change


def test_synthetic_stars_method_and_combine_layers_values_are_drafts(world, monkeypatch):
    W = world(workflows=("Full",))
    syn = add_synth(W)
    up_to_date(W, monkeypatch)
    W.choose(syn)
    was = W.graph.blocks[syn].method
    other = next(c for c in W.page.panel.findChildren(MethodCard) if c.isVisibleTo(W.page.panel) and not c.on and c.ok)
    other.clicked.emit()
    W.settle(2)
    d = W.m.pending_change
    assert d and [e["ch"]["kind"] for e in d.vals.values()] == ["method"]
    assert W.graph.blocks[syn].method == was and bar(W) is not None
    assert W.page.panel.draft_apply()
    W.settle(2)
    assert W.graph.blocks[syn].method != was and not W.m.pending_change
    # Combine layers: its panel sums its settings up and opens them in Inspect (Adjust), as a combination's: no
    # slider of its own (the family's one layout)
    W.choose(W.one("combine_layers"))
    assert not [x for x in W.page.panel.findChildren(ContSlider) if x.isVisibleTo(W.page.panel)]
    assert any(x.objectName() == "adjust" for x in W.page.panel.findChildren(QPushButton))



def test_the_hargb_hbeta_share_shows_its_dust_free_default(world):
    """The HaRGB's H-beta share (stages/combine.hbeta_of) opens at its dust-free value: the filters' widths unknown
    (no image file's header gives them), equal widths, 1 / 2.86 of the H-alpha line."""
    W = world(workflows=(), filters=("Ha", "OIII"))
    W.page.show_templates()
    card = W.page.templates.card("filters_full")
    card.set_palette("H-O")
    card.mousePressEvent(None)
    W.settle()
    b = next(x for x in W.kinds("combine") if W.graph.blocks[x].params.get("combine_ho") is not None
             or "ho" in str(W.graph.blocks[x].source))
    W.m._do([("set_combination_type", {"block": b, "type": "hargb"})])
    W.settle()
    W.choose(b)
    W.settle()
    # its colours per filter by default (a line filter): each filter the colour of its wavelength, the share greyed
    # with its reason on hover
    sp = [x for x in W.page.panel.findChildren(QDoubleSpinBox) if x.toolTip().startswith("Only with Colours Measured")]
    assert len(sp) == 1 and not sp[0].isEnabled() and "H-alpha red" in sp[0].toolTip()
    W.page.panel._propose(dict(kind="combine", values={"colours": "mix"}), "Colours", "colours", always=True,
                          owned=True)
    W.settle(2)
    assert W.page.panel.draft_apply()
    W.settle(2)
    W.choose(b)
    W.settle()
    sp = [x for x in W.page.panel.findChildren(QDoubleSpinBox) if x.toolTip().startswith("The share of the H-alpha")]
    assert len(sp) == 1 and sp[0].isEnabled() and abs(sp[0].value() - 0.35) < 1e-9 and sp[0].maximum() == 1.0
    assert sp[0].decimals() >= 3 and "Goes to the blue channel" in sp[0].toolTip() and "0.350" in sp[0].toolTip()
    back = [x for x in W.page.panel.findChildren(QPushButton) if x.toolTip().startswith("Back to the suggested value")]
    assert len(back) == 1 and not back[0].isVisibleTo(W.page.panel)         # at its default: nothing to go back to
    sp[0].setValue(0.123)
    sp[0].editingFinished.emit()
    W.settle()
    assert W.m.pending_change is not None or W.graph.blocks[b].params                # a draft or applied: the value is kept
    panel = W.page.panel
    panel.resize(380, 900)
    # the column is built whole after the edit (a setting that is no longer automatic: its default stays a number),
    # its sections not stretched: the field is there, of a field's height, and the column ends with its own stretch
    sp = [x for x in panel.findChildren(QDoubleSpinBox) if x.toolTip().startswith("The share of the H-alpha")]
    assert len(sp) == 1 and abs(sp[0].value() - 0.123) < 1e-9 and 10 < sp[0].height() < 60
    back = [x for x in panel.findChildren(QPushButton) if x.toolTip().startswith("Back to the suggested value")]
    assert len(back) == 1 and back[0].isVisibleTo(panel) and "0.350" in back[0].toolTip()
    assert all(panel.bv.itemAt(i).geometry().height() < 200 for i in range(panel.bv.count())
               if panel.bv.itemAt(i).widget() or panel.bv.itemAt(i).layout())
    assert panel.bv.count() > 10
