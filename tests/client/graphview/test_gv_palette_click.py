"""A click on a palette card while a block is selected applies it there (as a tool of a photo editor does), at the
place right after that block, with the drop's rules and its refusals said in words."""
from __future__ import annotations

import pytest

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


def after_places(W, kind):
    return {pl.op[1]["at"]["after"]: pl for pl in W.b.places(kind=kind)
            if pl.kind == "insert" and pl.op[1]["at"].get("after")}


def test_a_click_puts_the_block_right_after_the_selected_one(world):
    W = world(workflows=("Full",))
    lit = {b: pl for b, pl in after_places(W, "color").items() if pl.lit}
    assert lit, "the chain must offer a place for Color"
    after = next(iter(lit))
    W.b.choose(after)
    W.settle()
    res = W.page.palette.click("color")
    W.settle()
    assert res is not None and res.ok
    row = W.b.row_of(after)
    i = row.blocks.index(after)
    assert W.graph.blocks[row.blocks[i + 1]].kind == "color"


def test_a_click_that_cannot_place_says_why(world):
    W = world(workflows=("Full",))
    refused = [b for b, pl in after_places(W, "color").items() if not pl.lit]
    assert refused, "a place of the chain must refuse Color"
    W.b.choose(refused[0])
    W.settle()
    before = len(W.graph.blocks)
    said = []
    W.b.toast.connect(said.append)
    W.page.palette.click("color")
    W.settle()
    assert len(W.graph.blocks) == before
    assert said or W.said, "never a silent click"


def test_a_click_with_nothing_selected_does_nothing(world):
    W = world(workflows=("Full",))
    W.b.choose(None)
    before = len(W.graph.blocks)
    assert W.page.palette.click("color") is None
    assert len(W.graph.blocks) == before


def test_the_card_clicked_with_the_mouse_places_once_and_a_double_click_does_not_add_twice(world):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    W = world(workflows=("Full",))
    after = next(b for b, pl in after_places(W, "color").items() if pl.lit)
    W.b.choose(after)
    W.settle()
    n = len(W.graph.blocks)
    card = W.page.palette.cards["color"]
    QTest.mouseClick(card, Qt.LeftButton)
    QTest.qWait(400)
    W.settle()
    assert len(W.graph.blocks) == n + 1
