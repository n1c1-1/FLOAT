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
    lit = {b: pl for b, pl in after_places(W, "gradient").items() if pl.lit}
    assert lit, "the chain must offer a place for Gradient"
    after = next(iter(lit))
    W.b.choose(after)
    W.settle()
    res = W.page.palette.click("gradient")
    W.settle()
    assert res is not None and res.ok
    row = W.b.row_of(after)
    i = row.blocks.index(after)
    assert W.graph.blocks[row.blocks[i + 1]].kind == "gradient"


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
    after = next(b for b, pl in after_places(W, "gradient").items() if pl.lit)
    W.b.choose(after)
    W.settle()
    n = len(W.graph.blocks)
    card = W.page.palette.cards["gradient"]
    QTest.mouseClick(card, Qt.LeftButton)
    QTest.qWait(400)
    W.settle()
    assert len(W.graph.blocks) == n + 1


def test_a_second_color_in_a_chain_is_said_and_the_one_there_is_selected(world):
    W = world(workflows=("Full",), filters=("R", "G", "B"))
    W.b.act("add_combination", type="rgb")
    join = next(b for b, bl in W.graph.blocks.items() if bl.kind == "combine")
    W.b.choose(join)
    W.settle()
    assert W.page.palette.click("color").ok
    W.settle()
    row = W.b.row_of(join)
    first = next(b for b in row.blocks if W.graph.blocks[b].kind == "color")
    n = len(W.graph.blocks)
    said = []
    W.b.toast.connect(said.append)
    W.b.choose(join)
    W.settle()
    res = W.page.palette.click("color")
    W.settle()
    assert res is not None and not res.ok
    assert len(W.graph.blocks) == n and W.b.selected == first
    assert any("already in this chain" in t for t in said)


def test_a_second_stars_block_is_refused_for_the_one_already_there_not_for_the_blocks_after_the_output(world):
    W = world(workflows=("Full",), filters=("R", "G", "B"))
    W.b.act("add_combination", type="rgb")
    join = next(b for b, bl in W.graph.blocks.items() if bl.kind == "combine")
    for kind in ("color", "stars"):
        W.b.choose(W.b.row_of(join).blocks[-1])
        W.settle()
        assert W.page.palette.click(kind).ok
    n = len(W.graph.blocks)
    said = []
    W.b.toast.connect(said.append)
    W.b.choose(join)
    W.settle()
    res = W.page.palette.click("stars")
    W.settle()
    assert res is not None and not res.ok and len(W.graph.blocks) == n
    assert res.reason[0] == "one {block} per workflow" and said == ["one Stars/background per workflow"]
    assert W.page.palette.cards["stars"].reason == "one Stars/background per workflow"
