"""The window's bar follows an edit that changes the plan: a Color block added after a combination left the old
"to run" duration until something else refreshed it."""
from __future__ import annotations

from tests.client.graphview.test_gv_palette_click import world  # noqa: F401  (fixture)


def test_the_bar_follows_an_edit_that_changes_the_plan(world):
    W = world(workflows=("Full",))
    W.settle()
    told = []
    W.page.changed.connect(lambda *a: told.append(1))
    W.page._bar_said = None
    W.page.refresh(states=False)
    assert told, "the bar is told the first plan it can read"
    told.clear()
    W.page.refresh(states=False)
    assert not told, "and not again while the plan stays"
    W.page._bar_said = (-1.0, -1)                     # the plan the bar knows is not the model's
    W.page.refresh(states=False)
    assert told
