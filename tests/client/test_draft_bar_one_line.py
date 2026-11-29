"""A narrow draft bar (Gradient's, a combination's) keeps its changes on one elided line, the whole text on hover."""
from __future__ import annotations

from astro_gpu.client.blockdraft import DraftBar


def test_changes_on_one_elided_line(qapp):
    bar = DraftBar(narrow=True)
    bar.resize(220, 120)
    lines = ["Draft · 2 changes", "Method Polynomial → RBF", "Degree 3 → 5"]
    bar.show_draft(lines, "")
    assert "\n" not in bar.what.text() and bar.what.text().endswith("…")
    assert bar.what.height() < 2 * bar.what.fontMetrics().height()
    for t in lines:
        assert t in bar.what.toolTip()
