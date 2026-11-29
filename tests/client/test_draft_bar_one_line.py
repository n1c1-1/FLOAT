"""A narrow draft bar (Gradient's, a combination's) keeps its changes on one elided line, the whole text on hover."""
from __future__ import annotations

from astro_gpu.client.blockdraft import DraftBar
from tests.client.pagehelp import qapp  # noqa: F401  (the fixture the page tests use)


def test_changes_on_one_elided_line(qapp):  # noqa: F811
    bar = DraftBar(narrow=True)
    try:
        bar.what.setFixedWidth(160)
        lines = ["Draft · 2 changes", "Method Polynomial → RBF with a long name", "Degree 3 → 5 and more words"]
        bar.show_draft(lines, "")
        text = bar.what.text()
        assert "\n" not in text and text.endswith("…") and len(text) < len(" · ".join(lines))
        assert bar.what.height() < 2 * bar.what.fontMetrics().height()
        for t in lines:
            assert t in bar.what.toolTip()
    finally:
        bar.deleteLater()
