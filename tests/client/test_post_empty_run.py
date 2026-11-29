"""Post with nothing computed offers the run as its main action when the project has images and workflows; Open images
is the main one when it has none."""
from __future__ import annotations

from astro_gpu.client.post3 import PostPage3
from astro_gpu.client.services.render import RenderWorker
from tests.client.graphview.legacy import World
from tests.client.pagehelp import qapp  # noqa: F401


def test_post_with_nothing_computed_makes_run_the_main_button_when_there_are_images(qapp, tmp_path, monkeypatch):  # noqa: F811
    W = World(tmp_path / "w", workflows=())
    W.template("colour_full")
    m = W.m
    for q in m.paths:
        q.rendered = False
    page = PostPage3(m, worker=RenderWorker(None, resolver=lambda sid: None, device="cpu"))
    try:
        asked = []
        page.runAll.connect(lambda: asked.append(1))
        monkeypatch.setattr(m, "has_data", lambda *a: True)
        page.update_page()
        assert not page.b_run.isHidden() and page.b_run.objectName() == "primary"
        assert page.b_open_images.objectName() == ""
        assert "(F5)" in page.b_run.toolTip()
        page.b_run.click()
        assert asked == [1]
        monkeypatch.setattr(m, "has_data", lambda *a: False)       # no images: Open images stays the action
        page.update_page()
        assert page.b_run.isHidden() and page.b_open_images.objectName() == "primary"
    finally:
        page.shutdown()
        page.deleteLater()
        W.close()
