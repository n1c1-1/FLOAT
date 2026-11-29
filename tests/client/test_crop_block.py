"""The Crop block (issue #79): a zone of the field, set before Stacking."""
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from astro_gpu.client import cropedit
from astro_gpu.client.cropedit import CropEdit
from astro_gpu.core import workflow as wf


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def frames(*names):
    return [wf.node(n) for n in names]


def test_the_crop_block_goes_between_selection_and_stacking():
    blocks = frames("calibration", "registration", "selection", "stacking")
    i = wf.insert_place(blocks, "frames", "crop")
    assert i == 3
    placed = blocks[:i] + [wf.node("crop")] + blocks[i:]
    assert wf.graph_problem(wf.with_output(placed, "frames"), "frames") is None
    assert wf.node_implied(blocks, "stack") == {"zone": None}            # the block taken off: the whole field
    assert "zone" not in wf.node_implied(placed, "stack")


class Session:
    def __init__(self, zone=None):
        self.zone, self.changes = zone, []

    def param_value(self, p, stage, name):
        return self.zone

    def apply_change(self, paths, change):
        self.changes.append(change)


def got(sky=True):
    return {"rgb": np.zeros((200, 300, 3), np.uint8), "step": 2, "size": (600, 400), "sky": np.full((6, 9), sky)}


def edit(qapp, session, data=None):
    e = CropEdit(session, object(), data or got())
    e.resize(600, 400)
    return e


def test_the_zone_drawn_is_stored_in_pixels_of_the_frame(qapp):
    s = Session()
    e = edit(qapp, s)
    assert e.zone() is None and not e.whole.isEnabled()
    e.viewer.crop_box = (30.0, 40.0, 130.0, 140.0)
    e.drawn()
    assert e.zone() == [60, 80, 260, 280] and e.whole.isEnabled()
    assert s.changes == [{"kind": "params", "items": [("stack", "zone", [60, 80, 260, 280])]}]
    e.clear()
    assert s.changes[-1]["items"] == [("stack", "zone", None)] and e.viewer.crop_box is None


def test_a_zone_stored_comes_back_and_the_whole_frame_is_no_zone(qapp):
    e = edit(qapp, Session(zone=[60, 80, 260, 280]))
    assert e.viewer.crop_box == (30.0, 40.0, 130.0, 140.0) and e.zone() == [60, 80, 260, 280]
    e.viewer.crop_box = (0.0, 0.0, 300.0, 200.0)
    assert e.zone() is None


def test_the_block_says_when_little_sky_is_left(qapp):
    e = edit(qapp, Session(zone=[60, 80, 260, 280]), got(sky=False))
    assert e.sky_share() == 0.0 and "Gradient" in e.note.text() and "e0a050" in e.note.styleSheet()
    e = edit(qapp, Session(zone=[60, 80, 260, 280]), got(sky=True))
    assert e.sky_share() == 1.0 and "Gradient" not in e.note.text() and cropedit.SKY_MIN > 0


def test_a_crop_after_an_image_waits_for_no_stack_settings():
    """The tester's Crop after an Image: the settings panel stayed on "Loading settings…", waiting for the settings of
    a Stacking its workflow does not have."""
    from types import SimpleNamespace

    from astro_gpu.client.settings import needed_stages
    p = SimpleNamespace(pid=1, opts={}, params={})
    image = SimpleNamespace(all_stages=lambda p: ["image", "render_simple"])
    stack = SimpleNamespace(all_stages=lambda p: ["inventory", "calibrate", "register", "stack", "render_simple"])
    assert needed_stages(image, p, "crop") == {"image"} and needed_stages(stack, p, "crop") == {"stack"}
    # its state is the Image's, which reads its zone (it said "Not computed yet" after a whole run)
    from astro_gpu.client.graphnode import block_state, run_stages
    assert run_stages(image, p, "crop") == ["image"] and run_stages(stack, p, "crop") == ["register"]
    image.state = lambda p, st: "done" if st == "image" else "pending"
    assert block_state(image, p, "crop") == "done"


def test_the_crop_page_of_an_image_row_opens_on_its_file(qapp, tmp_path):
    """The tester's crash: the page of a Crop after an Image asked the inspection service for a reader it did not
    export. The page is built as the window builds it (its picture read by the service's function, as the worker
    calls it), and its zone goes to the Image's stage."""
    import os
    import sys
    from types import SimpleNamespace

    from astropy.io import fits
    from PySide6.QtWidgets import QVBoxLayout, QWidget

    from astro_gpu.client.tune import TuneView
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "graphcore"))
    from fixtures import Doc
    from test_engine_rules import compiled
    from test_points import ok
    f = tmp_path / "m82.fits"
    fits.PrimaryHDU(np.random.default_rng(0).random((300, 400), np.float32)).writeto(f)
    doc = Doc.from_template("several_images")
    r = doc.project.rows[0]
    ok(doc, "set_image_file", block=r.blocks[0], path=str(f))
    ok(doc, "add_block", kind="crop", at={"type": "insert", "row": r.id, "after": r.blocks[0]})
    project, _c = compiled(doc)
    wid = project.workflows[0].id
    changes = []
    s = SimpleNamespace(p=project, paths=[SimpleNamespace(pid=wid)], param_value=lambda p, st, n: None,
                        apply_change=lambda paths, ch: changes.append(ch))
    host = QWidget()
    t = SimpleNamespace(s=s, center=QVBoxLayout(host), _cur=1, _loading=lambda: None, _message=lambda m: None,
                        _need=lambda name, keys, fn, *a: fn(project, *a))
    TuneView.crop_center(t, SimpleNamespace(pid=wid))
    e = t.crop_edit
    assert e.stage == "image" and e.got["size"] == (400, 300)
    e.viewer.crop_box = (10.0, 20.0, 110.0, 220.0)
    e.drawn()
    assert changes[-1] == {"kind": "params", "items": [("image", "zone", [10, 20, 110, 220])]}


def test_the_panel_of_a_crop_says_its_zone(qapp):
    """The tester's Crop after an Image: the settings panel stayed empty. It says the zone kept and where it is
    drawn."""
    from types import SimpleNamespace

    from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

    from astro_gpu.client.panel import Panel
    host = QWidget()
    zone = [[10, 20, 110, 220]]
    fake = SimpleNamespace(s=SimpleNamespace(p=None, param_value=lambda p, st, n: zone[0]), bv=QVBoxLayout(host),
                           group_title=QLabel, tune=True, openTune=None)
    Panel.crop_zone(fake, SimpleNamespace(pid=1))
    texts = " ".join(w.text() for w in host.findChildren(QLabel))
    assert "x 10–110, y 20–220 (100 × 200 px)" in texts and "Draw the zone on the image" in texts
    zone[0] = None
    host2 = QWidget()
    fake.bv = QVBoxLayout(host2)
    Panel.crop_zone(fake, SimpleNamespace(pid=1))
    assert "whole field" in " ".join(w.text() for w in host2.findChildren(QLabel))


def test_the_crop_page_is_built_when_its_frame_comes(qapp):
    """The night test pass: the Crop page stayed on "Reading the results…": the frame came, but only a tab of pictures
    was built again."""
    from collections import OrderedDict
    from types import SimpleNamespace

    from astro_gpu.client.tune import TuneView
    built = []
    t = SimpleNamespace(_asked={"crop": (7, ("crop", ()))}, _data=OrderedDict(), _cur=None, isVisible=lambda: True,
                        pages=SimpleNamespace(currentIndex=lambda: 0), s=SimpleNamespace(sel_step="crop", path="p"),
                        _clear_center=lambda: built.append("cleared"), crop_center=built.append,
                        _remember=lambda: None, _fill=lambda: built.append("fill"))
    TuneView._job_ready(t, "crop", 7, got())
    assert built == ["cleared", "p"]
