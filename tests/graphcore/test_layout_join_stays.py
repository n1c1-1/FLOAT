"""A combination does not move while its inputs are wired one by one: a drag to its next port lands where it was
drawn (placed at the barycentre of its inputs, it slid down at each wire and the next drag missed its port)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from fixtures import Doc, _ok  # noqa: E402
from astro_gpu.graphcore.layout import layout  # noqa: E402
from astro_gpu.graphcore.model import Index, in_ports  # noqa: E402


def _wired_one_by_one(order):
    doc = Doc.from_template("blank")
    for _i in range(4):
        _ok(doc, "add_row", kind="image")
    rows = [r.id for r in doc.project.rows]
    _ok(doc, "add_block", kind="combine", at={"type": "comp"})
    j = doc.project.rows[-1].blocks[0]
    _ok(doc, "set_combination_type", block=j, type="hargb")
    names = in_ports(doc.project.blocks[j])
    assert len(names) == 4, names
    ix = Index(doc.project)
    boxes = [layout(doc.project, doc.view).boxes[j]]
    for k in order:
        _ok(doc, "wire", src=ix.row[rows[k]].blocks[-1], src_port="image", dst=j, dst_port=names[k])
        boxes.append(layout(doc.project, doc.view).boxes[j])
    return [(b.x, b.y) for b in boxes]


def test_a_combination_stays_put_while_its_ports_are_wired():
    for order in ([0, 1, 2, 3], [3, 2, 1, 0], [2, 0, 3, 1]):
        at = _wired_one_by_one(order)
        assert len(set(at)) == 1, (order, at)
