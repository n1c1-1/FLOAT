"""A Crop block right after an Image block: the image is cut as it is read (the image stage's zone), before every
other block; the file's plate solution is cut with it."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from fixtures import Doc  # noqa: E402
from test_points import ok, refused_inert  # noqa: E402
from test_engine_rules import compiled, engine_ok  # noqa: E402
from astro_gpu.core import workflow as wf  # noqa: E402
from astro_gpu.graphcore.placement import palette_state  # noqa: E402


def test_the_engine_takes_a_crop_right_after_an_image_only():
    ok_ = wf.with_output([wf.node("crop"), wf.node("astrometry"), wf.node("gradient")], "image")
    assert wf.graph_problem(ok_, "image") is None
    late = wf.with_output([wf.node("astrometry"), wf.node("crop")], "image")
    assert wf.graph_problem(late, "image").template == wf.WHY_CROP_IMAGE
    assert wf.node_implied([], "image") == {"zone": None}                 # the block taken off: the whole image
    assert "zone" not in wf.node_implied([wf.node("crop")], "image")
    assert wf.sequence_chain(ok_, "image")[0] == "image"                    # no stage of its own


def test_the_crop_card_places_after_an_image_and_its_zone_goes_to_the_image_stage():
    doc = Doc.from_template("several_images")
    r = doc.project.rows[0]
    img = r.blocks[0]
    assert palette_state(doc.project, doc.view, "crop") == (True, "")
    ok(doc, "add_block", kind="crop", at={"type": "insert", "row": r.id, "after": img})
    crop = doc.project.rows[0].blocks[1]
    assert doc.project.blocks[crop].kind == "crop"
    ok(doc, "set_flow_param", flow=r.id, stage="image", name="zone", value=[10, 20, 110, 220])
    assert doc.project.blocks[crop].params == {"image": {"zone": [10, 20, 110, 220]}}   # held by the Crop
    p, _c = compiled(doc)
    w = p.workflows[0]
    assert w.params["image"]["zone"] == [10, 20, 110, 220] and w.blocks[0]["block"] == "crop"
    engine_ok(doc)
    # the stack's zone is not the Image's: refused on the Image block itself
    assert refused_inert(doc, "set_param", block=img, stage="image", name="zone", value=[0, 0, 5, 5]) \
        == "Image holds no setting of image.zone"


def test_the_image_stage_cuts_the_zone_and_moves_the_plate_solution(tmp_path):
    from astropy.io import fits
    from astropy.wcs import WCS

    from astro_gpu.core.journal import Journal
    from astro_gpu.core.stage import Context
    from astro_gpu.stages.image import FILE_WCS, ImageSource
    from astro_gpu.stages.align_on import plate_solution
    H, W = 60, 80
    a = np.arange(H * W, dtype=np.float32).reshape(H, W) / (H * W)
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crpix, w.wcs.crval, w.wcs.cdelt = [40.5, 30.5], [148.97, 69.68], [-1e-4, 1e-4]
    hd = w.to_header()
    hd["ROWORDER"] = "TOP-DOWN"
    f = tmp_path / "v.fits"
    fits.PrimaryHDU(a, header=hd).writeto(f)

    class Pr:
        root, logs, scratch = tmp_path, tmp_path / "logs", tmp_path / "scratch"

        def stage_dir(self, s):
            return tmp_path / s

    Pr.logs.mkdir()
    ctx = Context(Pr(), ImageSource(), Journal(Pr.logs), "cpu")
    ImageSource().run(ctx, ImageSource.Params(path=str(f), zone=[10, 5, 50, 45]))
    out = np.load(tmp_path / "image" / "drz_full.npy")
    assert out.shape == (3, 40, 40)
    assert np.allclose(out[0] / 65535, a[5:45, 10:50])
    cut = plate_solution(tmp_path / "image" / FILE_WCS)
    # the same sky at the same pixel of the cut image: its corner (10, 5) in the file
    assert np.allclose(cut.all_pix2world([[0, 0]], 0), w.all_pix2world([[10, 5]], 0))
