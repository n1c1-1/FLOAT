"""A Crop block right after an Image block: the image is cut as it is read (the image stage's zone), before every
other block; the file's plate solution is cut with it."""
import os
import sys

import numpy as np
import pytest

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
    from astro_gpu.graphcore.rules import summary
    assert summary(doc.project, crop) == "zone 100 × 200 px"          # its line on the graph (was "whole field")
    p, _c = compiled(doc)
    w = p.workflows[0]
    assert w.params["image"]["zone"] == [10, 20, 110, 220] and w.blocks[0]["block"] == "crop"
    engine_ok(doc)
    # the stack's zone is not the Image's: refused on the Image block itself
    assert refused_inert(doc, "set_param", block=img, stage="image", name="zone", value=[0, 0, 5, 5]) \
        == "Image holds no setting of image.zone"


def test_a_crop_goes_on_an_image_row_aligned_on_another_before_its_align_on():
    """The tester's row with an Align on: the Crop was refused ("one Crop per workflow", then "Crop comes right after
    the Image"), the Align on holding the place after the Image. The image is cut, then aligned."""
    doc = Doc.from_template("several_images")
    r0, r1 = doc.project.rows[0], doc.project.rows[1]
    ok(doc, "set_align", row=r1.id, ref=r0.id)
    ok(doc, "add_block", kind="crop", at={"type": "insert", "row": r1.id, "after": r1.blocks[0]})
    p, _c = compiled(doc)
    w = next(w for w in p.workflows if w.name == r1.name)
    assert [n["block"] for n in w.blocks] == ["crop", "align_on", "output"]
    engine_ok(doc)


def test_an_image_file_in_its_own_units_has_its_brightest_value_for_full_scale(tmp_path):
    """The tester's HaRGB of a mosaic in electrons per second (values to ~500): its full scale was 1, so the
    combination's saturation cut (0.875 of it) left only the faintest stars to measure the continuum (124, then 70,
    the same median), and its linear match fitted the sky alone. The Image block writes its full scale; the
    combination reads it."""
    import json

    from astro_gpu.core.journal import Journal
    from astro_gpu.core.stage import Context
    from astro_gpu.core.store import Keys, Store
    from astro_gpu.stages.image import ImageSource
    from astropy.io import fits

    class Pr:
        root, logs, scratch = tmp_path, tmp_path / "logs", tmp_path / "scratch"

        def stage_dir(self, s):
            return tmp_path / s

    Pr.logs.mkdir()
    for name, top in (("e.fits", 500.0), ("u.fits", 0.8)):
        f = tmp_path / name
        fits.PrimaryHDU(np.linspace(0, top, 60 * 80, dtype=np.float32).reshape(60, 80)).writeto(f)
        ctx = Context(Pr(), ImageSource(), Journal(Pr.logs), "cpu")
        ImageSource().run(ctx, ImageSource.Params(path=str(f)))
        meta = json.loads((tmp_path / "image" / "drz_meta.json").read_text())
        assert meta["full_scale"] == pytest.approx(500.0 if top > 1.5 else 65535.0)
    doc = Doc.from_template("several_images")
    ok(doc, "set_image_file", block=doc.project.rows[0].blocks[0], path=str(tmp_path / "e.fits"))
    p, _c = compiled(doc)
    p.root = tmp_path / "proj"
    k = Keys(p)
    w = p.workflows[0]
    d = Store(p.root).dir("image", k.key(w, "image"))
    d.mkdir(parents=True)
    (d / "drz_meta.json").write_text(json.dumps({"full_scale": 500.0}))
    assert k.full_scale(w.id) == 500.0
    assert Keys(p).full_scale(p.workflows[1].id) == 1.0                     # not computed: as before


def _fits(path, crpix=(40.5, 30.5), shape=(60, 80)):
    from astropy.io import fits
    from astropy.wcs import WCS
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crpix, w.wcs.crval, w.wcs.cdelt = list(crpix), [148.97, 69.68], [-1e-4, 1e-4]
    fits.PrimaryHDU(np.random.default_rng(1).random(shape, np.float32), header=w.to_header()).writeto(path)
    return str(path)


def test_images_on_one_plate_grid_are_combined_without_align_on_and_their_crop_counts(tmp_path):
    """A mosaic's filters drizzled onto one frame (same size, same plate solution within a fraction of a pixel) are
    one grid: the combination takes them as they are; cropped, the same zone on each keeps them on one grid."""
    from astro_gpu.stages.combine import grid_problem
    from astro_gpu.stages.image import sky_grid
    b, v = _fits(tmp_path / "b.fits"), _fits(tmp_path / "v.fits", crpix=(40.52, 30.5))     # 0.02 px apart
    off = _fits(tmp_path / "i.fits", crpix=(41.5, 30.5))                                    # one pixel apart
    ports = ("R", "G", "B")

    def problem(*grids):
        return grid_problem([{"role": r, "grid": g} for r, g in zip(ports, grids)], ports)
    assert sky_grid(b)[:3] == ["sky", 80, 60] and sky_grid(b, [10, 5, 50, 45])[:3] == ["sky", 40, 40]
    assert problem(sky_grid(b), sky_grid(v)) == ""
    assert problem(sky_grid(b), sky_grid(v), sky_grid(off)) == \
        "B is not on the grid of R: place Align on after its Image"        # an Image row: no Stacking to name
    assert problem(["frames", "k", 1, None], ["frames", "j", 1, None]) == \
        "G is not on the grid of R: place Align on after its Stacking"
    z = [10, 5, 50, 45]
    assert problem(sky_grid(b, z), sky_grid(v, z)) == ""
    assert problem(sky_grid(b, z), sky_grid(v)) != ""                                  # one cropped, one not
    assert problem(sky_grid(b, z), sky_grid(v, [11, 5, 51, 45])) != ""                 # the same size, moved
    assert sky_grid(tmp_path / "none.tif") is None


def test_a_file_stored_bottom_up_gives_its_solution_in_the_pixels_of_the_image_read_top_row_first(tmp_path):
    from astropy.io import fits

    from astro_gpu.core.wcsread import wcs_of
    from astro_gpu.stages.image import image_plate
    f = _fits(tmp_path / "up.fits", crpix=(20.5, 10.5))            # no ROWORDER: stored bottom up (FITS standard)
    w = wcs_of(fits.getheader(f))
    H = 60
    top = image_plate(f)
    for x, r in ((0, 0), (79, 0), (33, 47)):                   # row r of the image = row H-1-r of the file
        assert np.allclose(top.all_pix2world([[x, r]], 0), w.all_pix2world([[x, H - 1 - r]], 0))
    cut = image_plate(f, [10, 5, 50, 45])
    assert np.allclose(cut.all_pix2world([[0, 0]], 0), w.all_pix2world([[10, H - 1 - 5]], 0))


def test_astrometry_takes_the_solution_of_the_image_file(tmp_path):
    from astropy.io import fits

    from astro_gpu.core.journal import Journal
    from astro_gpu.core.stage import Context
    from astro_gpu.stages.astrometry import Astrometry
    from astro_gpu.stages.image import FILE_WCS, image_plate
    (tmp_path / "image").mkdir()
    (tmp_path / "astrometry").mkdir()
    np.save(tmp_path / "image" / "drz_full.npy", np.zeros((3, 60, 80), np.float32))
    w = image_plate(_fits(tmp_path / "f.fits"))
    fits.PrimaryHDU(header=w.to_header(relax=True)).writeto(tmp_path / "image" / FILE_WCS)

    class Pr:
        root, logs, scratch = tmp_path, tmp_path / "logs", tmp_path / "scratch"

        def stage_dir(self, s):
            return tmp_path / ("image" if s == "stack" else s)

    Pr.logs.mkdir()
    ctx = Context(Pr(), Astrometry(), Journal(Pr.logs), "cpu")
    ctx.load = lambda st, name, mmap=False: np.load(Pr().stage_dir(st) / name, mmap_mode="r" if mmap else None)
    assert Astrometry._from_file(ctx)
    from astro_gpu.core.wcsread import wcs_of
    got = wcs_of(tmp_path / "astrometry" / "wcs.fits")
    assert np.allclose(got.all_pix2world([[0, 0], [79, 59]], 0), w.all_pix2world([[0, 0], [79, 59]], 0))


def test_a_file_solution_off_the_gaia_frame_is_moved_onto_it(tmp_path, monkeypatch):
    """The tester's M82 crop: the mosaic's solution is 0.84" off Gaia (17 of its 0.05" pixels); the check, which
    looked for a star within 3 px, found none of the 4 Gaia stars. Matched within 2", the 4 agree on one offset and
    the solution is moved by it."""
    from astropy.coordinates import SkyCoord
    from astropy.io import fits

    from astro_gpu.core.journal import Journal
    from astro_gpu.core.stage import Context
    from astro_gpu.core.wcsread import wcs_of
    from astro_gpu.stages import astrometry as ast
    from astro_gpu.stages.image import FILE_WCS, image_plate
    for d in ("image", "astrometry"):
        (tmp_path / d).mkdir()
    np.save(tmp_path / "image" / "drz_full.npy", np.zeros((3, 300, 400), np.float32))
    w = image_plate(_fits(tmp_path / "f.fits", crpix=(200.5, 150.5), shape=(300, 400)))
    w.wcs.cdelt = [-0.05 / 3600, 0.05 / 3600]
    fits.PrimaryHDU(header=w.to_header(relax=True)).writeto(tmp_path / "image" / FILE_WCS)
    gaia = np.array([[50.0, 60], [120, 200], [250, 100], [330, 240]])
    sky = w.pixel_to_world(gaia[:, 0], gaia[:, 1])
    found = np.zeros(4, dtype=[("x", float), ("y", float), ("flux", float), ("flag", int)])
    found["x"], found["y"], found["flux"] = gaia[:, 0] + 14, gaia[:, 1] - 9, [4, 3, 2, 1]
    monkeypatch.setattr(ast, "gaia_bright", lambda *a, **k: (SkyCoord(sky.ra, sky.dec), np.array([10, 12, 14, 15])))
    monkeypatch.setattr(ast, "detect", lambda g: found)

    class Pr:
        root, logs, scratch = tmp_path, tmp_path / "logs", tmp_path / "scratch"

        def stage_dir(self, s):
            return tmp_path / ("image" if s == "stack" else s)

    Pr.logs.mkdir()
    ctx = Context(Pr(), ast.Astrometry(), Journal(Pr.logs), "cpu")
    ctx.load = lambda st, name, mmap=False: np.load(Pr().stage_dir(st) / name)
    assert ast.Astrometry._from_file(ctx)
    got = wcs_of(tmp_path / "astrometry" / "wcs.fits")
    x, y = got.world_to_pixel(sky)
    assert np.allclose(x, gaia[:, 0] + 14, atol=0.01) and np.allclose(y, gaia[:, 1] - 9, atol=0.01)
    # a result made before the move is of an earlier version: the block says so and offers Recompute (the tester's
    # 0-of-4 result stayed "up to date": the change had not raised the version); the keys' label stays frozen
    from astro_gpu.core.store import recorded_version
    assert recorded_version({"algorithm_version": "6"}) != ast.Astrometry.version == "7"
    assert ast.Astrometry.key_label == "5"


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
