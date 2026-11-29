"""A combination's colours made per filter (stages/combine.py, Colours; render/simple.per_filter): each filter stretched
on its own (Rector et al. 2007), then the filters mixed by the recipe's hues or matrix; the default by the recipe; the
Output's render from the filters; the Color block after it doing nothing; Measured left as it was."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from astro_gpu.core.journal import Journal
from astro_gpu.core.stage import Context
from astro_gpu.render.simple import (
    SimpleRenderEngine,
    SimpleSettings,
    filter_curve,
    filter_stats,
    image_stats,
    mtf,
    per_filter,
)
from astro_gpu.stages import combine as C
from astro_gpu.stages import recipes
from tests.test_blocks43 import _output, _Project
from tests.test_combine import _run

H, W = 96, 128


def _field(seed=3):
    """Three filters of very different strength, each a sky with its noise and a nebula of its own shape."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]
    blob = np.exp(-((xx - 64) ** 2 + (yy - 48) ** 2) / (2 * 14.0 ** 2))
    ring = np.exp(-((np.hypot(xx - 64, yy - 48) - 25) ** 2) / (2 * 4.0 ** 2))
    amp = {"SII": (0.02, 0.3 * ring), "Ha": (0.01, 50 * blob + 3 * ring), "OIII": (0.03, 2 * ring)}
    return {r: (sky + a + rng.normal(0, 0.004, (H, W))).astype(np.float32) for r, (sky, a) in amp.items()}


def test_the_default_is_per_filter_with_a_narrow_band_filter_and_measured_for_broadband():
    got = {k: C.colours_of(None, recipes.legacy_spec(k)) for k in ("sho", "ho", "rgb", "lrgb")}
    assert got == {"sho": "per_filter", "ho": "per_filter", "rgb": "mix", "lrgb": "mix"}
    shipped, _bad = recipes.available()
    assert C.colours_of(None, shipped["hargb"]) == "per_filter"                 # the H-alpha's continuum taken off
    assert C.colours_of(None, shipped["hoo"]) == "per_filter"
    p = C.CombineRGB.Params(colours="per_filter")
    assert C.colours_of(p, recipes.legacy_spec("rgb")) == "per_filter"         # the user's choice
    assert C.colours_of(C.CombineLRGB.Params(colours="per_filter"), recipes.legacy_spec("lrgb")) == "mix"
    assert C.per_filter_problem(recipes.legacy_spec("lrgb")) == "lightness"   # lightness and colour: no mix to stretch


def test_each_filter_has_its_own_curve_its_sky_at_the_sky_setting():
    f = _field()
    planes = np.stack([f[r] for r in ("SII", "Ha", "OIII")])
    st = filter_stats(planes, np.ones((H, W), bool))
    s = SimpleSettings()
    for k, a in enumerate(planes):
        b, hi, m, sky = filter_curve(st[k], s)
        assert b == pytest.approx(st[k]["median"] - 2.8 * st[k]["mad"])
        assert hi == pytest.approx(st[k]["p99995"])
        assert float(mtf((st[k]["median"] - b) / (hi - b), m)) == pytest.approx(s.sky, abs=1e-6)  # its median sky
        y = mtf(np.clip((a - b) / (hi - b), 0, 1), m)                         # at the target, every filter
        assert float(np.median(y)) == pytest.approx(s.sky, abs=0.01)
        assert sky < s.sky                                # its sky's mean: the noise through a concave curve
    b2, hi2, m2, _sky = filter_curve(st[0], s, {"stretch": 2.0})
    assert float(mtf((st[0]["median"] - b2) / (hi2 - b2), m2)) == pytest.approx(2 * s.sky, abs=1e-6)   # x 2
    b3, _hi, _m, sky3 = filter_curve(dict(st[0]), s, {"black": 1.0})
    assert b3 > b2 and sky3 < _sky                                            # Black: its black point raised


def test_equal_filters_through_balanced_hues_give_a_grey_and_the_sky_is_neutral_whatever_the_matrix():
    rng = np.random.default_rng(1)
    one = (0.01 + rng.gamma(0.5, 0.01, (H, W))).astype(np.float32)
    planes = torch.from_numpy(np.stack([one, one, one]))
    st = filter_stats(planes.numpy(), np.ones((H, W), bool))
    y = per_filter(planes, st, C.hue_palette(C.HUBBLE_HUES), SimpleSettings()).numpy()
    assert np.abs(y - y[1:2]).max() < 1e-5                                    # equal filters: grey
    # a line added to a broadband filter (HaRGB: red = R + Ha): the sky stays one grey
    yy, xx = np.mgrid[0:H, 0:W]
    blob = np.exp(-((xx - 64) ** 2 + (yy - 48) ** 2) / (2 * 4.0 ** 2))
    planes = torch.from_numpy(np.stack([(0.02 + a * blob + rng.normal(0, n, (H, W))).astype(np.float32)
                                        for a, n in ((0.5, 1e-3), (0.2, 2e-3), (9.0, 4e-3))]))   # R, G, a line
    st = filter_stats(planes.numpy(), np.ones((H, W), bool))
    mat = [[1, 0, 1.0], [0, 1, 0.35], [0, 0, 0]]
    y = per_filter(planes, st, mat, SimpleSettings()).numpy()
    sky = y[:, :10, :10].reshape(3, -1).mean(1)
    assert np.abs(sky - sky.mean()).max() < 0.01 and 0.15 < sky.mean() < 0.25    # one grey, near the Sky setting
    assert y[0, 48, 64] > y[1, 48, 64] > y[2, 48, 64]                         # the line reddens the blob


def test_a_weak_filter_shows_its_own_structure_where_one_stretch_of_the_mix_leaves_it_faint():
    """The point of the method: the S II (weak) and O III ring keep their weight against a strong H-alpha blob."""
    f = _field()
    roles = ("SII", "Ha", "OIII")
    planes = np.stack([f[r] for r in roles])
    mat = np.asarray(C.hue_palette((0.0, 120.0, 240.0)))                       # each filter in its own channel
    st = filter_stats(planes, np.ones((H, W), bool))
    pf = per_filter(torch.from_numpy(planes), st, mat, SimpleSettings()).numpy()
    x = np.tensordot(mat, planes, 1).astype(np.float32)
    ms = SimpleRenderEngine.tone(torch.from_numpy(x), image_stats(x, np.ones((H, W), bool)),
                                 SimpleSettings(keep_colours=1.0), True).numpy()
    ring = (slice(48 - 2, 48 + 3), slice(64 + 23, 64 + 28))
    assert pf[2][ring].mean() > 2 * ms[2][ring].mean()                         # the O III ring shows


def _sho_inputs(tmp_path):
    f = _field()
    ins = []
    for r, a in f.items():
        _output(tmp_path / r, np.repeat(a[None], 3, 0))
        ins.append({"role": r, "channel": "L", "dir": str(tmp_path / r), "pid": 1})
    return ins


def _render(tmp_path, out, stages=("combine_sho",)):
    from astro_gpu.stages.render_simple import RenderSimple, RenderSimpleParams
    rend = tmp_path / ("render_" + out.name)
    pr = _Project(tmp_path, {"stack": out, "render_simple": rend}, [*stages, "render_simple"])
    st = RenderSimple()
    st.run(Context(pr, st, Journal(pr.logs), "cpu"), RenderSimpleParams())
    return rend


def test_the_output_of_a_per_filter_combination_is_rendered_from_its_filters(tmp_path):
    ins = _sho_inputs(tmp_path)
    p = C.CombineSHO.Params(inputs=ins, weights={"OIII": 0.5}, stretches={"SII": {"black": 0.0, "stretch": 1.5}})
    out = _run(tmp_path, C.CombineSHO, p, "pf")
    meta = json.loads((out / "drz_meta.json").read_text(encoding="utf-8"))
    assert meta["colours"] == "per_filter" and meta["mix"]["roles"] == list(C.CombineSHO.ports)
    pal = np.asarray(C.hue_palette(C.HUBBLE_HUES))
    assert np.allclose(meta["mix"]["matrix"], pal * [1, 1, 0.5], atol=1e-6)    # the weights after the stretch
    rend = _render(tmp_path, out)
    prep = json.loads((rend / "prep_simple.json").read_text(encoding="utf-8"))
    planes = np.load(rend / "filters.npy")
    roles, want, valid = C.run_filters(out)
    assert np.array_equal(planes, want)
    eng = SimpleRenderEngine(rend, device="cpu")
    got = eng.render(SimpleSettings(), 1.0).final.numpy()
    y = per_filter(torch.from_numpy(planes), prep["filters"]["stats"], prep["filters"]["matrix"], SimpleSettings(),
                   prep["filters"]["adjust"], roles)
    assert np.abs(got - SimpleRenderEngine.finish(y, SimpleSettings()).numpy() * valid).max() < 1e-6
    measured = _run(tmp_path, C.CombineSHO, C.CombineSHO.Params(inputs=ins, colours="mix"), "ms")
    assert "colours" not in json.loads((measured / "drz_meta.json").read_text(encoding="utf-8"))
    assert not (_render(tmp_path, measured) / "filters.npy").exists()


def test_measured_renders_as_before_pixel_for_pixel(tmp_path):
    """Colours Measured: the Output's render is the automatic stretch of the mix, unchanged (``tone`` on the mix)."""
    out = _run(tmp_path, C.CombineSHO, C.CombineSHO.Params(inputs=_sho_inputs(tmp_path), colours="mix"), "ms")
    rend = _render(tmp_path, out)
    prep = json.loads((rend / "prep_simple.json").read_text(encoding="utf-8"))
    assert "filters" not in prep
    x = torch.from_numpy(np.load(rend / "lin.npy"))
    for s in (SimpleSettings(), SimpleSettings(sky=0.15, contrast=0.3, faint=1.0)):
        got = SimpleRenderEngine(rend, device="cpu").render(s, 1.0).final
        want = SimpleRenderEngine.tone(x, {**prep["stats"], "stretched": False}, s, True)
        want[:, ~torch.from_numpy(np.load(rend / "valid.npy"))] = 0
        assert torch.equal(got, want)


def test_a_colour_block_after_a_per_filter_combination_does_nothing_and_says_why(tmp_path):
    from astro_gpu.stages.color import PER_FILTER, Color, ColorParams
    out = _run(tmp_path, C.CombineSHO, C.CombineSHO.Params(inputs=_sho_inputs(tmp_path)), "pf")
    pr = _Project(tmp_path, {"stack": out, "color": tmp_path / "color"}, ["combine_sho", "color"])
    st = Color()
    ctx = Context(pr, st, Journal(pr.logs), "cpu")
    said = []
    log = ctx.log
    ctx.log = lambda msg, level="info": (said.append(msg), log(msg, level))[1]
    st.run(ctx, ColorParams())
    assert np.array_equal(np.load(tmp_path / "color" / "M.npy"), np.eye(3))
    assert ctx.metrics.get("per_filter") is True and PER_FILTER in said


def _pf_folder(d, planes, mat, roles, stats_of=None):
    """A render_simple folder of a combination whose colours are per filter (its mix, its filters, their statistics)."""
    from astro_gpu.render.simple import FLOOR_BOX
    d.mkdir()
    valid = np.ones(planes.shape[1:], bool)
    lin = np.tensordot(np.asarray(mat, np.float32), planes, 1).astype(np.float32)
    np.save(d / "lin.npy", lin)
    np.save(d / "filters.npy", planes.astype(np.float32))
    np.save(d / "valid.npy", valid)
    (d / "prep_simple.json").write_text(json.dumps(
        {"M": np.eye(3).tolist(), "crop": [0, planes.shape[2], 0, planes.shape[1]], "drizzle_scale": 1.0,
         "linked": True, "stats": image_stats(lin, valid),
         "filters": {"roles": roles, "matrix": np.asarray(mat).tolist(), "adjust": {},
                     "stats": filter_stats(planes, valid, FLOOR_BOX)}}), encoding="utf-8")
    return d


def test_the_stars_of_a_per_filter_combination_go_through_each_filter_s_curve(tmp_path):
    """The stars' combination of a per-filter combination (render/stars.CombinedStarsEngine): each filter's stars
    through that filter's curve of the whole image, then the stars' mix: a star in the O III alone keeps the O III's
    hue, as the nebula of its filter does."""
    from astro_gpu.render.stars import CombinedStarsEngine, StarSettings
    roles = ["SII", "Ha", "OIII"]
    f = _field()
    sl = np.stack([f[r] for r in roles])
    st = np.zeros_like(sl)
    st[2, 20:23, 20:23] = 5.0                                 # a star in the O III alone
    st[:, 60:63, 90:93] = 5.0                                 # one in every filter
    pal = C.hue_palette(C.HUBBLE_HUES)
    starless = _pf_folder(tmp_path / "starless", sl, pal, roles)
    stars = _pf_folder(tmp_path / "stars", st, pal, roles)
    eng = CombinedStarsEngine(stars, starless, device="cpu")
    assert eng._fstats is not None
    s = StarSettings(star_size=0.0, star_saturation=1.0)
    y = eng.render(s, 1.0, part="stars").final.numpy()
    col = np.asarray(pal)[:, 2] / np.asarray(pal)[:, 2].max()
    assert np.allclose(y[:, 21, 21] / y[:, 21, 21].max(), col, atol=0.02)     # the O III's own hue
    assert y[2, 21, 21] > y[0, 21, 21]
    assert y[:, 61, 91].min() > 0.6          # in every filter: bright in all three (each through its own curve)


def test_a_line_added_to_broadband_filters_is_its_own_layer_in_screen():
    """HaRGB per filter: the line (its continuum taken off) is a layer of its own, its black at its sky (its negative
    values at 0), its colour its column (red and its H-beta share), over the broadband picture in Screen: a white disk
    where the line is absent or negative stays white, the line's region turns its colour, the sky stays grey."""
    rng = np.random.default_rng(2)
    yy, xx = np.mgrid[0:H, 0:W]
    disk = np.exp(-((xx - 40) ** 2 + (yy - 48) ** 2) / (2 * 6.0 ** 2))
    wind = np.exp(-((xx - 95) ** 2 + (yy - 48) ** 2) / (2 * 5.0 ** 2))
    bb = [(0.02 + a * disk + rng.normal(0, 1e-3, (H, W))).astype(np.float32) for a in (0.5, 0.4, 0.3)]
    line = (2.0 * wind - 0.3 * disk + rng.normal(0, 1e-3, (H, W))).astype(np.float32)   # over-subtracted in the disk
    planes = torch.from_numpy(np.stack(bb + [line]))
    roles = ["R", "G", "B", "Ha"]
    st = filter_stats(planes.numpy(), np.ones((H, W), bool))
    mat = [[1, 0, 0, 1.0], [0, 1, 0, 0.28], [0, 0, 1, 0]]
    y = per_filter(planes, st, mat, SimpleSettings(), roles=roles, lines=("Ha",)).numpy()
    added = per_filter(planes, st, mat, SimpleSettings(), roles=roles).numpy()   # the line added in the matrix
    sky = y[:, :10, :10].reshape(3, -1).mean(1)
    # the sky: the broadband filters' grey, warmed by the line's noise above its sky (the black point at the sky: half
    # of its noise shows, in the line's colour); its Black at 1 (three noise widths above the sky) hides it
    assert sky[1] - sky[2] < 0.03 and 0.01 < sky[0] - sky[2] < 0.05
    calm = per_filter(planes, st, mat, SimpleSettings(), {"Ha": {"black": 1.0, "stretch": 1.0}}, roles,
                      lines=("Ha",)).numpy()[:, :10, :10].reshape(3, -1).mean(1)
    assert np.abs(calm - calm.mean()).max() < 0.012
    core = y[:, 48, 40]
    assert core.min() > 0.8 and core.max() - core.min() < 0.05                 # the disk white, no red taken off
    assert added[0, 48, 40] < added[2, 48, 40] - 0.05                           # (added: its negative line takes red)
    w = y[:, 48, 95]
    assert w[0] > 0.9 and w[2] < 0.5 and w[0] > w[1] > w[2]                     # the line: red, some green (H-beta)


def test_the_editor_s_applied_picture_reads_the_result_s_filters_reduced_never_whole(tmp_path, monkeypatch):
    """The combination's editor shows a per-filter result as its Output renders it, from its filters reduced by k: each
    input read by bands of its file (client/combineedit.reduce_mean), its balance's maps applied to the block means.
    The picture is the one made from the whole filters (stages/combine.run_filters, then reduced), and no band read is
    the whole image (on a large result, the whole filters took several times the image in memory)."""
    from astro_gpu.client import combineedit as ce
    out = _run(tmp_path, C.CombineSHO, C.CombineSHO.Params(inputs=_sho_inputs(tmp_path)), "pf")
    meta = json.loads((out / "drz_meta.json").read_text(encoding="utf-8"))
    k = 2
    roles, planes, valid = C.run_filters(out)
    want = ce.filters_render({r: ce.reduce_mean(planes[i], k) for i, r in enumerate(roles)},
                             ce.reduce_mean(valid.astype(np.float32), k) > 0.999, meta["mix"], k)
    monkeypatch.setattr(ce, "BAND_ROWS", 16)                       # bands of 16 rows on an image of 96
    seen = []
    reduce = ce.reduce_mean

    def spy(a, kk):
        seen.append(a.shape)
        return reduce(a, kk)
    monkeypatch.setattr(ce, "reduce_mean", spy)
    got = ce.applied_small(str(out), k)["img"]
    assert np.abs(got - want).max() < 1e-5
    assert seen and all(s == (H, W) for s in seen)                 # each channel and coverage, read by bands
    monkeypatch.setattr(ce, "reduce_mean", reduce)
    bands = []
    real = np.asarray

    def counted(a, *args, **kw):
        r = real(a, *args, **kw)
        if isinstance(a, np.memmap):
            bands.append(r.shape)
        return r
    monkeypatch.setattr(ce.np, "asarray", counted)
    ce.reduced_filters(meta, k)
    monkeypatch.setattr(ce.np, "asarray", real)
    assert bands and max(b[0] for b in bands) <= 16                # never more than a band of the files at a time
