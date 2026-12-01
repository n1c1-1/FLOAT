"""Colour calibration: the stars' white balance (one factor per colour), the Gaia spectra on one grid."""
from __future__ import annotations

import numpy as np


def test_spectra_of_two_grids_are_brought_to_one(tmp_path, monkeypatch):
    """The Catalogues step reads spectra of two grids (the 2 nm sampled ones of the extract, the 10 nm ones an earlier
    version cached): one grid, 400-800 nm every 10 nm, for all."""
    from astro_gpu.core import sirilcat, skycache
    from astro_gpu.stages import catalogs
    monkeypatch.setenv("ASTRO_GPU_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(skycache.Path, "home", classmethod(lambda cls: tmp_path / "userhome"))
    monkeypatch.setenv("ASTRO_GPU_GAIA_EXTRACTS", "")
    monkeypatch.setenv("ASTRO_GPU_SIRIL_CATALOGUES", "")
    sirilcat.reset()
    wide = (sirilcat.XP_WAVELENGTHS.astype(float), np.linspace(1, 2, len(sirilcat.XP_WAVELENGTHS)))
    narrow = (catalogs.XP_GRID.copy(), np.linspace(1.1, 1.5, 41))
    skycache.save_npy(skycache.cache_dir() / "xp" / "11.npy", np.stack(wide))
    skycache.save_npy(skycache.cache_dir() / "xp" / "12.npy", np.stack(narrow))

    class Ctx:
        def log(self, *a):
            pass

        def progress(self, *a):
            pass
    rows = catalogs._xp_spectra(Ctx(), np.array([11, 13, 12]), 0.85, 1.0)
    assert rows[1] is None and all(len(r[0]) == 41 for r in (rows[0], rows[2]))
    assert np.allclose(rows[0][1], np.interp(catalogs.XP_GRID, *wide))
    assert np.array_equal(rows[2][1], narrow[1])


def test_the_stars_white_balance_brings_the_white_reference_to_white():
    """SPCC's white balance: a line through the measured against the catalogue colour ratios, evaluated at the white
    reference. Stars whose colours a demosaiced stack pulled towards grey and tinted orange (red x 1.15, blue x 0.9
    at white, as heart's Classic stack) get factors that bring the white reference back to white; exact colours get
    none; a fifth of wild stars does not move it."""
    from astro_gpu.stages.color import star_white_balance
    rng = np.random.default_rng(3)
    n = 2000
    e = np.c_[rng.lognormal(0, 0.25, n), np.ones(n), rng.lognormal(-0.05, 0.3, n)] * rng.uniform(1, 50, (n, 1))
    wb = star_white_balance(e, e)
    assert np.allclose(wb["k"], 1, atol=1e-9) and wb["stars"] == n
    ratio = e / e[:, 1:2]
    m = np.c_[1.15 * ratio[:, 0] ** 0.8, np.ones(n), 0.9 * ratio[:, 2] ** 0.75] * rng.lognormal(0, 0.08, (n, 3))
    m[: n // 5] *= rng.lognormal(0, 1.0, (n // 5, 3))                                      # wild stars
    wb = star_white_balance(m, e)
    assert wb["k"][1] == 1.0
    assert abs(wb["k"][0] * 1.15 - 1) < 0.03 and abs(wb["k"][2] * 0.9 - 1) < 0.03, wb
    assert star_white_balance(m[:10], e[:10])["k"].tolist() == [1.0, 1.0, 1.0]           # too few stars: none


def test_the_white_references_are_the_shipped_spectra_an_average_spiral_galaxy_by_default():
    """The white reference is Siril's: by default its average spiral galaxy, or a G2V star; no blackbody. Integrated on
    the stars' wavelengths like their spectra, the G2V star is near the Sun's colour and the galaxy is warmer (redder,
    about 5200 K): with it as white, a Sun-like star comes out slightly blue and a spiral galaxy white."""
    import colour
    import pytest
    from pydantic import ValidationError

    from astro_gpu.stages.color import WHITE_REFS, XYZ_TO_SRGB, ColorParams, bradford, white_spectrum, white_xyz
    assert ColorParams().white_ref == "spiral_galaxy" and set(WHITE_REFS) == {"spiral_galaxy", "sun"}
    assert "white_temp" not in ColorParams.model_fields
    with pytest.raises(ValidationError):
        ColorParams(white_ref="blackbody")
    lam, f = white_spectrum("spiral_galaxy")
    assert lam[0] < 336 and lam[-1] > 1020 and (f > 0).all()           # it covers the Gaia XP range, in nm
    cct = {r: colour.temperature.xy_to_CCT(colour.XYZ_to_xy(white_xyz(r)), "McCamy 1992") for r in WHITE_REFS}
    assert 5700 < cct["sun"] < 6300, cct
    assert 4900 < cct["spiral_galaxy"] < 5500 and cct["sun"] - cct["spiral_galaxy"] > 500, cct
    w = white_xyz("spiral_galaxy")
    assert abs(w[1] - 1) < 1e-12
    d65 = colour.xy_to_XYZ(colour.CCS_ILLUMINANTS["CIE 1931 2 Degree Standard Observer"]["D65"])
    sun = XYZ_TO_SRGB @ bradford(w, d65) @ white_xyz("sun")
    assert sun[2] > sun[1] > sun[0]                                    # a G2V star, the galaxy white: bluish
    grid10 = np.arange(400.0, 801.0, 10.0)                             # the older 10 nm spectra: their own grid
    assert np.allclose(white_xyz("spiral_galaxy", grid10), w, atol=0.02)


def test_on_a_mono_image_color_stands_aside_and_the_image_passes_on():
    """A mono camera's frames whose session names no filter (the graph greys Color only when its sessions do: a 0.49
    deg field failed at Color, and its Output was skipped): Color ends without failing, before any star count, says
    "not applicable" with the plain reason, and the blocks after it read the image as if it were not there."""
    from types import SimpleNamespace

    from astro_gpu.core.workflow import MONO_NO_COLOUR, NOT_APPLICABLE
    from astro_gpu.stages.color import Color, ColorParams
    from astro_gpu.stages.gradient import image_ops

    class Ctx:
        project = SimpleNamespace(stage=None)
        stage = SimpleNamespace(name="color")

        def __init__(self):
            self.metrics, self.said, self.saved = {"inventory": {"mono": True}, "color": {}}, [], {}

        def has(self, stage):
            return True

        def metric_of(self, stage, key, default=None):
            return self.metrics.get(stage, {}).get(key, default)

        def metric(self, key, value):
            self.metrics[self.stage.name][key] = value

        def log(self, msg, level="info"):
            self.said.append((msg, level))

        def save(self, name, a):
            self.saved[name] = a

    ctx = Ctx()
    Color().run(ctx, ColorParams())
    assert ctx.metrics["color"][NOT_APPLICABLE] == MONO_NO_COLOUR
    assert ctx.said == [(f"not applicable: {MONO_NO_COLOUR}; the image passes on unchanged", "info")]
    assert np.array_equal(ctx.saved["M.npy"], np.eye(3))
    ctx.stage = SimpleNamespace(name="render_simple")
    assert image_ops(ctx) == ["gradient", "deconv", "denoise"]           # the Output reads it without the Color block
    ctx.metrics["color"] = {}
    assert image_ops(ctx) == ["gradient", "deconv", "denoise", "color"]
