"""A small field solved by its image file's own plate solution may hold few Gaia stars: the catalogue says so and goes
on (the Color block judges them and takes its fallback), instead of failing as for a solution it doubts, which stopped
the combination and every block after it (the tester's HaRGB of a mosaic's filters: 4 stars in its crop)."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from astro_gpu.core.stage import StageError
from astro_gpu.stages import catalogs as cat
from astro_gpu.stages.image import FILE_WCS


def _ctx(tmp_path, from_file):
    for d in ("stack", "astrometry", "catalogs"):
        (tmp_path / d).mkdir()
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crpix, w.wcs.crval, w.wcs.cdelt = [200, 150], [148.97, 69.68], [-0.05 / 3600, 0.05 / 3600]
    fits.PrimaryHDU(header=w.to_header()).writeto(tmp_path / "astrometry" / "wcs.fits")
    if from_file:
        fits.PrimaryHDU(header=w.to_header()).writeto(tmp_path / "stack" / FILE_WCS)
    (tmp_path / "stack" / "drz_meta.json").write_text(json.dumps({"width": 400, "height": 300}))
    said = []
    return SimpleNamespace(
        project=SimpleNamespace(stage_dir=lambda s: tmp_path / s),
        metric_of=lambda st, k: {"scale_arcsec": 0.05}.get(k),
        input=lambda st, name: tmp_path / st / name,
        load_json=lambda st, name: json.loads((tmp_path / st / name).read_text()),
        out=lambda name: tmp_path / "catalogs" / name, log=lambda m, *a: said.append(m),
        metric=lambda *a: None, progress=lambda *a: None), said, w


def _four_stars(w):
    sky = w.pixel_to_world(np.array([50.0, 120, 250, 330]), np.array([60.0, 200, 100, 240]))
    return {"RA_ICRS": sky.ra.deg, "DE_ICRS": sky.dec.deg, "Gmag": np.array([10.0, 12, 14, 15]),
            "pmRA": np.zeros(4), "pmDE": np.zeros(4), "Source": -np.arange(1, 5), "BPmag": np.full(4, np.nan),
            "RPmag": np.full(4, np.nan), "XPsamp": np.zeros(4)}


@pytest.mark.parametrize("from_file", [True, False])
def test_few_gaia_stars_on_a_file_solution_go_on_and_on_a_solve_stop(tmp_path, monkeypatch, from_file):
    ctx, said, w = _ctx(tmp_path, from_file)
    monkeypatch.setattr(cat, "_bright_stars", lambda *a, **k: _four_stars(w))
    monkeypatch.setattr(cat, "_bright_missing", lambda *a, **k: None)
    monkeypatch.setattr(cat, "_xp_spectra", lambda ctx, sources, *a: [None] * len(sources))
    if from_file:
        cat.Catalogs().run(ctx, cat.CatalogsParams())
        assert any("few Gaia stars in this field (4" in m for m in said)
        assert (tmp_path / "catalogs" / "gaia_xp.npz").is_file()
    else:
        with pytest.raises(StageError, match="probably wrong"):
            cat.Catalogs().run(ctx, cat.CatalogsParams())
