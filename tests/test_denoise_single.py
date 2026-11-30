"""Issue #174: Denoise on a single image (the Image block's: no half-stacks). Pretrained only, the noise measured on the
image, the dither check skipped with a note in the log, Adapted refused with its reason; Denoise is placeable after an
Image (linear), not after a stretched one. A project of a workflow with the graph [Image, Denoise, Output]."""
from __future__ import annotations

import json

import numpy as np
import pytest
from astropy.io import fits

from astro_gpu.core import project2
from astro_gpu.core import workflow as wfl
from astro_gpu.core.journal import Journal
from astro_gpu.core.stage import Context, StageError
from astro_gpu.core.store import Keys, Store, StoreProject
from astro_gpu.stages import denoise as dn
from astro_gpu.stages.image import ImageSource

H, W = 224, 256


def noisy_image(sigma=0.004):
    rng = np.random.default_rng(5)
    a = 0.03 + sigma * rng.standard_normal((3, H, W)).astype(np.float32)
    yy, xx = np.mgrid[:H, :W]
    for _ in range(25):
        y0, x0 = rng.integers(10, H - 10), rng.integers(10, W - 10)
        a += rng.uniform(0.1, 0.6) * np.exp(-((yy - y0) ** 2 + (xx - x0) ** 2) / 4.0)
    return np.clip(a, 0, 1).astype(np.float32)


@pytest.fixture
def project(tmp_path):
    fits.PrimaryHDU(noisy_image()).writeto(tmp_path / "img.fits")
    p = project2.create(tmp_path / "p", "p")
    w = p.add_workflow("img", wfl.TEMPLATES["Classic stack"])
    w.source = {"path": str(tmp_path / "img.fits"), "stretched": False}
    w.blocks = [wfl.node("denoise", "pretrained"), wfl.node("output")]
    return p, w


def run(keys, store, wf, stage, obj, **over):
    sp = StoreProject(keys, wf, stage)
    ctx = Context(sp, obj, Journal(sp.logs), "cpu")
    values = {**keys.overrides(wf, stage), **over}
    obj.run(ctx, type(obj).Params(**values))
    done = store.dir(stage, keys.key(wf, stage))
    sp.own_dir().rename(done)
    (done / "manifest.json").write_text(json.dumps({"status": "done", "key": keys.key(wf, stage)}))
    return done


def test_a_single_image_is_denoised_with_its_own_noise_and_says_the_dither_check_is_skipped(project):
    p, w = project
    keys, store = Keys(p), Store(p.root)
    assert keys.chain(w.id)[:2] == ["image", "denoise"]
    run(keys, store, w.id, "image", ImageSource())
    done = run(keys, store, w.id, "denoise", dn.Denoise())
    out = np.load(done / "n2n_full.npy")
    assert out.shape == (3, H, W) and np.isfinite(out).all()
    metrics = {}
    log = (next(done.parent.parent.glob("**/*.log"), None) or done).name        # (the journal is read below)
    sp_logs = list(p.root.rglob("*.log")) + list(p.root.rglob("*.jsonl"))
    text = "\n".join(f.read_text(encoding="utf-8", errors="ignore") for f in sp_logs)
    assert "dither check is skipped" in text
    img = np.load(store.dir("image", keys.key(w.id, "image")) / "drz_full.npy")
    assert dn._noise(out[1]) < 0.8 * dn._noise(img[1])                      # the noise measured on the image: reduced


def test_adapted_is_refused_on_a_single_image_with_its_reason(project):
    p, w = project
    keys, store = Keys(p), Store(p.root)
    run(keys, store, w.id, "image", ImageSource())
    with pytest.raises(StageError) as e:
        run(keys, store, w.id, "denoise", dn.Denoise(), method="adapted")
    assert dn.WHY_NO_ADAPTED in str(e.value)


def test_denoise_is_placeable_after_a_linear_image_not_a_stretched_one():
    img = [wfl.node("output")]
    assert wfl.palette_problem(img, "image", "denoise") is None
    assert wfl.palette_problem(img, "stretched", "denoise") is not None
    assert wfl.palette_problem(img, "image", "deconv").template == wfl.WHY_HALVES      # still needs half-stacks


def test_a_stack_of_frames_keeps_its_denoise_untouched():
    """The single-image path is chosen by the stack's metadata only (source "image"): a stack's is not."""
    class Ctx:
        def load_json(self, st, name):
            return {"scale": 2.0, "source": "frames"}
    assert not dn.single_image(Ctx())


def test_an_uncovered_band_is_not_spread_over_the_covered_rows_and_stays_uncovered(tmp_path):
    """An aligned filter's stack has rows no frame covers (0, weight 0) where Align on had no data: the network saw the
    step from the sky to 0 and spread it over the covered rows next to it (NGC 6946's G: two rows at 19 and 58 times the
    sky noise, a line on the combination). Hidden from it, the rows next to the band are sky like the others, and the
    band stays 0 for the blocks after."""
    rng = np.random.default_rng(3)
    sig = noisy_image(sigma=0.0)
    A = sig + 0.006 * rng.standard_normal(sig.shape).astype(np.float32)
    B = sig + 0.006 * rng.standard_normal(sig.shape).astype(np.float32)
    weight = np.ones_like(sig)
    weight[:, H - 12:] = 0
    weight[:, :, :9] = 0
    for a in (A, B):
        a[weight == 0] = 0
    full = ((A + B) / 2).astype(np.float32)
    d = tmp_path / "p"
    (d / "stack").mkdir(parents=True)
    for k, v in (("A", A), ("B", B), ("full", full), ("weight", weight)):
        np.save(d / "stack" / f"drz_{k}.npy", v)
    (d / "stack" / "drz_meta.json").write_text(json.dumps({"scale": 1.0, "source": "frames"}))

    class Pr:
        root, logs, scratch = d, d / "logs", d / "scratch"

        def stage_dir(self, s):
            return d / s
    Pr.logs.mkdir()
    den = dn.Denoise()
    den.run(Context(Pr(), den, Journal(Pr.logs), "cpu"), dn.DenoiseParams(fast=True))
    out = np.load(d / "denoise" / "n2n_full.npy")
    assert (out[:, H - 12:] == 0).all() and (out[:, :, :9] == 0).all()        # still uncovered
    sky = np.median(out[1, 100:H - 20, 40:])
    noise = dn._noise(full[1, 100:H - 20, 40:])
    edge = np.median(out[1, H - 14:H - 12, 40:], axis=1)                       # the two covered rows next to the band
    assert np.all(np.abs(edge - sky) < 2 * noise), (edge, sky, noise)
    left = np.median(out[1, 20:H - 20, 9:11], axis=0)
    assert np.all(np.abs(left - sky) < 2 * noise), (left, sky, noise)


def test_a_single_image_is_denoised_as_the_full_stack_of_its_halves(tmp_path):
    """The image of a stack, through the Image block, ends with the noise the half-stack path leaves its full stack (within
    10 %): the same network input for the same image. (On a crop of a real 1344-frame stack: 5.05 against 4.77 times
    less noise, 6 % apart; this is the same check on a synthetic stack.)"""
    rng = np.random.default_rng(9)
    sig = noisy_image(sigma=0.0)
    A = sig + 0.006 * rng.standard_normal(sig.shape).astype(np.float32)
    B = sig + 0.006 * rng.standard_normal(sig.shape).astype(np.float32)
    full = ((A + B) / 2).astype(np.float32)

    def toy(folder):
        class Pr:
            root, logs, scratch = folder, folder / "logs", folder / "scratch"

            def stage_dir(self, s):
                return folder / s
        Pr.logs.mkdir(parents=True, exist_ok=True)
        return Pr()
    one = tmp_path / "halves"
    (one / "stack").mkdir(parents=True)
    for k, v in (("A", A), ("B", B), ("full", full), ("weight", np.ones_like(full))):
        np.save(one / "stack" / f"drz_{k}.npy", v)
    (one / "stack" / "drz_meta.json").write_text(json.dumps({"scale": 1.0, "source": "frames"}))
    pr = toy(one)
    den = dn.Denoise()
    ctx = Context(pr, den, Journal(pr.logs), "cpu")
    den.run(ctx, dn.DenoiseParams())
    halves = dn._noise(np.load(one / "denoise" / "n2n_full.npy")[1])
    # the image path
    two = tmp_path / "image"
    two.mkdir()
    fits.PrimaryHDU(full).writeto(tmp_path / "full.fits")

    class Pr2:
        root, logs, scratch = two, two / "logs", two / "scratch"

        def stage_dir(self, s):
            return two / ("image" if s == "stack" else s)
    Pr2.logs.mkdir()
    img = ImageSource()
    img.run(Context(Pr2(), img, Journal(Pr2.logs), "cpu"), ImageSource.Params(path=str(tmp_path / "full.fits")))
    ctx2 = Context(Pr2(), den, Journal(Pr2.logs), "cpu")
    den.run(ctx2, dn.DenoiseParams())
    single = dn._noise(np.load(two / "denoise" / "n2n_full.npy")[1]) / 65535.0
    assert abs(single / halves - 1.0) < 0.10, (single, halves)
