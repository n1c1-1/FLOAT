"""Astrometry: plate solving of the stack directly on Gaia DR3 (TAN-SIP world coordinate system)."""
from __future__ import annotations

import json
import re
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from pydantic import field_validator

from ..core.determinism import seeded_match
from ..core.params import ADVANCED, Auto, P, StageParams, check_choice
from ..core.stage import Context, Interrupted, Stage, StageError

GOOD_PAIRS = 15     # matched star pairs that make a triangle match certain (false matches raise instead)
TRIAL_G = 11.0      # the stars of the scale search trials when they are enough (see the search)
#: under this many stars in the stack, a field is solved by ``_match_sparse``
SPARSE_FIELD = 50
#: the fewest stars that can prove a solution: the 3 of the triangle that proposes it, and 3 it did not use
SPARSE_MIN_STARS = 6
#: the detected stars, and twice as many catalogue stars, whose triangles are compared (every triple of them)
SPARSE_TRIANGLE_STARS = 30
#: the published decision on a solution (D. Lang et al., "Astrometry.net", AJ 139, 1782, 2010, and the defaults of its
#: solver): the Bayes factor it must reach, the stars' position error (px), the share of stars with no counterpart
ODDS_TO_SOLVE, VERIFY_PX, DISTRACTORS = 1e9, 1.0, 0.25
#: what the block does when the field is not identified (``on_failure``)
ON_FAILURE = ("continue", "stop")
#: the fallback's reason (the block's tooltip, the run's log and recap)
FALLBACK_FIELD = "Field not identified: continued without plate solution"
#: seconds between two looks at a stop in the search's long loops (``_between``): a look reads the disk, a loop's step
#: takes a millisecond or less, a stop is answered within about a second
STOP_EVERY = 0.25
#: an image file's own plate solution checked on Gaia (``Astrometry._from_file``): a Gaia star matches a star of the
#: image within this distance; when at least FILE_SHIFT_STARS stars agree on one offset (their spread around it under
#: FILE_SHIFT_SPREAD_ARCSEC), the solution is moved by it onto the Gaia frame
FILE_CHECK_ARCSEC, FILE_SHIFT_STARS, FILE_SHIFT_SPREAD_ARCSEC = 2.0, 3, 0.3

_STOP = threading.local()       # the stop check of the search running in this thread (``_stoppable``), throttled
_clock = time.monotonic


@contextmanager
def _stoppable(ctx):
    """The search of this thread looks at a stop between the steps of its long loops (``_between``; issue #139: a stop
    took 25 to 129 s, the trial scales' and the shifted centres' triangle matches, up to some 35 s each, and the blind
    solver's candidates never looking at it), at most every STOP_EVERY seconds. A context without a stop check (a
    test's): none."""
    check = getattr(ctx, "check_stop", None)
    last = [_clock()]

    def every():
        now = _clock()
        if now - last[0] >= STOP_EVERY:
            last[0] = now
            check()
    old, _STOP.check = getattr(_STOP, "check", None), every if check is not None else None
    try:
        yield
    finally:
        _STOP.check = old


def _between() -> None:
    """A step of one of the search's long loops: the stop looked at, when ``_stoppable`` says so. Between iterations,
    never inside a numeric kernel: the results do not change."""
    check = getattr(_STOP, "check", None)
    if check is not None:
        check()


def _hooked(aa):
    """astroalign whose triangle match looks at a stop between the hypotheses of its RANSAC (``_between``): a vain match
    exhausts thousands of them, some 35 s with 100 control points. Its model's fit is the same fit, called after the
    look; without ``_stoppable`` the look does nothing, so every other use of astroalign is unchanged."""
    base = aa._MatchTransform
    if not getattr(base, "stop_aware", False):
        class StopAware(base):
            stop_aware = True

            def fit(self, data):
                _between()
                return super().fit(data)
        aa._MatchTransform = StopAware
    return aa


class AstrometryParams(StageParams):
    target: str = P("", label="Target name",
                    help="Name of the main object (e.g. 'NGC 7822', 'IC 1805', 'Heart Nebula'), found in the deep-sky "
                         "catalogues on this computer to get the approximate centre of the field.",
                    tip="Not needed when RA/Dec are given or when the FITS files contain the pointing.")
    ra: float | None = P(None, label="Centre RA", unit="deg", ge=0, le=360,
                         help="Approximate right ascension of the field centre (degrees). Within ~20 % of the field "
                              "width is enough.")
    dec: float | None = P(None, label="Centre Dec", unit="deg", ge=-90, le=90,
                          help="Approximate declination of the field centre (degrees).")
    focal_mm: float | None = P(None, label="Focal length", unit="mm", gt=0,
                               help="Effective focal length of the instrument (with reducer / flattener). With the pixel "
                                    "size of the camera it gives the image scale, which makes the astrometry immediate.",
                               tip="Read from the files when the camera records it; telescopes usually do not report "
                                   "it. Leave empty to let the solver search the scale (a few minutes).")
    pixel_um: float | None = P(None, label="Pixel size", unit="um", gt=0, level=ADVANCED,
                               help="Physical size of a sensor pixel, from the camera database or the FITS header.")
    scale: float | None = P(None, label="Image scale", unit="arcsec/px", gt=0, level=ADVANCED,
                            help="Approximate size of a pixel of the stacked image on the sky. Computed from the focal "
                                 "length and the pixel size when they are known; otherwise searched automatically.",
                            tip="206.265 x pixel size (um) / focal length (mm), divided by the drizzle scale.")
    blind: bool = P(True, label="Blind solving", level=ADVANCED,
                    help="When the field centre is unknown (or the guided search fails), identify the field on the "
                         "whole sky from its brightest stars (the shapes of groups of four stars, looked up in an "
                         "index of the sky).",
                    tip="Works for fields wider than about 1 deg; needs the star data installed (Settings › Catalogs & "
                        "astrometry; a run downloads them first when they are missing).")
    search_offsets: float = P(0.2, label="Search range", level=ADVANCED, ge=0.0, le=1.0, step=0.05,
                              unit="x field", help="How far from the given centre the solver looks for the field.")
    sip_order: int = P(3, label="Distortion order", level=ADVANCED, ge=0, le=5,
                       help="Order of the SIP polynomial describing the optical distortion.",
                       tip="3 for refractors with reducers / wide fields; 2 for small fields; 0 = pure tangent plane.")
    on_failure: str = P("continue", label="If the field is not identified", choices=list(ON_FAILURE),
                        help="What the block does when the stars of the image identify no field of the sky. Continue "
                             "without solution: the run goes on with no plate solution (the block drawn in orange, the "
                             "reason in its tooltip); the blocks that need one take their own fallback (Color no "
                             "balance, Gradient its samples without the survey). Stop: the block fails.",
                        tip="Continue for a run left alone (a night's run); Stop when only a solved field will do.")

    @field_validator("on_failure")
    @classmethod
    def _on_failure(cls, v: str) -> str:
        return check_choice("on_failure", v, ON_FAILURE)


class FieldNotIdentified(StageError):
    """The stars of the image identify no field of the sky (too few stars, no match, no solution beyond doubt): with
    ``on_failure`` "continue", the stage goes on without plate solution."""


class Astrometry(Stage):
    name = "astrometry"
    title = "Astrometry"
    description = ("Finds exactly where the image points on the sky by matching its stars to Gaia DR3 (triangle "
                   "matching, then a tangent-plane + distortion fit on thousands of stars). Every later step that "
                   "uses the sky (Gaia photometry, colour calibration, sky surveys) relies on this solution; the "
                   "typical residual is a few hundredths of a pixel.")
    deps = ("inventory", "stack")
    Params = AstrometryParams
    version = "7"          # 7: that solution is moved onto the Gaia stars when they agree on one offset
    #                        6: an image file's own plate solution is used as it is (Image block: FILE_WCS)
    #                        2: the fine fit starts from Asterion's solution when it is installed: the corners can differ
    key_label = "5"     # the keys' label, frozen (core/stage.Stage.key_label): never change it
                           # (NGC 7000 2 px, its Tycho-2 stars there 1.0 -> 0.5 px off; 10 frames 30 px, 6.2 -> 0.3)
                           # 3: the triangle match's random draws are seeded (``seeded_match``): a solution is the same at
                           # every run, and may differ a little from one computed before (a star used more or less)
                           # 4: a typed target far from the frames' header pointing that does not solve the field is
                           # followed by the header pointing as the centre: a field that failed now has a solution
                           # 5: a field not found at the scale of the entered focal length is searched again without
                           # it (Asterion first): a wrong focal length now has a solution

    def auto(self, ctx: Context) -> dict[str, Auto]:
        a: dict[str, Auto] = {}
        tgt = ctx.project.config.target
        if tgt.ra is not None and tgt.dec is not None:
            a["ra"], a["dec"] = Auto(tgt.ra, "project target"), Auto(tgt.dec, "project target")
        elif ctx.metric_of("inventory", "pointing_ra") is not None:
            a["ra"] = Auto(ctx.metric_of("inventory", "pointing_ra"), "telescope pointing in the FITS headers")
            a["dec"] = Auto(ctx.metric_of("inventory", "pointing_dec"), "telescope pointing in the FITS headers")
        # the target entered, else the object the FITS headers name; never the project's name (issue #38: a
        # project named "test" was looked up in the catalogues and on the network)
        name = tgt.name or ctx.metric_of("inventory", "object")
        if name and (tgt.ra is None or tgt.dec is None):    # with its coordinates, its name changes nothing
            a["target"] = Auto(name, "project / FITS object name")
        pix, foc = ctx.metric_of("inventory", "pixel_um"), ctx.metric_of("inventory", "focal_mm")
        if getattr(tgt, "pixel_um", None) and not pix:
            a["pixel_um"] = Auto(tgt.pixel_um, "entered when the project was created")
        if pix:
            a["pixel_um"] = Auto(pix, "camera {camera}", {"camera": ctx.metric_of('inventory', 'camera')})
        if foc:
            a["focal_mm"] = Auto(foc, "recorded in the files")
        if ctx.project.config.target.focal_mm:
            a["focal_mm"] = Auto(ctx.project.config.target.focal_mm, "entered when the project was created")
        sc = ctx.metric_of("inventory", "pixel_scale")
        if sc and not (foc and (pix or getattr(tgt, "pixel_um", None))):
            try:
                S = float(ctx.load_json("stack", "drz_meta.json")["scale"])
            except Exception:  # noqa: BLE001 - no stack to read yet
                S = 1.0
            a["scale"] = Auto(round(float(sc) / S, 4), "pixel scale in the FITS headers")
        return a

    def run(self, ctx: Context, p: AstrometryParams) -> None:
        if self._from_file(ctx):
            return
        try:
            try:
                self._run(ctx, p)
            except FieldNotIdentified as e:
                if p.scale is not None or not (p.focal_mm and p.pixel_um):
                    raise
                # the scale came from the entered focal length and the field is not found at it: a wrong focal length
                # must not hide the field, so the scale is searched without it (as astrometry.net takes a scale as a
                # hint with bounds, not as a certainty)
                ctx.log(f"{e}: trying again without trusting the entered focal length of {p.focal_mm:g} mm "
                        "(scale unknown)", "warning")
                ctx.metric("focal_ignored", True)
                self._run(ctx, p.model_copy(update={"focal_mm": None}))
        except FieldNotIdentified as e:
            if p.on_failure == "stop":
                raise
            # the declared fallback: done with no plate solution (no wcs.fits); Catalogs and the H-alpha survey say
            # none, Color makes no balance, Gradient its samples without the survey
            ctx.out("wcs.fits").unlink(missing_ok=True)
            ctx.metric("solved", False)
            ctx.log(str(e))
            ctx.fallback(FALLBACK_FIELD)

    @staticmethod
    def _from_file(ctx: Context) -> bool:
        """An image file whose header carries a plate solution (the Image block writes it beside the image, in its
        pixels: stages/image.FILE_WCS): that solution is the field's, as a reference program takes the solution a
        file already has instead of solving it again. It is checked on the Gaia stars of the field (how many fall on a
        star of the image, and how far), said in the log. Its scale and rotation are kept (the ones its maker fitted);
        when the stars agree on one offset from Gaia, it is moved by it onto the Gaia frame (FILE_SHIFT_STARS). False:
        no such solution, the field is solved."""
        from scipy.spatial import cKDTree

        from ..core.wcsread import wcs_of
        from .image import FILE_WCS
        try:
            f = ctx.input("stack", FILE_WCS)
        except StageError:                               # no solution in the file
            return False
        w = wcs_of(f, celestial=True)
        d = ctx.load("stack", "drz_full.npy", mmap=True)
        g = np.array(d[1], dtype=np.float32, copy=True)
        H, W = g.shape
        c = w.pixel_to_world(W / 2, H / 2)
        scale = abs(w.proj_plane_pixel_scales()[0].to_value("arcsec"))
        ctx.log(f"the image file carries a plate solution: centre RA {c.ra.deg:.4f} Dec {c.dec.deg:.4f}, "
                f"{scale:.4f}\"/px; taken, checked on the Gaia stars")
        fw, fh = W * scale / 3600, H * scale / 3600
        glim = float(np.clip(12.5 - 1.25 * np.log10(max(fw * fh, 1e-3) / 37.0), 10.5, 16.0))
        nm, med = 0, None
        try:
            ctx.progress(0.3, "checking the file's plate solution on the Gaia stars")
            gs, _gm = gaia_bright(c.ra.deg, c.dec.deg, 0.5 * np.hypot(fw, fh) + 0.05, glim, ctx.log)
            o = np.sort(detect(g), order="flux")[::-1]
            det = np.c_[o["x"], o["y"]][:8000]
            gx, gy = w.world_to_pixel(gs)
            ins = (gx > 5) & (gx < W - 5) & (gy > 5) & (gy < H - 5)
            if len(det) and ins.any():
                # a star of the image within FILE_CHECK_ARCSEC of each Gaia star: a file's solution may be off the
                # Gaia frame by a fraction of an arcsecond (a space telescope's mosaic aligned to an older catalogue:
                # 0.9", 18 of its 0.05" pixels), which a tolerance in pixels would take for no match at all
                pred = np.c_[gx[ins], gy[ins]]
                dd, j = cKDTree(det).query(pred, distance_upper_bound=FILE_CHECK_ARCSEC / scale)
                ok = np.isfinite(dd)
                nm = int(ok.sum())
                if nm:
                    off = det[j[ok]] - pred[ok]                  # where the image's stars are, from Gaia's
                    shift = np.median(off, axis=0)
                    spread = float(np.median(np.hypot(*(off - shift).T)))
                    if nm >= FILE_SHIFT_STARS and spread * scale < FILE_SHIFT_SPREAD_ARCSEC:
                        # the stars agree on one offset: the solution is moved onto Gaia, as a mosaic is aligned on
                        # it (a shift of its reference pixel; the scale and the rotation are the file's)
                        w.wcs.crpix = w.wcs.crpix + shift
                        ctx.log(f"the file's plate solution is {float(np.hypot(*shift)) * scale:.2f}\" off the Gaia "
                                f"stars ({nm} stars agree): moved onto them")
                        off = off - shift
                    med = float(np.median(np.hypot(*off.T)))
            ctx.log(f"{nm} of the {int(ins.sum())} Gaia stars of the field fall on a star of the image"
                    + (f", {med:.2f} px apart (median)" if med is not None else ""))
        except Interrupted:
            raise
        except Exception as e:  # noqa: BLE001 - no catalogue here: the file's solution is kept, unchecked
            ctx.log(f"the file's plate solution is not checked: no Gaia stars ({str(e)[:150]})", "warning")
        from astropy.io import fits
        fits.PrimaryHDU(header=w.to_header(relax=True)).writeto(ctx.out("wcs.fits"), overwrite=True)
        c = w.pixel_to_world(W / 2, H / 2)
        north = w.pixel_to_world(W / 2, H / 2 - 100)
        ctx.metric("ra", round(float(c.ra.deg), 5))
        ctx.metric("dec", round(float(c.dec.deg), 5))
        ctx.metric("scale_arcsec", round(scale, 4))
        ctx.metric("sensor_scale_arcsec", round(scale, 4))
        ctx.metric("field_deg", [round(fw, 3), round(fh, 3)])
        ctx.metric("up_position_angle", round(float(c.position_angle(north).deg), 2))
        ctx.metric("parity_flipped", bool(np.linalg.det(w.pixel_scale_matrix) > 0))
        if med is not None:
            ctx.metric("residual_px", round(med, 3))
        ctx.metric("stars_used", nm)
        return True

    def _run(self, ctx: Context, p: AstrometryParams) -> None:
        with _stoppable(ctx):
            far = _header_far(ctx, p)
            if far is None:                      # they agree, or one is not known: the centre given, as it always was
                self._solve(ctx, p)
                return
            sep, (hra, hdec) = far
            name = f" {p.target}" if p.target else ""
            # the typed target first, without the all-sky solver (it would answer wherever the sky is, and the header's
            # pointing would never be tried), then the header's pointing with the block's own settings
            try:
                self._solve(ctx, p.model_copy(update={"blind": False}))
                ctx.metric("centre_from", "target")
                ctx.log(f"the field is where the typed target{name} puts it, {sep:.0f} deg from the pointing in the "
                        "frames' headers")
                return
            except StageError:
                ctx.log(f"no solution around the typed target{name}, {sep:.0f} deg from the pointing in the frames' "
                        f"headers: trying the header pointing, RA {hra:.3f} Dec {hdec:+.3f}", "warning")
            self._solve(ctx, p.model_copy(update={"ra": hra, "dec": hdec}))
            ctx.metric("centre_from", "header")
            ctx.log(f"solved around the pointing in the frames' headers, not around the typed target{name}: check the "
                    "project's target", "warning")

    def _solve(self, ctx: Context, p: AstrometryParams) -> None:
        import astroalign as aa
        from astropy.io import fits
        from astropy.wcs.utils import fit_wcs_from_points
        from scipy.spatial import cKDTree
        aa = _hooked(aa)

        ra0, dec0 = p.ra, p.dec
        S_drz = float(ctx.load_json("stack", "drz_meta.json")["scale"])
        from_focal = p.scale is None and bool(p.focal_mm and p.pixel_um)       # a scale that is only a hint
        if from_focal:
            p = p.model_copy(update={"scale": 206.265 * p.pixel_um / p.focal_mm / S_drz})
            ctx.log(f"image scale {p.scale:.3f}\"/px from focal {p.focal_mm} mm and pixel {p.pixel_um} um")
        if (ra0 is None or dec0 is None) and p.target:
            try:
                ra0, dec0 = resolve_name(p.target, ctx.log)
                ctx.log(f"'{p.target}' resolved: RA {ra0:.4f} Dec {dec0:.4f}")
            except StageError as e:
                ctx.log(str(e), "warning")
        d = ctx.load("stack", "drz_full.npy", mmap=True)
        g = np.array(d[1], dtype=np.float32, copy=True)
        H, W = g.shape
        o = detect(g)
        o_all = np.sort(o, order="flux")[::-1]
        brightdet = np.c_[o_all["x"], o_all["y"]][:150]
        o = np.sort(o[o["flag"] == 0], order="flux")[::-1]
        det = np.c_[o["x"], o["y"]]
        ctx.log(f"{len(det)} stars detected in the stack")
        if len(det) < SPARSE_MIN_STARS:
            raise FieldNotIdentified(f"only {len(det)} stars found in the stack, at least {SPARSE_MIN_STARS} are "
                                     "needed to identify the field: add light frames, or take Astrometry out of this "
                                     "workflow")
        sparse = len(det) < SPARSE_FIELD
        unproved = FieldNotIdentified(f"the {len(det)} stars of this sparse field do not identify it on the sky beyond "
                                      "doubt, so no solution is given rather than a wrong one: take Astrometry out of "
                                      "this workflow")
        odds = 0.0
        # Asterion's first solution when it is installed: the scale search, the triangle match and the blind solver
        # below are then skipped and the fine fit starts from it (``first``); else, or without a solution, FLOAT's own
        first = _first_solution(ctx, p, g, ra0, dec0, from_focal)
        if first is not None:
            ra0, dec0 = first.ra, first.dec
            if not p.scale or (from_focal and abs(np.log(first.scale / p.scale)) > 0.15):
                if p.scale:
                    ctx.log(f"the field is at {first.scale:.3f}\"/px, not at the {p.scale:.3f}\"/px of the entered "
                            "focal length: check the focal length and the pixel size", "warning")
                p = p.model_copy(update={"scale": first.scale})
        if ra0 is None or dec0 is None:
            if not p.blind:
                raise FieldNotIdentified("the approximate field centre is unknown: enter the target name or its RA/Dec")
            ra0, dec0, sc_b = _blind(ctx, brightdet, W, H)
            p = p.model_copy(update={"scale": sc_b})

        # triangle matching is scale-invariant: a coarse grid of scales is enough when the scale is unknown
        scales = [p.scale] if p.scale else list(np.geomspace(0.4, 40, 22))
        tol = 0.15 if p.scale else 0.13
        pix = p.pixel_um
        camera = ctx.metric_of("inventory", "camera")
        if not p.scale:
            # most plausible first: the focal lengths this camera was solved at before, then a ~500 mm focal length
            # when the pixel size is known, else ~3"/px
            typical = 206.265 * pix / 500.0 / S_drz if pix else 3.0
            scales.sort(key=lambda v: abs(np.log(v / typical)))
            hints = [206.265 * pix / f / S_drz for f in focal_hints(camera, pix)] if pix else []
            if hints:
                ctx.log(f"focal length unknown: trying first the ones this camera was solved at before "
                        f"({', '.join(f'{f:g} mm' for f in focal_hints(camera, pix))})")
            scales = hints + scales
        best = None
        flips = mirror_hint(camera, pix)
        here = [0.0]

        def download(_f, msg):              # a field's first run: the sky tiles downloaded, said one by one
            ctx.progress(here[0], msg)

        def depth(sc):                      # (G limit, radius deg) of the catalogue of a scale
            fw, fh = W * sc / 3600, H * sc / 3600
            glim = float(np.clip(12.5 - 1.25 * np.log10(max(fw * fh, 1e-3) / 37.0), 10.5, 16.0))
            return glim, 0.5 * np.hypot(fw, fh) * (1 + 2 * p.search_offsets) + 0.2

        def confirm(s2, ra2, dec2, flip2):
            """The match at the scale and centre a trial's match gave, on the stars of a known scale (the catalogue to
            its depth, 100 control points), its mirror first: (mirror, transform, pairs, centre, scale, G limit,
            radius) as the search keeps it, or None. The catalogue is the one the solution is refined on."""
            glim2, radius2 = depth(s2)
            try:
                gs2, gm2 = gaia_bright(ra0, dec0, radius2, glim2, ctx.log, download)
            except Interrupted:
                raise
            except Exception as e:  # noqa: BLE001 - no catalogue at this scale: the search goes on as before
                ctx.log(f"no Gaia stars at {s2:.2f}\"/px ({str(e)[:150]})", "warning")
                return None
            if len(gm2) < 20:
                return None
            r = _match(gs2, gm2, ra2, dec2, s2, W, H, brightdet, 0.0, W * s2 / 3600, H * s2 / 3600, aa, tol,
                       (flip2, not flip2))
            return None if r is None else (*r, s2, glim2, radius2)
        if first is not None:               # (mirror, no transform: its WCS, its stars, centre, scale, depth)
            best = (first.flipped, None, first.matched, [ra0, dec0], p.scale, *depth(p.scale))
        # pass 1: every scale with the given centre only (fast); pass 2: also shifted centres; none after Asterion
        passes = ([0.0, p.search_offsets] if p.search_offsets > 0 else [0.0]) if first is None else []
        # (scale, catalogue) -> what its centred match saw: pass 2 does not match the given centre again where pass 1
        # did on the same stars (issue #139: one of its 9 centres, a vain match of seconds per scale and mirror), it
        # takes up what that match saw
        centred: dict[tuple[float, int], list[tuple[float, float, float, bool]]] = {}
        confirmed: list[float] = []                 # the scales matched where a trial's match put the field
        for ip, off in enumerate(passes):
            queue = list(scales)
            tried: list[float] = []
            k = -1
            while queue:
                sc = queue.pop(0)
                tried.append(sc)
                k += 1
                here[0] = 0.6 * (ip + min(k, len(scales) - 1) / len(scales)) / len(passes)
                ctx.progress(here[0], f"searching the field at {sc:.2f}\"/px" + (" (shifted centres)" if off else ""))
                fw, fh = W * sc / 3600, H * sc / 3600
                if not p.scale and (fw > 40 or fw < 0.1):
                    continue
                glim, radius = depth(sc)
                try:
                    gs, gm = None, None
                    if not p.scale and glim > TRIAL_G:
                        # a trial only matches the 150 brightest stars in its frame: when the stars brighter than
                        # TRIAL_G give 150 at every trial centre, they are the same 150 (one small download shared
                        # by every trial scale; the full depth is fetched once, for the scale that matches)
                        gs, gm = gaia_bright(ra0, dec0, radius, TRIAL_G, ctx.log, download)
                        if _fewest_in_frame(gs, ra0, dec0, sc, W, H, off, fw, fh) < 150:
                            gs, gm = None, None
                    if gs is None:
                        gs, gm = gaia_bright(ra0, dec0, radius, glim, ctx.log, download)
                except Interrupted:
                    # Stop pressed while the sky tiles came (``download`` checks it): a stop, not a catalogue that
                    # cannot be read (issue #139: it ended the run as a failure that blamed the network, or, the
                    # scale unknown, was logged as a trial scale without stars)
                    raise
                except Exception as e:  # noqa: BLE001 - no catalogue for this trial scale (offline, services down)
                    if p.scale:
                        raise StageError("the star catalogue of this field is not on this computer: install it in "
                                         "Settings › Catalogs & astrometry") from e
                    ctx.log(f"no Gaia stars at {sc:.2f}\"/px ({str(e)[:150]})", "warning")
                    continue
                if len(gm) < 20:
                    continue
                key = (round(float(sc), 6), len(gm))
                again = ip > 0 and key in centred
                if sparse:
                    res = _match_sparse(gs, gm, ra0, dec0, sc, W, H, det, off, fw, fh, tol, flips, centre=not again)
                    if res is not None:
                        best, odds = (*res[:4], sc, glim, radius), res[4]
                        break
                    if ip == 0:
                        centred[key] = []
                    continue
                seen: list[tuple[float, float, float, bool]] = list(centred[key]) if again else []
                # scale unknown: 60 control points per trial (a vain trial costs ~2 s instead of ~70 s), and the
                # scale that matches is matched again with the usual 100, as when the scale is known
                res = _match(gs, gm, ra0, dec0, sc, W, H, brightdet, off, fw, fh, aa, tol, flips,
                             seen if not p.scale else None, mcp=100 if p.scale else 60, centre=not again)
                if ip == 0:
                    centred[key] = list(seen)
                if res is not None and not p.scale and res[2] >= GOOD_PAIRS:
                    full = _match(gs, gm, ra0, dec0, sc, W, H, brightdet, off, fw, fh, aa, tol, (res[0],))
                    res = full if full is not None and full[2] >= res[2] else res
                if res is not None and (best is None or res[2] > best[2]):
                    best = (*res, sc, glim, radius)
                    if res[2] >= GOOD_PAIRS:
                        break
                # a certain match found at another scale than the trial one (triangles do not see the scale) says the
                # image's scale and, through its transform, where the field is: matched there at once, as a known
                # scale is (issue #139, NGC 7000: the lead came at the 3.58"/px trial within a minute, the trial at
                # 2.31"/px around the given centre, 0.2 deg off, on 60 stars failed, and the grid went on to 40"/px,
                # 1 500 sky tiles, before the shifted centres of the second pass found it 22 min later); when that does
                # not hold, that scale is tried next as before instead of walking the grid
                for s2, ra2, dec2, flip2 in seen:
                    if len(tried) < len(scales) + 3 and all(abs(np.log(s2 / q)) > 0.02 for q in tried):
                        ctx.log(f"stars matched at {sc:.2f}\"/px trial: the image scale is about {s2:.2f}\"/px")
                        if all(abs(np.log(s2 / q)) > 0.02 for q in confirmed):
                            confirmed.append(s2)
                            ctx.progress(here[0], f"searching the field at {s2:.2f}\"/px")
                            hit = confirm(s2, ra2, dec2, flip2)
                            if hit is not None and (best is None or hit[2] > best[2]):
                                best = hit
                        queue.insert(0, s2)
                        break
                if best is not None and best[2] >= GOOD_PAIRS:
                    break
            if best is not None and (sparse or best[2] >= GOOD_PAIRS):
                break
        if best is None and p.blind:
            ctx.log("guided search failed: trying the all-sky blind solver", "warning")
            ra0, dec0, sc_b = _blind(ctx, brightdet, W, H, at=0.6, positioned=True)
            fw, fh = W * sc_b / 3600, H * sc_b / 3600
            glim = float(np.clip(12.5 - 1.25 * np.log10(max(fw * fh, 1e-3) / 37.0), 10.5, 16.0))
            radius = 0.5 * np.hypot(fw, fh) * (1 + 2 * p.search_offsets) + 0.2
            here[0] = 0.6
            gs, gm = gaia_bright(ra0, dec0, radius, glim, ctx.log, download)
            if sparse:
                res = _match_sparse(gs, gm, ra0, dec0, sc_b, W, H, det, 0.0, fw, fh, 0.15, flips)
                if res is not None:
                    best, odds = (*res[:4], sc_b, glim, radius), res[4]
            else:
                res = _match(gs, gm, ra0, dec0, sc_b, W, H, brightdet, 0.0, fw, fh, aa, 0.15, flips)
                if res is not None:
                    best = (*res, sc_b, glim, radius)
        if best is None:
            if getattr(ctx, "check_stop", None) is not None:
                ctx.check_stop()            # a stop asked meanwhile ends the stage as stopped, whatever the search made of it
            if sparse:
                raise unproved
            raise FieldNotIdentified("the stars of the image match no star of the catalogue: check the target or "
                                     "its coordinates, and the focal length and pixel size")
        flip, T, nm, crval, sc, glim, radius = best
        w0 = _tan(crval[0], crval[1], sc, W, H)
        if T is not None:
            ctx.log(f"triangle match: {nm} stars, scale {sc * T.scale:.3f}\"/px, mirror {flip}")
        if sparse and T is not None:
            ctx.log(f"sparse field: the solution holds {odds / np.log(10):.0f} powers of ten over chance, 9 needed "
                    f"({nm} of {len(det)} stars)")
        # with a few dozen stars, a distortion polynomial would follow their noise
        sip = None if sparse else (p.sip_order or None)
        if T is None:                       # Asterion's solution: the stars' sky through its WCS
            sky = first.wcs.pixel_to_world(det[:4000, 0], det[:4000, 1])
        else:
            q = det[:4000].copy()
            if flip:
                q[:, 1] = H - 1 - q[:, 1]
            pred = T(q)
            sky = w0.pixel_to_world(pred[:, 0], pred[:, 1])
        w1 = fit_wcs_from_points((det[:4000, 0], det[:4000, 1]), sky, projection="TAN", sip_degree=sip)
        gs, gm = gaia_bright(ra0, dec0, radius, glim, ctx.log)
        res = None
        for it, tol in enumerate((3.0, 1.5, 1.0)):
            ctx.progress(0.7 + 0.1 * it, "refining the solution")
            gx, gy = w1.world_to_pixel(gs)
            ins = (gx > 5) & (gx < W - 5) & (gy > 5) & (gy < H - 5)
            tr = cKDTree(det[:8000])
            dd, j = tr.query(np.c_[gx[ins], gy[ins]], distance_upper_bound=tol)
            m = np.isfinite(dd)
            if sparse and m.sum() < SPARSE_MIN_STARS:
                raise unproved
            w1 = fit_wcs_from_points((det[:8000][j[m], 0], det[:8000][j[m], 1]), gs[ins][m], projection="TAN",
                                     sip_degree=sip)
            gx2, gy2 = w1.world_to_pixel(gs[ins][m])
            res = np.hypot(gx2 - det[:8000][j[m], 0], gy2 - det[:8000][j[m], 1])
        if sparse and float(np.median(res)) > VERIFY_PX:
            raise unproved
        fits.PrimaryHDU(header=w1.to_header(relax=True)).writeto(ctx.out("wcs.fits"), overwrite=True)
        c = w1.pixel_to_world(W / 2, H / 2)
        scale = abs(w1.proj_plane_pixel_scales()[0].to_value("arcsec"))
        north = w1.pixel_to_world(W / 2, H / 2 - 100)
        ang = float(c.position_angle(north).deg)
        S = float(ctx.load_json("stack", "drz_meta.json")["scale"])
        ctx.metric("ra", round(float(c.ra.deg), 5))
        ctx.metric("dec", round(float(c.dec.deg), 5))
        ctx.metric("scale_arcsec", round(scale, 4))
        ctx.metric("sensor_scale_arcsec", round(scale * S, 4))
        ctx.metric("field_deg", [round(W * scale / 3600, 3), round(H * scale / 3600, 3)])
        ctx.metric("up_position_angle", round(ang, 2))
        ctx.metric("parity_flipped", bool(np.linalg.det(w1.pixel_scale_matrix) > 0))
        ctx.metric("residual_px", round(float(np.median(res)), 3))
        ctx.metric("stars_used", int(len(res)))
        pix = ctx.metric_of("inventory", "pixel_um")
        if pix:
            ctx.metric("focal_estimate_mm", round(206.265 * pix / (scale * S), 1))
        remember_instrument(camera, pix, 206.265 * pix / (scale * S) if pix else None, bool(flip))
        ctx.log(f"solved: centre RA {c.ra.deg:.4f} Dec {c.dec.deg:.4f}, {scale:.3f}\"/px, field "
                f"{W * scale / 3600:.2f} x {H * scale / 3600:.2f} deg, residual {np.median(res):.3f} px on {len(res)} stars")


def _header_far(ctx: Context, p: AstrometryParams):
    """(separation deg, (ra, dec) of the frames' header pointing) when the centre given (the typed target's) and the
    header's pointing are both known and apart by more than the field's diagonal plus 2 degrees; None otherwise (the
    field's size is not known without a scale: then 2 degrees only, a vain retry costing nothing but a failure)."""
    ra, dec = ctx.metric_of("inventory", "pointing_ra"), ctx.metric_of("inventory", "pointing_dec")
    if p.ra is None or p.dec is None or ra is None or dec is None:
        return None
    sep = angular_separation(p.ra, p.dec, float(ra), float(dec))
    diag = 0.0
    try:
        S = float(ctx.load_json("stack", "drz_meta.json")["scale"])
        sc = p.scale or (206.265 * p.pixel_um / p.focal_mm / S if p.focal_mm and p.pixel_um else None)
        if sc:
            h, w = ctx.load("stack", "drz_full.npy", mmap=True).shape[-2:]
            diag = float(np.hypot(w, h)) * sc / 3600
    except Exception:  # noqa: BLE001 - the size of the field is a refinement of the threshold, not a need
        diag = 0.0
    return (sep, (float(ra), float(dec))) if sep > diag + 2.0 else None


def angular_separation(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    """The angle in degrees between two sky positions (degrees)."""
    a1, d1, a2, d2 = np.radians([ra1, dec1, ra2, dec2])
    h = np.sin((d2 - d1) / 2) ** 2 + np.cos(d1) * np.cos(d2) * np.sin((a2 - a1) / 2) ** 2
    return float(np.degrees(2 * np.arcsin(np.sqrt(min(1.0, h)))))


def detect(g: np.ndarray, tile_above: int = 20_000_000) -> np.ndarray:
    """Sources of the stack (sep: background mesh 64 px, 15 sigma of the global noise, 6 pixels at least). A large
    stack is cut in 4 x 4 tiles with 128 px of overlap, extracted in parallel threads (sep releases the GIL), each
    source kept by the tile whose core holds its centre: the same stars at the same positions (NGC 7822, 6384 x 4272,
    nebulous: the 33 653 sources of the star list identical, in 26 s instead of 172 s)."""
    import os
    from concurrent.futures import ThreadPoolExecutor

    import sep

    from ..core.imgutil import sep_extract
    sep.set_extract_pixstack(3000000)
    bk = sep.Background(g, bw=64, bh=64)
    sub = g - bk.back()
    rms = bk.globalrms
    H, W = sub.shape
    if H * W < tile_above:
        return sep_extract(sub, 15, err=rms, minarea=6)
    n, ov = 4, 128
    ys = np.linspace(0, H, n + 1).astype(int)
    xs = np.linspace(0, W, n + 1).astype(int)

    def one(ij):
        i, j = ij
        y0, y1, x0, x1 = max(0, ys[i] - ov), min(H, ys[i + 1] + ov), max(0, xs[j] - ov), min(W, xs[j + 1] + ov)
        o = sep_extract(np.ascontiguousarray(sub[y0:y1, x0:x1]), 15, err=rms, minarea=6)
        o = o.copy()
        for k, off in (("x", x0), ("xmin", x0), ("xmax", x0), ("xpeak", x0), ("xcpeak", x0),
                       ("y", y0), ("ymin", y0), ("ymax", y0), ("ypeak", y0), ("ycpeak", y0)):
            o[k] += off
        keep = ((o["x"] >= xs[j] - 0.5) & (o["x"] < xs[j + 1] - 0.5) & (o["y"] >= ys[i] - 0.5)
                & (o["y"] < ys[i + 1] - 0.5))
        return o[keep]
    with ThreadPoolExecutor(min(n * n, os.cpu_count() or 4)) as ex:
        return np.concatenate(list(ex.map(one, [(i, j) for i in range(n) for j in range(n)])))


def _instruments() -> dict:
    from ..core import skycache
    p = skycache.find("instruments.json")
    if p is None:
        return {}
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _instrument_key(camera, pix) -> str:
    return f"{camera or 'camera'}|{float(pix or 0):.2f}"


def focal_hints(camera, pix) -> list[float]:
    """Focal lengths (mm) this camera (and pixel size) was solved at before, most recent first (``cache/
    instruments.json``): tried first when the focal length is unknown, so the scale search usually stops at once."""
    if not pix:
        return []
    return [float(f) for f in _instruments().get("focal", {}).get(_instrument_key(camera, pix), [])][:4]


def mirror_hint(camera, pix) -> tuple[bool, bool]:
    """The order in which to try the two mirror images: the one this camera was solved with last, else mirrored
    first (the stacks are stored top row first, the sky's parity flipped: every case so far)."""
    m = _instruments().get("mirror", {}).get(_instrument_key(camera, pix))
    return (False, True) if m is False else (True, False)


def remember_instrument(camera, pix, focal: float | None, mirror: bool) -> None:
    from ..core import skycache
    cur = skycache.cache_dir() / "instruments.json"
    try:
        d = json.loads(cur.read_text(encoding="utf-8")) if cur.exists() else {}
        k = _instrument_key(camera, pix)
        d.setdefault("mirror", {})[k] = mirror
        if pix and focal and np.isfinite(focal) and focal > 0:
            f = round(float(focal), 0)
            old = [x for x in d.setdefault("focal", {}).get(k, []) if abs(x - f) / f > 0.03]   # one per focal (3 %)
            d["focal"][k] = ([f] + old)[:4]
        skycache.save_json(cur, d)
    except (OSError, ValueError, AttributeError):
        pass


def _blind(ctx, xy, W, H, at: float = 0.05, positioned: bool = False):
    """All-sky blind solve of the brightest stars: (ra, dec, scale) of the field centre. ``at``: where the bar stands
    meanwhile, the end of the guided search when it comes after it (issue #139: the bar went back from 0.6 to 0.05,
    and the time left, a straight line through the bar, jumped to some twenty times the time already spent)."""
    from ..core import skycache
    from ..core.blindsolve import solve_any
    ctx.progress(at, "all-sky blind solving (first use builds the star index, a few minutes)")
    try:
        r = solve_any(xy[:80], W, H, check=_between)
    except skycache.SkyUnavailable as e:
        if not positioned:
            raise FieldNotIdentified(f"{e}") from e
        # the position is known: it is not the target that is missing, but the index of the all-sky solver
        raise FieldNotIdentified("the stars of the image match no star of the catalogue around the target, and the "
                                 "all-sky solver cannot try: its star index is not installed (Settings › Catalogs & "
                                 "astrometry installs it); otherwise check the focal length and the pixel size") from e
    if r is None:
        raise FieldNotIdentified("the field could not be identified on the sky: enter the target name or its "
                                 "coordinates, or take Astrometry out of the graph (with the blocks that need it, such "
                                 "as Color)")
    ctx.log(f"blind solve: centre RA {r['ra']:.3f} Dec {r['dec']:+.3f}, {r['scale']:.2f}\"/px, "
            f"{r['matches']} catalogue stars matched (chance level {r['chance']})")
    ctx.metric("blind_solved", True)
    return r["ra"], r["dec"], r["scale"]


def _first_solution(ctx, p, g, ra0, dec0, from_focal=False):
    """Asterion's solution of the stack or None, and what found the field written once (the metric said "float" then
    "asterion" in the log of a run that Asterion solved)."""
    sol = _asterion_solution(ctx, p, g, ra0, dec0, from_focal)
    ctx.metric("first_solver", "asterion" if sol is not None else "float")
    return sol


def _asterion_solution(ctx, p, g, ra0, dec0, from_focal=False):
    """Asterion's solution of the stack (core/asterion.py) or None, said in one line: the plane the stage already holds
    (no second read of the stack), the target's position as a limit of the search (none: the whole sky) and the scale
    when it is known; 10 s at most, stopped with the stage. Not installed, no solution: FLOAT's own search, said as
    information; a program that cannot run: the same, said as a warning. The position unknown and Blind solving off:
    none (the stage asks for the position, as before)."""
    import time

    from ..core import asterion
    if (ra0 is None or dec0 is None) and not p.blind:      # the whole sky only when the block allows it
        return None
    st = asterion.status()
    if not st.ok:
        if st.missing:
            ctx.log("Asterion is not installed: FLOAT's own search finds the field")
        else:
            ctx.log(f"Asterion cannot run ({st.why}): FLOAT's own search finds the field", "warning")
        return None
    ctx.progress(0.0, "first solution by Asterion")
    t0 = time.monotonic()
    try:
        sol = asterion.solve(g, ctx.scratch, ra=ra0, dec=dec0, radius=None if ra0 is None else 10.0, scale=p.scale,
                             timeout=10.0, check=ctx.check_stop)
        if sol is None and from_focal:
            # no solution within the scale hint (--scale-low/--scale-high): the hint may be wrong (focal length
            # entered wrongly), so once more without it, near the target when it is known
            ctx.log(f"Asterion found no solution at {p.scale:.3f}\"/px: trying again at any scale")
            sol = asterion.solve(g, ctx.scratch, ra=ra0, dec=dec0, radius=None if ra0 is None else 10.0, scale=None,
                                 timeout=10.0, check=ctx.check_stop)
    except asterion.AsterionError as e:
        ctx.log(f"Asterion cannot run ({e}): FLOAT's own search finds the field", "warning")
        return None
    s = time.monotonic() - t0
    ctx.metric("first_solution_s", round(s, 2))
    if sol is None:
        ctx.log(f"Asterion found no solution in {s:.1f} s: FLOAT's own search finds the field")
        return None
    ctx.log(f"first solution by Asterion in {s:.1f} s: {sol.scale:.3f}\"/px, {sol.matched} stars matched")
    return sol


def _tan(ra, dec, scale, W, H):
    from astropy.wcs import WCS
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [ra, dec]
    w.wcs.crpix = [W / 2, H / 2]
    w.wcs.cdelt = [-scale / 3600, scale / 3600]
    return w


def _centres(ra0, dec0, off, fw, fh, centre: bool = True):
    """The trial centres: the given one, then those shifted by ``off`` of the field; ``centre=False``: the shifted ones
    only."""
    dra_l = [0.0] + ([-off * fw, off * fw] if off > 0 else [])
    ddec_l = [0.0] + ([-off * fh, off * fh] if off > 0 else [])
    for dra in dra_l:
        for ddec in ddec_l:
            if not centre and dra == 0.0 and ddec == 0.0:
                continue
            dec_c = float(np.clip(dec0 + ddec, -89.9, 89.9))
            yield ra0 + dra / np.cos(np.radians(dec_c)), dec_c


def _fewest_in_frame(gs, ra0, dec0, sc, W, H, off, fw, fh) -> int:
    """The fewest of the stars ``_match`` keeps in a trial frame (the frame + 15 %), over its trial centres."""
    n = []
    for ra, dec in _centres(ra0, dec0, off, fw, fh):
        px, py = _tan(ra, dec, sc, W, H).world_to_pixel(gs)
        n.append(int(((px > -0.15 * W) & (px < 1.15 * W) & (py > -0.15 * H) & (py < 1.15 * H)).sum()))
    return min(n) if n else 0


def _match(gs, gm, ra0, dec0, sc, W, H, brightdet, off, fw, fh, aa, tol, flips=(True, False), seen=None,
           mcp=100, centre=True):
    """Triangle match of the brightest detections with the Gaia stars projected at the trial scale and centres:
    (mirror, transform, matched pairs, centre) or None. The likely mirror is tried first and a certain match (>=
    GOOD_PAIRS pairs: the other mirror cannot give one) ends the search: a vain match costs ~35 s of exhausted
    triangle lists, a good one ~1 s. ``seen``: where to put the certain matches rejected for their scale, as (the
    image's scale, the RA and Dec its transform puts at the image's centre, mirror); ``centre=False``: the shifted
    centres only (``_centres``)."""
    best = None
    for ra, dec in _centres(ra0, dec0, off, fw, fh, centre):
        w0 = _tan(ra, dec, sc, W, H)
        px, py = w0.world_to_pixel(gs)
        inb = (px > -0.15 * W) & (px < 1.15 * W) & (py > -0.15 * H) & (py < 1.15 * H)
        if inb.sum() < 20:
            continue
        order = np.argsort(gm[inb], kind="stable")
        gpos = np.c_[px[inb], py[inb]][order][:150]
        for flip in flips:
            q = brightdet.copy()
            if flip:
                q[:, 1] = H - 1 - q[:, 1]
            try:
                with seeded_match(aa):
                    T, (a, _) = aa.find_transform(q, gpos, max_control_points=mcp)
            except Interrupted:             # a stop looked at inside the match is a stop, not a hypothesis without a match
                raise                       # (#159: swallowed here, the stage ended "match no star" after the blind solve)
            except Exception:  # noqa: BLE001 - no match for this hypothesis
                continue
            if abs(np.log(T.scale)) < tol and (best is None or len(a) > best[2]):
                best = (flip, T, len(a), list(w0.wcs.crval))
            elif seen is not None and len(a) >= GOOD_PAIRS and 0.2 < T.scale < 5:
                # the image's centre (the same row mirrored or not) through the transform, on the trial's sky plane
                cx, cy = T(np.array([[(W - 1) / 2, (H - 1) / 2]]))[0]
                c = w0.pixel_to_world(cx, cy)
                seen.append((float(sc * T.scale), float(c.ra.deg), float(c.dec.deg), flip))
            if best is not None and best[2] >= GOOD_PAIRS:
                break
        if best is not None and best[2] >= GOOD_PAIRS:
            break
    return best


def log_odds(pred, cat, s, t, tree, W, H, used) -> tuple[float, int]:
    """(natural log of the Bayes factor of a solution, stars matched) by the decision of Lang et al. 2010 (section 2.4):
    against the hypothesis that the stars fall anywhere in the image (1 / area), each star either has no counterpart
    (DISTRACTORS of them) or lies in a Gaussian of VERIFY_PX around one of the catalogue stars the solution puts in the
    frame. ``pred``: the stars' positions through the solution, complex; ``cat``: the catalogue's; ``used``: the three
    stars that proposed the solution, which prove nothing and are left out of the product (they still count as
    matched); a catalogue star is taken once, by its nearest star. Every other star counts, so that stars that match
    nothing weigh against the solution."""
    z = (cat - t) / s
    n_ref = int(((z.real >= 0) & (z.real < W) & (z.imag >= 0) & (z.imag < H)).sum())
    if n_ref == 0:
        return -np.inf, 0
    rest = np.delete(pred, used)
    d, j = tree.query(np.c_[rest.real, rest.imag], distance_upper_bound=3 * VERIFY_PX)
    hit = np.where(np.isfinite(d))[0]
    hit = hit[np.argsort(d[hit], kind="stable")]
    hit = hit[np.unique(j[hit], return_index=True)[1]]
    fg = (1 - DISTRACTORS) / n_ref * np.exp(-d[hit] ** 2 / (2 * VERIFY_PX ** 2)) / (2 * np.pi * VERIFY_PX ** 2)
    lo = float(np.log(DISTRACTORS + W * H * fg).sum() + (len(rest) - len(hit)) * np.log(DISTRACTORS))
    return lo, len(hit) + len(used)


def _match_sparse(gs, gm, ra0, dec0, sc, W, H, det, off, fw, fh, tol, flips, centre=True):
    """The field of a stack of few stars on the catalogue: (mirror, transform, matched stars, centre, log odds) or None.
    Every triple of its brightest stars and of the catalogue's (the triangle matching of Groth 1986 and Valdes et al.
    1995: the nearest-neighbour triangles of the frames' registration need two lists of the same stars, which a list
    of detections and a catalogue are not) proposes a similarity; the one the stars prove best stands if its Bayes
    factor reaches ODDS_TO_SOLVE (``log_odds``). No random draw: the same stars give the same solution. ``centre``: as
    in ``_match``."""
    from scipy.spatial import cKDTree
    from skimage.transform import SimilarityTransform

    from .register import triangle_similarities
    for ra, dec in _centres(ra0, dec0, off, fw, fh, centre):
        w0 = _tan(ra, dec, sc, W, H)
        px, py = w0.world_to_pixel(gs)
        inb = (px > -0.15 * W) & (px < 1.15 * W) & (py > -0.15 * H) & (py < 1.15 * H)
        if inb.sum() < SPARSE_MIN_STARS:
            continue
        gpos = np.c_[px[inb], py[inb]][np.argsort(gm[inb], kind="stable")]
        gz = gpos[:, 0] + 1j * gpos[:, 1]
        tree = cKDTree(gpos)
        for flip in flips:
            q = det.copy()
            if flip:
                q[:, 1] = H - 1 - q[:, 1]
            sim, tra, tri = triangle_similarities(q[:SPARSE_TRIANGLE_STARS], gpos[:2 * SPARSE_TRIANGLE_STARS],
                                                  nearest=False, max_scale=tol)
            zq = q[:, 0] + 1j * q[:, 1]
            best = None
            for s, t, used in zip(sim, tra, tri):
                _between()                  # thousands of similarities in a field of few stars
                lo, nm = log_odds(s * zq + t, gz, s, t, tree, W, H, used)
                if best is None or lo > best[0]:
                    best = (lo, nm, s, t)
            if best is not None and best[0] >= np.log(ODDS_TO_SOLVE):
                lo, nm, s, t = best
                T = SimilarityTransform(matrix=np.array([[s.real, -s.imag, t.real], [s.imag, s.real, t.imag], [0, 0, 1]]))
                return flip, T, nm, list(w0.wcs.crval), lo
    return None


_GAIA_CACHE: dict = {}
_GAIA_LOCK = threading.Lock()


def bright_stars(ra, dec, radius, glim, log=None, progress=None) -> tuple[dict, str]:
    """Gaia DR3 stars brighter than glim within radius (deg) of (ra, dec), epoch 2016.0: ({"RA_ICRS", "DE_ICRS",
    "Gmag"}, where they came from). The offline astrometric extract when it is installed (local, instant; it keeps the 127
    brightest stars of every 14' cell, which in the Milky Way can stop short of glim: plenty for a solution), else
    the sky tiles of the cache; never the network, ``skycache.SkyUnavailable`` when the tiles are not all there."""
    from ..core import sirilcat, skycache
    s = sirilcat.astro_cone(ra, dec, radius, glim)
    if s is not None:
        src = f"the offline Gaia extract ({sirilcat.locate()['astro'].path.name})"
        if s["complete_to"] < glim:
            src += f", complete to G {s['complete_to']:.1f} here"
        return s, src
    t = skycache.gaia_stars([(ra, dec, radius)], ["RA_ICRS", "DE_ICRS", "Gmag"], f"<{glim:.2f}", log=log,
                            progress=progress, label="Gaia stars")
    return t, "the Gaia sky tiles of the cache"


def gaia_bright(ra, dec, radius, glim, log=None, progress=None):
    """Gaia DR3 stars brighter than glim within radius (deg) of (ra, dec): (SkyCoord, G), brightest first. ``progress``:
    told of the stars read."""
    from astropy.coordinates import SkyCoord
    key = (round(ra, 2), round(dec, 2), round(radius, 1), round(glim, 1))
    with _GAIA_LOCK:
        hit = _GAIA_CACHE.get(key)
    if hit is None:
        t, src = bright_stars(ra, dec, radius, float(f"{glim:.2f}"), log, progress)
        ok = np.isfinite(t["RA_ICRS"]) & np.isfinite(t["DE_ICRS"])
        ra_, dec_, g = (np.asarray(t[k], np.float64)[ok] for k in ("RA_ICRS", "DE_ICRS", "Gmag"))
        o = np.lexsort((dec_, ra_, g))              # one order whatever the source
        hit = (SkyCoord(ra_[o], dec_[o], unit="deg"), g[o])
        with _GAIA_LOCK:
            _GAIA_CACHE[key] = hit
        if log is not None:
            log(f"Gaia stars for the astrometry from {src}", "info")
    return hit


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9+]", "", s.lower().replace("nebula", "").replace("galaxy", "")) or s.lower()


#: the names made comparable, kept with the index they come from (issue #115: made again at each call, 15 000 names,
#: 25 ms each time the graph drew its Project block, six times as a project opened). Read only by its callers
_LOCAL: dict = {"index": None, "names": None}
_LOCAL_LOCK = threading.Lock()


def _local_names() -> dict[str, tuple[float, float]]:
    """Object names -> (ra, dec) from the catalogues shipped with the package (core/skyobjects.names_index: Messier,
    NGC, IC, Sharpless with their common names such as 'Whirlpool Galaxy', and the Lynds dark nebulae). Made once per
    index: a new catalogue (``skyobjects.reset``, other files) makes it again."""
    from ..core import skyobjects
    out: dict[str, tuple[float, float]] = {}
    try:
        index = skyobjects.names_index()
    except skyobjects.CatalogueUnavailable:
        return out
    with _LOCAL_LOCK:
        if _LOCAL["index"] is index:
            return _LOCAL["names"]
        for n, (ra, dec, _d) in index.items():
            out.setdefault(_norm(n), (ra, dec))
        _LOCAL.update(index=index, names=out)
    return out


def find_offline(name: str) -> tuple[float, float] | None:
    """(ra, dec) of a named object without the network: the names resolved before (the cache) and the catalogues
    shipped with the package; None when neither knows it (New project checks a target with it, issue #38)."""
    from ..core import skycache
    if not name or not name.strip():
        return None
    p = skycache.find("names.json")
    if p is not None:
        try:
            known = json.loads(p.read_text(encoding="utf-8"))
            if _norm(name) in known:
                return tuple(float(v) for v in known[_norm(name)][:2])
        except (OSError, ValueError):
            pass
    local = _local_names()
    for c in dict.fromkeys([name, name.replace("_", " ")]):
        if _norm(c) in local:
            ra, dec = local[_norm(c)]
            return float(ra), float(dec)
    return None


def resolve_name(name: str, log=None) -> tuple[float, float]:
    """(ra, dec) of a named object, from the names resolved before (the cache) and the catalogues shipped with the
    package; no online service is asked."""
    pos = find_offline(name)
    if pos is None:
        raise StageError(f"'{name}' is not in the deep-sky catalogues on this computer: enter the RA/Dec of the field "
                         "centre")
    if log is not None:
        log(f"'{name}' found in the deep-sky catalogues: RA {pos[0]:.4f} Dec {pos[1]:+.4f}", "info")
    return pos
