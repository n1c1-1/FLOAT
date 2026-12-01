"""Colour calibration: the photometric white balance of the stars, one factor per colour channel.

The colours of a few thousand isolated stars of the field are measured on the stack (aperture photometry, local
background) and compared with the colours their Gaia XP spectra give in the output's RGB (linear sRGB, the white
reference ``white_ref`` rendered neutral: by default Siril's, an average spiral galaxy, ``WHITE_REFS``). For red and
blue, a robust straight line through the stars (measured colour ratio against the catalogue's) gives the factor that
brings the white reference to neutral; green is 1. The camera's channels are not mixed: this is the white balance of the photometric calibrations of the reference program and the reference processing suite
(PCC, SPCC). An earlier version also reconstructed the sensor's sensitivity curves from the stars and fitted a colour
matrix on them; the matrix mixed the channels arbitrarily where the stars do not constrain it (emission lines: the
H-alpha of the Rosette and of the Heart came out magenta) and was taken out.

Outputs: M.npy (3, 3) camera -> linear sRGB (diagonal), color_stars.npz (every catalogue star: measured, expected,
used or why not, for the Inspect mode).

Filters whose files carry a flux calibration in their header (a space telescope's PHOTFLAM and PHOTPLAM) were put in
one flux system by it in the combination (stages/combine.py, stages/image.flux_calibration): their colours are
calibrated, and the block fits no stars (factors 1, said in its log).

When the stars cannot calibrate the colours (fewer measured stars with a spectrum than ``min_stars``, or the field not
identified by Astrometry) and no header calibrates them, ``on_failure`` chooses: no balance (factors 1, the colours as
recorded), the block then ending in orange with its reason (core/stage.Context.fallback), or a failure. A balance
guessed from the image (its sky neutral, its "stars" white on average) is not made: on a galaxy the objects taken for
stars are its clusters and H II regions, and the guess turned the disk cyan.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from pydantic import field_validator

from ..core.params import ADVANCED, Auto, P, StageParams, check_choice
from ..core.stage import Context, Stage, StageError
from .gradient import image_in

XYZ_TO_SRGB = np.array([[3.2404542, -1.5371385, -0.4985314],
                        [-0.9692660, 1.8760108, 0.0415560],
                        [0.0556434, -0.2040259, 1.0572252]])
#: the fit of every catalogue star, for the Inspect mode (``star_fit``)
STARS = "color_stars.npz"
#: what the stage applies
APPLIED = "one factor per colour"
#: what the block does when the stars cannot calibrate the colours (``on_failure``): "fallback", no balance (factors 1)
ON_FAILURE = ("fallback", "stop")
#: the measured stars with a spectrum the calibration needs by default (``min_stars``): the factors' standard error is
#: about the per-star scatter of the colour ratios over the square root of the stars (Theil-Sen is about as efficient
#: as least squares on a normal scatter, Sen 1968): with the 5-7 % scatter of the stars' measured ratios, 50 stars
#: give each factor 0.7-1 %, under the 2 % at which a cast of the sky background begins to show
MIN_STARS = 50
#: the fallback's reasons (the block's tooltip, the run's log and recap), in plain words: the colours are not
#: calibrated, and why
FALLBACK_STARS = "Colors left as recorded, no balance: {why}"
FALLBACK_FIELD = "Colors left as recorded, no balance: the field was not identified"
FALLBACK_CATALOGS = "Colors left as recorded, no balance: no star catalogue of the field"
#: what the log says when the colours are left as recorded
NO_BALANCE = ("no colour balance: the factors stay 1 (red, green and blue as recorded); the stars could not "
              "calibrate the colours and the files carry no flux calibration")
#: what the log says when the combination put the filters in one flux system by their headers
FLUX_CALIBRATED = ("colours from the header flux calibration (AB / F_nu): the filters are in one flux system, no star "
                   "fit, factors 1")

#: what the log says after a combination whose colours are made per filter
PER_FILTER = ("no colour balance: the combination before this block makes its colours per filter (each filter "
              "stretched on its own, then given its hue), so they come from the filters' curves and hues, not from a "
              "balance of the stars; factors 1. Set the combination's Colours to Measured to calibrate them here")

#: a star is saturated as Siril's photometry judges it: a pixel within its aperture at or above the photometry's
#: "maximum pixel value" makes its measure invalid (src/algos/photometry.c, getPhotometryData: a pixel of aperture
#: weight above 0 not inside (minval, maxval) sets valid = FALSE), and the photometric and spectrophotometric colour
#: calibrations leave out the stars whose measure is not valid (src/algos/photometric_cc.c,
#: get_pcc_white_balance_coeffs and get_spcc_white_balance_coeffs: "!photometry->phot_is_valid"). The default maximum
#: is 60000 on the 16-bit scale (initialize_photometric_param: phot_set.maxval = 60000), the same fraction of 1 for a
#: float image (phot_set_adjusted_for_image divides it by USHRT_MAX); Siril (GPL-3.0-or-later), gitlab.com/free-astro/siril
SIRIL_MAXVAL = 60000.0 / 65535.0
#: Siril's aperture weight is above 0 for the pixels whose centre is closer to the star than the radius + 0.5 px
#: (getPhotometryData: f = appRadius - sqrt(r) + 0.5)
SIRIL_APERTURE_MARGIN = 0.5
#: the full range of a linear image read by the Image block: a file's values put on the 16-bit scale
#: (stages/image.py), Siril's unsigned 16-bit range; an image already stretched holds 0-1
FULL_RANGE = 65535.0
#: the white references (``white_ref``): the spectra of Siril's spectrophotometric colour calibration database
#: (gitlab.com/free-astro/siril-spcc-database, wb_refs/, GPL-3.0), shipped unchanged in resources/white_refs (its
#: README): "spiral_galaxy", Siril's default "Average Spiral Galaxy" (the SWIRE templates, Polletta et al. 2007, ApJ
#: 663, 81); "sun", "Star, type G2(v)" (Pickles 1998, PASP 110, 863). Siril offers no blackbody
WHITE_REFS = {"spiral_galaxy": "Average_spiral_galaxy.json", "sun": "Star_g2v.json"}
WHITE_REF_DIR = Path(__file__).resolve().parents[1] / "resources" / "white_refs"


class ColorParams(StageParams):
    on_failure: str = P("fallback", label="If calibration fails", choices=list(ON_FAILURE),
                        help="What the block does when the stars cannot calibrate the colours (too few stars with a "
                             "spectrum in the field, or the field not identified by Astrometry). No balance: the "
                             "colours stay as recorded (factors 1), and the run goes on (the block drawn in orange, "
                             "the reason in its tooltip). Stop: the block fails.",
                        tip="No balance for a run left alone (a night's run); Stop when only calibrated colours will "
                            "do.")
    min_stars: int = P(MIN_STARS, label="Minimum stars", ge=20, le=2000,
                       help="The fewest measured stars with a Gaia spectrum the calibration accepts; with fewer, the "
                            "block takes its fallback or stops.",
                       tip="50 gives each colour factor about 1 % of uncertainty; lower it for a narrow field only "
                           "when its colours can be checked.")
    aperture: float = P(5.0, label="Photometry aperture", level=ADVANCED, ge=1.5, le=30, step=0.5, unit="px",
                        help="Radius of the circular aperture used to measure the colour stars on the stack.",
                        tip="About twice the star FWHM; larger apertures are safer with poor seeing but noisier.")
    white_ref: str = P("spiral_galaxy", label="White reference", choices=list(WHITE_REFS),
                       help="The spectrum rendered as neutral white. Spiral galaxy: the average spectrum of spiral "
                            "galaxies, so that a galaxy's old and young stars together come out white, the stars of "
                            "the field each with its colour. Sun: a star of the Sun's type (G2V) comes out white, a "
                            "galaxy slightly warmer.",
                       tip="This is the physical calibration; Post can still warm or cool the image without "
                           "touching it.")

    @field_validator("on_failure")
    @classmethod
    def _on_failure(cls, v: str) -> str:
        return check_choice("on_failure", v, ON_FAILURE)

    @field_validator("white_ref")
    @classmethod
    def _white_ref(cls, v: str) -> str:
        return check_choice("white_ref", v, WHITE_REFS)


class Color(Stage):
    name = "color"
    title = "Colour calibration"
    description = ("Measures a few thousand isolated stars whose spectrum is known from Gaia XP and sets one factor "
                   "per colour so that their colours come out right, the chosen white reference neutral: the "
                   "photometric white balance of the usual colour calibrations. The colours of the camera are not "
                   "mixed.")
    deps = ("catalogs", "stack", "register")
    Params = ColorParams
    # 2: physical check, camera profiles, synthetic spectra in the matrix fit; 3: saturation from the stack's map;
    # 4: the white point set by the stars' white balance; 5: one factor per colour when no curves are trusted;
    # 6: one factor per colour always: the reconstructed curves and their colour matrix are taken out; 7: without the
    # stack's saturation map, a star is saturated as Siril judges it (a pixel of its aperture at 60000/65535 of the full
    # range), no longer above 45 % of the image's brightest pixels; 8: no balance guessed from the image when the stars
    # cannot calibrate (factors 1), none either after filters put in one flux system by their headers' calibration
    # 9: none after a combination whose colours are made per filter (factors 1, said)
    # 10: the white reference is a spectrum of Siril's database, by default its average spiral galaxy (it was a 5778 K
    # blackbody), integrated on the stars' wavelengths like their spectra
    version = "10"
    key_label = "6"     # the keys' label, frozen (core/stage.Stage.key_label): never change it

    def auto(self, ctx: Context) -> dict[str, Auto]:
        try:
            S = float(ctx.load_json("stack", "drz_meta.json")["scale"])
            f = float(ctx.metric_of("register", "fwhm_px"))
            return {"aperture": Auto(round(max(4.0, 0.7 * f * S), 1), "star FWHM {fwhm:.1f} px x drizzle {scale}",
                                    {"fwhm": f, "scale": S})}
        except Exception:  # noqa: BLE001
            return {}

    def run(self, ctx: Context, p: ColorParams) -> None:
        import colour

        from ..core.workflow import MONO_NO_COLOUR, NOT_APPLICABLE
        if ctx.has("inventory") and ctx.metric_of("inventory", "mono"):
            # a mono camera's frames whose sessions name no filter (the graph greys Color only when they do): the
            # block stands aside, as a greyed one does (the image passes on unchanged), and says why
            self.unit(ctx)
            ctx.metric(NOT_APPLICABLE, MONO_NO_COLOUR)
            ctx.log(f"not applicable: {MONO_NO_COLOUR}; the image passes on unchanged")
            return
        if per_filter(ctx):                            # a combination's colours made per filter: nothing to balance
            self.unit(ctx)
            ctx.metric("per_filter", True)
            ctx.log(PER_FILTER)
            return
        if flux_calibrated(ctx):                       # the filters in one flux system by their headers
            self.unit(ctx)
            ctx.metric("flux_calibrated", True)
            ctx.log(FLUX_CALIBRATED)
            return
        if not ctx.has("catalogs"):                               # the Catalogues step could not be made: left out of
            self.fall_back(ctx, p, FALLBACK_CATALOGS, NO_CATALOGS)            # the run, or failed (the plan says why)
            return
        if ctx.metric_of("catalogs", "solved") is False:          # Astrometry went on without a plate solution
            self.fall_back(ctx, p, FALLBACK_FIELD, NO_FIELD)
            return
        ctx.progress(0.0, "reading the image", force=True)       # the read and the star photometry say nothing otherwise
        img = image_in(ctx).img                       # its sky removed, the Color blocks before it applied (#47)
        xp = np.load(ctx.input("catalogs", "gaia_xp.npz"))
        n_xp = len(xp["x"])
        ctx.progress(0.2, "measuring the stars", force=True)
        sat, clip = star_saturation(ctx)
        table, star_why = (colour_star_table(img, xp["x"], xp["y"], p.aperture, sat, clip) if n_xp
                           else (np.zeros((0, 3)), np.zeros(0, str)))
        idx = np.where(star_why == "")[0]
        cam = table[idx]
        if len(idx) < p.min_stars:
            why = too_few_stars(n_xp, len(idx), p.min_stars, int(np.sum(star_why == "saturated")))
            self.fall_back(ctx, p, FALLBACK_STARS.format(why=why), why)
            return
        ctx.progress(0.5, f"white balance on {len(idx)} stars")
        W_ref = white_xyz(p.white_ref, xp["lam"])
        W_d65 = colour.xy_to_XYZ(colour.CCS_ILLUMINANTS["CIE 1931 2 Degree Standard Observer"]["D65"])
        to_out = XYZ_TO_SRGB @ bradford(W_ref, W_d65)          # XYZ -> the output's RGB, the white reference neutral
        expected = xp["xyz"][idx] @ to_out.T
        wb = star_white_balance(cam, expected)
        M = np.diag(wb["k"]) / float(np.mean(1.0 / wb["k"]))   # a grey of the camera keeps its brightness
        ctx.save("M.npy", M)
        np.savez(ctx.out(STARS), source_kind=APPLIED, **star_fit(xp, table, star_why, idx, M, to_out))
        q = cam @ M.T
        q = q / q.sum(1, keepdims=True)
        e = expected / expected.sum(1, keepdims=True)
        rs = np.hypot(*(q - e)[:, [0, 2]].T)
        ctx.metric("stars", int(len(idx)))
        ctx.metric("white_balance", [round(float(v), 4) for v in wb["k"]])
        ctx.metric("white_balance_stars", wb["stars"])
        ctx.metric("chromaticity_residual", round(float(np.median(rs)), 4))
        ctx.metric("matrix", np.round(M, 4).tolist())
        ctx.log(f"white balance from {wb['stars']} Gaia XP stars: red x {wb['k'][0]:.3f}, blue x {wb['k'][2]:.3f} "
                f"(green 1); colour residual {np.median(rs):.4f}")

    @staticmethod
    def unit(ctx: Context) -> None:
        """Factors 1: the colours as they are."""
        M = np.eye(3)
        ctx.save("M.npy", M)
        ctx.metric("white_balance", [1.0, 1.0, 1.0])
        ctx.metric("matrix", M.tolist())

    @staticmethod
    def fall_back(ctx: Context, p: ColorParams, reason: str, failure: str) -> None:
        """The stars cannot calibrate the colours (``failure`` says why): with ``on_failure`` "stop" the block fails
        with it; else no balance is made (factors 1, the colours as recorded) and the block ends done with its
        fallback (``reason``: the colours left as recorded, and why). No balance is guessed from the image."""
        if p.on_failure == "stop":
            raise StageError(failure)
        ctx.log(failure)
        Color.unit(ctx)
        ctx.log(NO_BALANCE)
        ctx.fallback(reason)


def per_filter(ctx: Context) -> bool:
    """Whether the image Color reads is a combination whose colours are made per filter (stages/combine.py,
    Colours: its metadata's "colours")."""
    try:
        return ctx.load_json("stack", "drz_meta.json").get("colours") == "per_filter"
    except (StageError, OSError, ValueError, AttributeError):
        return False


def flux_calibrated(ctx: Context) -> bool:
    """Whether the image Color reads is a combination whose filters were put in one flux system by their files'
    headers (stages/combine.py: "flux_calibrated")."""
    try:
        return bool(ctx.load_json("stack", "drz_meta.json").get("flux_calibrated"))
    except (StageError, OSError, ValueError, AttributeError):
        return False


#: why the colour stars cannot be had: no Gaia stars of the field to place (the Catalogues step did not run)
NO_CATALOGS = ("the Gaia stars of the field were not available (the Catalogues step did not run or failed): no star "
               "with a spectrum to calibrate the colours on")
#: why the colour stars cannot be had: the field not identified (``on_failure`` "stop")
NO_FIELD = ("the field was not identified (Astrometry continued without plate solution): no star with a spectrum to "
            "calibrate the colours on")


def too_few_stars(n_xp: int, n: int, m: int, saturated: int = 0) -> str:
    """Why ``n`` measured stars of the ``n_xp`` with a spectrum cannot calibrate the colours (``m`` needed): too few
    spectra on this computer while the star spectra are not installed, too few stars with one in this field (a narrow
    field) while they are, or too few of them measurable (``saturated`` of them saturated, others at the edge)."""
    from ..core import sirilcat
    if n_xp >= m:
        return (f"only {n} of the {n_xp} stars with spectra in this field could be measured (minimum {m})"
                + (f", {saturated} saturated" if saturated else ""))
    if not sirilcat.locate()["xp"]:
        return (f"only {n_xp} star spectra of this field are on this computer (minimum {m}): install the star "
                "spectra: Settings › Catalogs & astrometry")
    return f"only {n_xp} stars with spectra in this field (minimum {m})"


def star_white_balance(measured, expected) -> dict:
    """The white balance of the stars, as the spectrophotometric colour calibrations make it (the reference processing suite's SPCC
    [P21], the reference program's SPCC [S13]): for red and blue, a robust straight line through the stars' measured colour ratio
    (c / green) against the ratio their catalogue spectrum gives, evaluated at the ratio of the white reference; the
    factor brings that value to the white reference's. Here the ratios are taken after the colour matrix, against the
    Gaia XP spectra put in the same output space (``measured``, ``expected`` (N, 3); the white reference is (1, 1, 1)
    there), so the white point no longer rests on the matrix's least-squares fit alone: the stars of a demosaiced
    stack have their colours pulled towards grey (RCD takes the fine detail of red and blue from green), which makes
    the fitted sensitivity curves overlap and moved heart's white from BP-RP 0.88 to 0.71. The line is Theil-Sen's
    (the median of the pairwise slopes, Sen 1968), robust to the per-star scatter. Returns {"k": (3,) factors (green
    1), "stars": the stars used, "at_white": the measured red and blue ratios at the white reference}.

    [P21] the reference processing suite SpectrophotometricColorCalibration documentation (2022): the calibration factors are the
    fitted functions evaluated at the white reference; [S13] the reference program 1.2 documentation, Spectrophotometric Color
    Calibration."""
    from scipy.stats import theilslopes
    m, e = np.asarray(measured, float), np.asarray(expected, float)
    ok = np.isfinite(m).all(1) & np.isfinite(e).all(1) & (m > 0).all(1) & (e > 0).all(1)
    k = np.ones(3)
    at = [1.0, 1.0]
    if ok.sum() < 20:
        return {"k": k, "stars": int(ok.sum()), "at_white": at}
    for j, c in enumerate((0, 2)):
        x, y = e[ok, c] / e[ok, 1], m[ok, c] / m[ok, 1]
        slope, intercept = theilslopes(y, x)[:2]
        v = float(intercept + slope * 1.0)
        if np.isfinite(v) and v > 0:
            k[c] = 1.0 / v
            at[j] = v
    return {"k": k, "stars": int(ok.sum()), "at_white": at}


def saturation_map(ctx: Context, clipped: bool = False) -> np.ndarray | None:
    """The stack's map of the pixels with samples near saturation (``stack.SATURATION``, layer 0), or with clipped
    samples (``clipped``, layer 1); None for a stack made before it kept one."""
    from .stack import SATURATION
    try:
        f = Path(ctx.input("stack", SATURATION))
    except StageError:
        return None
    return np.load(f)[1 if clipped else 0] if f.is_file() else None


def full_range(ctx: Context) -> float:
    """The full range of the stack's values: 1 for an image already stretched (stages/image.save_stretched), else
    FULL_RANGE (the Image block's files on the 16-bit scale)."""
    try:
        meta = ctx.load_json("stack", "drz_meta.json")
    except (StageError, OSError, ValueError):
        return FULL_RANGE
    return 1.0 if meta.get("stretched") else FULL_RANGE


def clip_map(a: np.ndarray, full: float = FULL_RANGE) -> np.ndarray:
    """The pixels of an image (3, H, W) with a value at or above Siril's photometric maximum (SIRIL_MAXVAL of the
    full range ``full``) in any colour: (H, W) bool."""
    t = np.float32(SIRIL_MAXVAL * full)
    out = np.zeros(a.shape[1:], bool)
    for c in range(a.shape[0]):
        out |= np.asarray(a[c]) >= t
    return out


def star_saturation(ctx: Context) -> tuple[np.ndarray | None, np.ndarray | None]:
    """How the colour stars are judged saturated: (the stack's saturation map, None) when it keeps one; else (None,
    the stack's pixels at Siril's maximum, ``clip_map``), judged on the stack's own values (before the blocks before
    Color move them); (None, None) when the stack cannot be read (the stars then judged on the image Color reads)."""
    sat = saturation_map(ctx)
    if sat is not None:
        return sat, None
    try:
        a = ctx.load("stack", "drz_full.npy", mmap=True)
    except (StageError, OSError):
        return None, None
    return None, clip_map(a, full_range(ctx))


def clipped_in_aperture(clip: np.ndarray, x, y, aperture: float) -> np.ndarray:
    """For each star at (x, y), whether a pixel of ``clip`` (H, W) lies in its aperture as Siril's photometry weighs
    it: the pixel's centre closer to the star than the radius + SIRIL_APERTURE_MARGIN."""
    H, W = clip.shape
    x, y = np.asarray(x, float), np.asarray(y, float)
    R = float(aperture) + SIRIL_APERTURE_MARGIN
    n = int(np.ceil(R)) + 1
    cx, cy = np.round(x).astype(int), np.round(y).astype(int)
    hit = np.zeros(len(x), bool)
    for dy in range(-n, n + 1):
        for dx in range(-n, n + 1):
            px, py = cx + dx, cy + dy
            m = (px >= 0) & (px < W) & (py >= 0) & (py < H) & ((px - x) ** 2 + (py - y) ** 2 < R * R)
            hit[m] |= clip[py[m], px[m]]
    return hit


def colour_stars(img, x, y, aperture, sat=None, clip=None):
    """The colour stars of a stack: the catalogue stars at (x, y) away from the edges, measured in the aperture,
    positive in every channel and unsaturated (``colour_star_table``). Returns (their indices in x, their camera
    fluxes (N, 3))."""
    flux, why = colour_star_table(img, x, y, aperture, sat, clip)
    ok = why == ""
    return np.where(ok)[0], flux[ok]


#: why a catalogue star is not a colour star (``colour_star_table``)
STAR_REASONS = {"edge": "within 50 px of the edge of the stack",
                "not_finite": "no measure (empty pixels in its aperture)",
                "not_positive": "no positive flux in every channel (faint or on a dark background)",
                "saturated": "saturated: near saturation in a frame, or at the top of the image's range"}


def colour_star_table(img, x, y, aperture, sat=None, clip=None):
    """Every catalogue star at (x, y) as ``colour_stars`` judges it: (camera fluxes (N, 3), NaN for the stars too close
    to the edge to be measured; why each one is left out, '' for a colour star, else a key of STAR_REASONS).

    Saturated: with the stack's map ``sat`` (``saturation_map``), a sample near saturation within the aperture (one
    pixel more); without it (an image file, a stack made before it kept one), as Siril judges it: a pixel of the
    aperture at or above its photometric maximum (``clip``: ``clip_map`` of the stack; by default that of ``img``)."""
    Hh, Ww = img.shape[1:]
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = (x > 50) & (x < Ww - 50) & (y > 50) & (y < Hh - 50)
    flux, _peak = star_photometry(img, np.c_[x[m], y[m]], aperture)
    if sat is not None and sat.shape == (Hh, Ww):
        from scipy.ndimage import maximum_filter
        r = int(np.ceil(aperture)) + 1
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        near = maximum_filter(np.asarray(sat) > 0, footprint=xx ** 2 + yy ** 2 <= r * r)
        unsat = ~near[np.round(y[m]).astype(int), np.round(x[m]).astype(int)]
    else:
        if clip is None or clip.shape != (Hh, Ww):
            clip = clip_map(img)
        unsat = ~clipped_in_aperture(clip, x[m], y[m], aperture)
    ok = (flux > 0).all(1) & unsat & np.isfinite(flux).all(1)
    why_m = np.where(~np.isfinite(flux).all(1), "not_finite",
                     np.where(~(flux > 0).all(1), "not_positive", np.where(~ok, "saturated", "")))
    out = np.full((len(x), 3), np.nan)
    out[m] = flux
    why = np.full(len(x), "edge", dtype=object)
    why[m] = why_m
    return out, why.astype(str)


def star_fit(xp, table, why, idx, M, to_out) -> dict[str, np.ndarray]:
    """Every catalogue star of ``xp`` (gaia_xp.npz) as the stage saw it: position (stack pixels), measured camera
    fluxes ``flux`` (NaN when not measured) and ``reason`` ('' for a colour star), ``used`` (the colour stars ``idx``),
    the colour of its spectrum (``cat_xy``, rg chromaticity in the output's RGB) and the one the white balance ``M``
    gives from its measured colour (``pred_xy``), their distance ``resid``, and the camera fluxes the white balance
    expects from the spectrum (``cam_pred``)."""
    x = np.asarray(xp["x"], float)
    n = len(x)
    used = np.zeros(n, bool)
    used[idx] = True
    out_rgb = np.asarray(xp["xyz"], float) @ np.asarray(to_out, float).T
    cat = out_rgb / out_rgb.sum(1, keepdims=True)
    cam = np.asarray(table, float)[idx]
    q = cam @ np.asarray(M, float).T
    q = q / q.sum(1, keepdims=True)
    pred = np.full((n, 2), np.nan)
    pred[idx] = q[:, :2]
    resid = np.full(n, np.nan)
    resid[idx] = np.hypot(*(pred[idx] - cat[idx, :2]).T)
    return {"x": x, "y": np.asarray(xp["y"], float), "source": np.asarray(xp["source"]), "g": np.asarray(xp["g"]),
            "flux": np.asarray(table, float), "reason": np.asarray(why, str), "used": used,
            "resp_keep": np.ones((n, 3), bool), "cat_xy": cat[:, :2], "pred_xy": pred, "resid": resid,
            "cam_pred": out_rgb @ np.linalg.inv(np.asarray(M, float)).T, "M_xyz": np.asarray(M, float)}


def white_spectrum(ref: str = "spiral_galaxy") -> tuple[np.ndarray, np.ndarray]:
    """A white reference of ``WHITE_REFS`` as the database gives it: (wavelengths in nm, relative flux per
    wavelength)."""
    import json
    if ref not in WHITE_REFS:
        raise StageError(f"unknown white reference {ref!r} (known: {', '.join(WHITE_REFS)})")
    d = json.loads((WHITE_REF_DIR / WHITE_REFS[ref]).read_text(encoding="utf-8"))[0]
    lam = np.asarray(d["wavelength"]["value"], float)
    scale = {"angstrom": 0.1, "nm": 1.0, "micrometer": 1e3, "m": 1e9}[d["wavelength"].get("units", "angstrom")]
    return lam * scale, np.asarray(d["values"]["value"], float)


def white_xyz(ref: str = "spiral_galaxy", lam=None) -> np.ndarray:
    """The XYZ of a white reference (Y = 1), integrated as the stars' Gaia XP spectra are (stages/catalogs._xyz) on
    their wavelengths ``lam`` (nm; by default the catalogue's 2 nm grid, 336-1020 nm). As Siril does
    (src/algos/spcc.c, init_xpsampled_from_library), the reference is brought to those wavelengths by Akima
    interpolation, 0 outside its range. Its values are a flux per wavelength like the stars' spectra: Siril multiplies
    both by the wavelength to count photons (src/io/spcc_json.c for the references, src/algos/spcc.c flux_to_relcount
    for the stars), a factor common to the two that the CIE colour of an energy spectrum leaves out."""
    from scipy.interpolate import Akima1DInterpolator

    from .catalogs import _xyz
    x, n = white_spectrum(ref)
    lam = np.arange(336.0, 1021.0, 2.0) if lam is None or len(lam) == 0 else np.asarray(lam, float)
    inside = (lam >= x[0]) & (lam <= x[-1])
    f = np.zeros_like(lam)
    f[inside] = np.maximum(Akima1DInterpolator(x, n)(lam[inside]), 0.0)
    xyz = _xyz(lam, f[None])[0]
    return xyz / xyz[1]


def bradford(src_white, dst_white):
    Mb = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]])
    s, d = Mb @ src_white, Mb @ dst_white
    return np.linalg.inv(Mb) @ np.diag(d / s) @ Mb


def star_photometry(img, xy, r_ap):
    """Aperture photometry with local annulus background: flux (N, 3), peak (N, 3)."""
    from photutils.aperture import ApertureStats, CircularAnnulus, CircularAperture, aperture_photometry
    ap = CircularAperture(xy, r=r_ap)
    an = CircularAnnulus(xy, r_in=2.5 * r_ap, r_out=3.6 * r_ap)
    flux, peak = [], []
    for c in range(3):
        bk = ApertureStats(img[c], an, sigma_clip=None).median
        st = ApertureStats(img[c], ap)
        f = aperture_photometry(img[c], ap)["aperture_sum"].data - bk * ap.area
        flux.append(f)
        peak.append(st.max)
    return np.stack(flux, 1), np.stack(peak, 1)
