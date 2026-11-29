"""The settings of each block, sorted by use rather than by engine module, and how one setting is shown.

Two kinds of settings:
* "engine": a setting the engine has (``api.describe``: its value, its suggestion and why, its bounds), placed in a group
  of a block by the catalogue below; the ones the catalogue does not place go to "Other settings" of their block, so
  that no setting of the engine is out of reach;
* "new" (◇): a setting the engine does not have yet. Shown in Spec mode only, disabled and marked ◇, so that the
  panel doubles as the list of the engine work. Its value is never stored and never changes a key.

Levels: "normal" (always shown), "expert" (Advanced settings), "system" (speed, memory, reproducibility: kept apart).

Texts are in English and go through ``_()`` when shown: ``resolve()`` returns the label, help, tip, reason, unit and
choices already translated (the engine's reasons through ``texts.format_reason``, with a decimal comma in French);
group titles are translated by ``step_settings()``. The settings of a stage come from ``ProjectModel.params`` (the
worker's ``describe``, cached): ``step_settings`` gives what it has, ``loading`` says whether some are still on their
way. ``SettingRow`` (with its ``RangeBar``) is the editor of one setting.
"""
from __future__ import annotations

import math

from PySide6.QtCore import QLocale, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QCheckBox, QComboBox, QDoubleSpinBox, QFrame, QLineEdit, QPushButton, QSpinBox, QWidget

from .. import texts
from . import prefs
from .i18n import _, language
from .widgets import ACCENT, WARN

AS_TODAY = "as the engine does today"
NO_ZONE = "none"                    # value of a "zone" setting with nothing drawn


def E(stage, name, level="normal", label=None, help=None, unit=None, method=None, kinds=None):   # noqa: A002 - the catalogue's words
    """An engine setting; ``method``: the stacking method it belongs to (shown only with it), None for every method;
    ``kinds``: shown only for these instrument types of the Synthetic stars block."""
    return dict(kind="engine", stage=stage, name=name, level=level, label=label, help=help, unit=unit, method=method,
                kinds=kinds)


def N(stage, key, label, typ, default, help, level="normal", choices=None, lo=None, hi=None, step=None,   # noqa: A002
      unit="", reason="", method=None):
    return dict(kind="new", stage=stage, name="new_" + key, level=level, label=label, help=help, type=typ,
                default=default, choices=choices, min=lo, max=hi, step=step, unit=unit, reason=reason, method=method)


CATALOG = {
    "calibration": [
        ("Masters", [
            N("calibrate", "darks_combine", "Dark combination", "choice", "Average with rejection",
              "How the darks are merged into a master.",
              choices=["Average with rejection", "Median", "Average"], reason=AS_TODAY),
            N("calibrate", "dark_scaling", "Dark scaling", "bool", False,
              "Scales the thermal signal of the master to each frame: useful when the temperature changed during the "
              "night or the darks were taken at another temperature."),
        ]),
        ("Cosmetic correction", [
            E("calibrate", "hot_sigma", help="A pixel of the master dark that exceeds its neighbours by this share of "
                                             "a light's sky noise, and by 3 times the master dark's own noise, is "
                                             "excluded and filled from its neighbours."),
            E("calibrate", "hot_from_lights", help="Also looks for hot pixels in the lights themselves, not only in "
                                                   "the darks."),
            E("calibrate", "hot_method"),
            N("calibrate", "cold_pixels", "Cold pixels", "bool", False,
              "Excludes pixels that are too dark (dead) the same way as hot pixels."),
        ]),
        ("Flats", [
            E("calibrate", "flat_defect", help="A flat defect deeper than this threshold (dust, scratch) is "
                                               "corrected."),
            E("calibrate", "flat_scale_px", "expert", help="Keeps only the large scales of the flat (the "
                                                           "vignetting)."),
        ]),
        ("Sensor", [
            E("calibrate", "saturation", "expert", help="Fraction of the white level above which a pixel counts as "
                                                        "saturated."),
            E("inventory", "max_lights", "expert", help="Uses only the first N frames; 0 = all."),
        ]),
        ("System", [E("calibrate", "workers", "system")]),
        ("Debayer", [
            N("calibrate", "debayer", "Debayer method", "choice", "RCD", "How the colour of each pixel is rebuilt "
              "from the Bayer matrix. Not used with Bayer drizzle.", choices=["RCD", "VNG", "AHD", "Bilinear"]),
            N("calibrate", "cfa_pattern", "CFA pattern", "choice", "From header", "Forces the Bayer pattern when the "
              "file header is wrong.", choices=["From header", "RGGB", "BGGR", "GRBG", "GBRG"], level="expert"),
        ]),
        ("Flat calibration", [
            N("calibrate", "flat_offset", "Flat offset", "choice", "Bias from library", "What is subtracted from the "
              "flats before they divide the lights.", choices=["Bias from library", "Dark flats",
                                                               "Camera black level"]),
            N("calibrate", "pedestal", "Output pedestal", "int", 0, "Added after calibration so that no pixel goes "
              "negative.", lo=0, hi=1000, step=10, unit="ADU", level="expert"),
        ]),
    ],
    "alignement": [
        ("Reference", [
            N("register", "reference", "Reference frame", "choice", "Automatic: the sharpest",
              "The frame all the others are aligned on. Picked in the sources: the frame shown in the viewer.",
              choices=["Automatic: the sharpest", "Picked in the sources"], reason=AS_TODAY),
        ]),
        ("Detected stars", [
            E("register", "detect_sigma", help="A star must exceed this threshold (in background noise sigmas) to "
                                               "be used for registration."),
            E("register", "max_stars", "expert", help="The brightest ones, at most this number per frame."),
        ]),
        ("Distortion", [
            N("register", "transform", "Transformation model", "choice", "Automatic",
              "How a frame is warped to match the reference. The polynomials follow the distortion of a wide-field "
              "lens.",
              choices=["Automatic", "Rotation and translation", "Homography", "Polynomial, degree 2",
                       "Polynomial, degree 3"], reason=AS_TODAY),
            N("register", "distortion", "Distortion correction", "choice", "Automatic", "Field distortion between "
              "frames (wide fields, mosaics).", choices=["Automatic", "None", "SIP polynomial", "Thin-plate splines"]),
            N("register", "framing", "Framing", "choice", "Reference frame", "The area of the stacked image.",
              choices=["Reference frame", "Union (maximum)", "Intersection (minimum)", "Centre of gravity"]),
        ]),
        ("System", [E("register", "workers", "system")]),
    ],
    "selection": [
        ("Other criteria", [
            N("stack", "max_background", "Maximum background", "float", 0.0,
              "Excludes frames with a too bright background (Moon, dawn, headlights), as a multiple of the median "
              "background; 0 = no threshold.", lo=0.0, hi=5.0, step=0.1, unit="× median"),
            N("stack", "min_roundness", "Min roundness", "float", 0.0,
              "Excludes frames with elongated stars (wind, tracking); 1 = perfectly round, 0 = no threshold.",
              lo=0.0, hi=1.0, step=0.05),
            N("stack", "keep_best", "Keep best", "int", 100,
              "After the thresholds, keeps only this percentage of the best frames.", lo=10, hi=100, step=5,
              unit="% of frames"),
        ]),
        # the rule itself; the panel draws these rows above the thresholds (panel.Panel.selection)
        ("Rule", [
            E("stack", "selection"),
            E("stack", "selection_transparency", "expert"),
        ]),
    ],
    # the method itself is chosen on the cards above the settings (panel.Panel.stack_methods); each method shows only
    # its own settings (``method=``) and the ones both use
    "empilement": [
        ("Drizzle", [
            E("stack", "scale", method="drizzle"),
            E("stack", "pixfrac", help="The size of the drop each raw pixel deposits on the fine grid.",
              method="drizzle"),
            N("stack", "drizzle_kernel", "Drizzle kernel", "choice", "Square", "The shape each input pixel drops on "
              "the output grid.", choices=["Square", "Point", "Turbo", "Gaussian", "Lanczos-3"], level="expert",
              method="drizzle"),
        ]),
        ("Classic stack", [
            E("stack", "classic_debayer", label="Debayering",
              help="How the missing colours of each pixel are interpolated: RCD (sharp, round stars), or bilinear.",
              method="classic"),
            E("stack", "classic_interpolation", label="Interpolation",
              help="How each frame is resampled onto the reference frame: Lanczos-4 (sharper), or bilinear.",
              method="classic"),
            E("stack", "classic_clamping", label="Clamping",
              help="Holds back the dark rings Lanczos-4 draws around bright stars: a bilinear guide, a clamping of "
                   "its negative lobes, or none.", method="classic"),
            E("stack", "classic_rejection", label="Rejection",
              help="How outlier pixels (satellites, planes, cosmic rays) are rejected. Automatic: chosen by the "
                   "number of frames (percentile under 6 frames, winsorized sigma clipping from 6 to 15, linear fit "
                   "clipping from 16).", method="classic"),
            E("stack", "classic_cfa_balance", method="classic"),
            E("stack", "classic_combination", method="classic"),
        ]),
        ("Pixel rejection", [
            E("stack", "drizzle_rejection", method="drizzle"),
            N("stack", "rejection", "Rejection method", "choice", "Automatic: around the median",
              "How outlier pixels (satellites, planes, cosmic rays) are removed.",
              choices=["Automatic: around the median", "Sigma clipping", "Winsorized sigma clipping",
                       "Linear fit clipping", "Generalized ESD"], reason=AS_TODAY, method="drizzle"),
            E("stack", "kappa", help="A sample farther from the mean of the samples at its point than this many "
                                     "measured standard deviations is rejected.", method="drizzle"),
            N("stack", "split_thresholds", "Separate thresholds", "bool", False,
              "By default the same threshold applies to too bright and too dark pixels. Separate, bright trails can "
              "be rejected harder.", method="drizzle"),
        ]),
        ("Normalization", [
            N("stack", "normalization", "Frame normalization", "choice", "Automatic: offset and scale",
              "Brings all the frames to the same background level and scale before combining them, despite a "
              "changing Moon or haze.",
              choices=["Automatic: offset and scale", "Offset only", "None"], reason=AS_TODAY),
        ]),
        ("Fixed sensor pattern", [
            E("stack", "pattern_removal", "expert", help="Removes a fixed pattern estimated on the frames (bands, "
                                                         "streaks)."),
            E("stack", "pattern_frames", "expert", help="Number of frames used to estimate this pattern."),
        ]),
    ],
    "demi_piles": [
        ("Half-stacks", [
            E("stack", "half_block", "expert", help="The frames are split between the two half-stacks in blocks of "
                                                    "this number, so that each covers the whole night."),
        ]),
    ],
    "astrometrie": [
        ("Initial position", [
            E("astrometry", "target"), E("astrometry", "ra"), E("astrometry", "dec"), E("astrometry", "focal_mm"),
        ]),
        ("Plate solving", [
            E("astrometry", "sip_order", "expert", help="Degree of the polynomial that describes the optical "
                                                        "distortion."),
            E("astrometry", "blind", "expert", help="Finds the field without knowing the center or the object."),
            E("astrometry", "search_offsets", "expert", help="How far to search around the given center, as a "
                                                             "fraction of the field."),
            E("astrometry", "pixel_um", "expert", help="Pixel size of the sensor; empty = read from the files."),
            E("astrometry", "scale", "expert", help="Arcseconds per pixel; empty = computed."),
        ]),
        ("Fallback", [E("astrometry", "on_failure")]),
        ("H-alpha survey", [
            E("surveys", "survey", help="The professional H-alpha map of the field: where the faint nebulosity is, so "
                                        "that the Gradient block takes no sky sample there."),
            E("surveys", "min_coverage", "expert", help="Below this share of the field covered by NSNS, Finkbeiner's "
                                                        "all-sky map is used."),
        ]),
        ("System", [E("catalogs", "cell_deg", "system", help="Size of the sky tiles requested from the Gaia "
                                                             "catalogue.")]),
    ],
    "couleur": [
        ("White reference", [
            N("color", "white_ref", "White reference", "choice", "The Sun",
              "What should appear white.",
              choices=["The Sun", "Average of the field stars", "Average spiral galaxy", "Custom temperature"],
              reason=AS_TODAY),
            E("color", "white_temp", label="White temperature",
              help="The temperature of this reference; 5778 K is that of the Sun."),
            N("color", "neutral_zone", "Background area", "choice", "Automatic: nebula-free",
              "Where the sky background is made neutral grey.",
              choices=["Automatic: nebula-free", "Drawn on the image"], reason=AS_TODAY),
        ]),
        ("Color measurement", [
            E("color", "aperture", "expert", help="Radius of the light measurement of each star."),
        ]),
        ("Fallback", [E("color", "on_failure"), E("color", "min_stars")]),
        ("Color stars (Gaia)", [
            E("catalogs", "xp_gmin", "expert", help="Magnitude of the brightest star used for the color."),
            E("catalogs", "xp_gmax", "expert", help="Magnitude of the faintest."),
            E("catalogs", "xp_max", "expert", help="Maximum number of stars used."),
        ]),
    ],
    "debruitage:generique": [
        ("Speed", [E("denoise", "fast")]),
    ],
    "debruitage:affine": [
        ("Adaptation to the image", [
            E("denoise", "adaptation", help="How long the network learns this image's noise before denoising it."),
        ]),
        ("Speed", [E("denoise", "fast")]),
        ("System", [E("denoise", "seed", "system")]),
    ],
    "synth:measured": [],
    "synth:instrument": [
        ("Instrument", [
            E("synth_stars", "instrument"),
            E("synth_stars", "diameter_mm"),
            E("synth_stars", "obstruction", kinds=("newton", "sct")),
            E("synth_stars", "spider_arms", kinds=("newton",)),
            E("synth_stars", "spider_mm", kinds=("newton",)),
            E("synth_stars", "angle_deg", kinds=("newton",)),
            E("synth_stars", "seeing_px"),
        ]),
    ],
    "deconv:neural": [],
    "deconv:psf": [
        ("Deconvolution", [
            E("deconv", "iterations"),
            E("deconv", "regularization", "expert"),
        ]),
    ],
    "fond:simple": [
        ("Sky gradient", [
            E("gradient", "degree", help="1: a tilted plane; 2 or 3: a more flexible surface, for wide fields."),
            E("gradient", "object_clip", "expert", help="Areas brighter than this threshold are not used to "
                                                        "measure the background."),
        ]),
    ],
    "fond:rbf": [
        ("Sky gradient", [
            E("gradient", "rbf_smooth"),
            E("gradient", "object_clip", "expert", help="Grid samples brighter than this threshold are left out."),
        ]),
    ],
    "fond:auto": [
        ("Sky gradient", [
            E("gradient", "scale"), E("gradient", "smoothness"),
        ]),
        ("Structure protection", [
            E("gradient", "protect"), E("gradient", "protect_threshold"), E("gradient", "protect_sigmas"),
            E("gradient", "protect_amount"),
        ]),
        ("Strong gradients", [
            E("gradient", "simplified"), E("gradient", "simple_degree"),
        ]),
        ("System", [E("gradient", "downsample", "system")]),
    ],
    "post": [
        ("Stretch", [
            N("render_simple", "stretch", "Stretch", "choice", "Engine (statistical)", "How the linear output is "
              "made non-linear for Post. Post's sliders and the Stretch filter act after it.",
              choices=["Engine (statistical)", "GHS", "Arcsinh", "Histogram (STF)", "None: linear output"]),
            E("render_simple", "linked", label="Linked channels", help="The same stretch for the three channels: "
                                                                       "the colours stay as calibrated."),
        ]),
    ],
}
# the engine's settings that no panel shows: the project or the options set them, or a block control owns them
HIDDEN = {("stack", "exclude"), ("stack", "min_transparency"), ("stack", "max_fwhm_ratio"),
          ("render_simple", "stretch"), ("stack", "method"), ("gradient", "method"), ("denoise", "method"),
          ("gradient", "sample_points"), ("gradient", "exclude_ellipses"), ("gradient", "exclude_brush"),
          ("gradient", "avoid_emission"),                  # the editor's Away from emission, under Generate the grid
          ("gradient", "samples")}                         # and its density (issue #15: shown once, by the grid)
#: the stacking method: chosen on the cards of the Stacking panel, never as a row
STACK_METHOD = ("stack", "method")
#: the stacking methods' names and what each does, by the engine's key (an engine method missing here shows its
#: engine label): the list itself and the advice are the engine's (``stack_methods``, ``method_advice``)
METHOD_TEXTS = {
    "drizzle": ("Drizzle", "Each raw pixel is dropped at its exact place on the output grid: no debayering, no "
                           "interpolation. Best with many dithered frames."),
    "classic": ("Classic stack", "Each frame is resampled onto the reference (Lanczos-4), colour frames debayered "
                                 "first (RCD), then combined with a rejection chosen by the number of frames. Best "
                                 "with few or barely dithered frames."),
}
OUTPUT_STAGES = ("render_simple",)
# the usage tips of the settings, by (stage, setting) (the engine's own tip wins when it has one)
TIPS = {
    ("astrometry", "target"): "Not needed when the center is given or when the FITS files hold the pointing.",
    ("astrometry", "focal_mm"): "Read from the files when the camera records it; telescopes usually do not. Empty, "
                                "the solver searches for the scale (a few minutes).",
    ("astrometry", "scale"): "206.265 × pixel size (µm) / focal length (mm), divided by the drizzle scale.",
    ("astrometry", "blind"): "Works for fields wider than about 1°; needs the star data installed (Settings › "
                             "Catalogs & astrometry; a run downloads them first when they are missing).",
    ("astrometry", "sip_order"): "3 for refractors with a reducer and for wide fields; 2 for small fields; 0 = pure "
                                 "tangent plane.",
    ("calibrate", "hot_sigma"): "Low values (0.5 to 1) exclude more pixels; with many frames this costs nothing. "
                                "Raise it if more than about 5 % of the pixels are excluded.",
    ("calibrate", "flat_defect"): "0.3 = 30 %. Lower it if dust remains visible after calibration.",
    ("calibrate", "flat_scale_px"): "About 40 px removes the dust and keeps the vignetting.",
    ("calibrate", "saturation"): "Keep the default, unless the star cores look clipped or rings appear around the "
                                 "bright stars.",
    ("calibrate", "workers"): "By default, the number of CPU cores minus two (12 at most).",
    ("color", "aperture"): "About twice the star size; larger, it is safer in poor seeing, but noisier.",
    ("color", "white_temp"): "This is the physical calibration; the render can still warm or cool the image without "
                             "touching it.",
    ("inventory", "max_lights"): "Useful for a quick test of the whole chain; keep 0 for the real run.",
    ("register", "detect_sigma"): "Lower it (5) for very short or very faint frames; raise it in very dense Milky Way "
                                  "fields to keep only clean stars.",
    ("stack", "scale"): "1.5 for most setups with tens of frames; 2 only with many well-dithered frames and small "
                        "stars; 1 when the stars are large (over 5 px) or the frames few. Higher costs memory and "
                        "adds noise.",
    ("stack", "pixfrac"): "Smaller, the image is sharper but noisier, with a risk of holes; 0.6 to 0.8 is the usual "
                          "range.",
    ("stack", "kappa"): "Higher, it rejects less; lower (2 to 3), it removes more trails, but can eat into the "
                       "star cores in poor seeing.",
    ("stack", "pattern_removal"): "Off by default: on some stacks the estimate also held the traces of the faint "
                                  "stars, and subtracting it drew the streaks it was meant to remove.",
}
UNITS = {"x median": "× median", "frames": "frames", "deg": "°", "sigma": "σ", "x": "×", "G mag": "G",
         "arcsec/px": "″/px", "e-/ADU": "e⁻/ADU", "um": "µm", "x field": "× field", "x noise": "× noise",
         "x sky noise": "× sky noise", "x white level": "× white level"}
# where each stage is computed, as the chain names it
STAGE_STEP = {"inventory": "Calibration", "calibrate": "Calibration", "register": "Registration",
              "stack": "Stacking", "astrometry": "Astrometry", "catalogs": "Astrometry", "surveys": "Astrometry",
              "reference": "Astrometry", "color": "Color", "denoise": "Denoise", "gradient": "Gradient",
              "render_simple": "Output", "star_removal": "Stars"}
ENGINE_LEVEL = {"basic": "normal", "advanced": "expert", "expert": "expert", "system": "system"}
TYPES = {"int": "int", "float": "float", "bool": "bool", "str": "str", "float | None": "optfloat"}


# ======================================================================== resolving a setting for a workflow
def catalog_key(p, step: str) -> str:
    step = step.split("@", 1)[0]                     # a session's block: the block's catalogue (issue #43)
    base = step.partition("~")[0]                    # a block placed twice ("fond~2"): the same catalogue (round 4)
    if base in ("fond", "debruitage", "deconv", "synth"):
        from .model import method_of  # the node's own method: Gradient 2 may differ from Gradient 1
        return f"{base}:{method_of(p, step)}"
    return base


def _stage_of(s, p, it: dict, sid: str | None = None, num: str = "") -> str | None:
    """The stage of a catalogue item, when the workflow has it; for a session's block (``sid``, issue #43), that
    session's instance ("calibrate@2"): the settings of that session; for a block placed twice (``num``, "fond~2"),
    its own stage ("gradient~2"): the items of a shared stage (the first block's catalogs) are not its own."""
    sid = _own_session(s, p, sid)
    st = f"{it['stage']}@{sid}" if sid is not None else f"{it['stage']}~{num}" if num else it["stage"]
    return st if st in s.all_stages(p) else None


def _own_session(s, p, sid: str | None) -> str | None:
    """The session whose own stages ("calibrate@2") a session's block reads; None when the workflow has none of that
    session (it stacks that session alone: its block's settings are the workflow's own stages, as
    graphnode.BlockMap.session_stages has them)."""
    if sid is None:
        return None
    return sid if any(x.endswith("@" + sid) for x in s.all_stages(p)) else None


def _split(step: str) -> tuple[str, str | None]:
    """A block key and its session: "calibration@2" → ("calibration", "2")."""
    return (step.split("@", 1)[0], step.split("@", 1)[1]) if "@" in step else (step, None)


def _covered() -> set[tuple[str, str]]:
    """The engine settings the catalogue places."""
    return {(it["stage"], it["name"]) for groups in CATALOG.values() for _t, items in groups for it in items
            if it["kind"] == "engine"}


COVERED = _covered()


def user_changed(stage: str, name: str, info) -> bool:
    """Whether a setting is the user's change: the file writes every setting (at its default when nobody changed it),
    so a stored value is a change only when it is not the stage's current default; an automatic field's stored value
    always is (it means "not automatic")."""
    if info.origin != "user":
        return False
    from .graphmodel import EXPLICIT_DEFAULTS
    if not EXPLICIT_DEFAULTS:                         # stored means changed while the file writes only changes
        return True
    from ..core import workflow as wfl
    from ..core.store import key_rules
    if name in key_rules().auto_fields(wfl.base(stage.split("@")[0])):
        return True
    return info.value != info.default


def _reason_text(s, info, stage: str) -> str:
    """Why the engine suggests this value, in the language shown (a decimal comma in French)."""
    lang = language()
    if not info.suggestion_known:
        return _("computed once the previous blocks are done")
    if info.reason:
        return texts.format_reason(info.reason, info.reason_args, lang)
    mem = s.reason_for(stage, info.name)
    if mem is not None:
        return texts.format_reason(mem[0], mem[1], lang)
    return _("engine default") if info.suggested == info.default else _("computed from the data")


def _is_image(w) -> bool:
    from ..core.project2 import is_image
    return is_image(w)


def resolve(s, p, step: str, it: dict, stage: str | None = None) -> dict | None:
    """The setting as shown: label, help, tip, value, suggestion, reason, bounds; None when not in this workflow (or
    when the worker has not described its stage yet). The texts are translated here, at display time."""
    step, sid = _split(step)
    stage = stage or _stage_of(s, p, it, sid, step.partition("~")[2])
    if stage is None:
        return None
    r = dict(it, stage=stage, cat_stage=it["stage"], step_key=step, key=f"{stage}.{it['name']}", locked=False,
             drift=False)
    if it["kind"] == "engine":
        info = s.param_info(p, stage, it["name"])
        if info is None or info.level == "internal" or info.type == "list":
            return None
        typ = TYPES.get(info.type, "str")
        choices = [(v, texts.choice_label(v, language())) for v in info.choices] if info.choices else None
        if choices:
            typ = "choice"
        lo = info.ge if info.ge is not None else info.gt
        hi = info.le if info.le is not None else info.lt
        tip = info.tip or TIPS.get((stage, it["name"]), "")
        r.update(label=_(it["label"] or info.label), help=_(it["help"] or info.help), suggested=info.suggested,
                 reason=_reason_text(s, info, stage), min=lo, max=hi, step=info.step, tip=_(tip),
                 unit=_(it["unit"] if it["unit"] is not None else UNITS.get(info.unit, info.unit)),
                 choices=choices, type=typ, value=info.value, changed=user_changed(stage, it["name"], info), locked=info.locked,
                 drift=info.drift, result_value=info.result_value, optional=info.type == "float | None",
                 # an automatic value the engine sets from the data, not known yet: "auto", never the default it would
                 # replace (round 3: drizzle 1,50 before the run, 1,00 after, as the block said "auto")
                 pending_auto=info.origin != "user" and not getattr(info, "suggestion_known", True))
        if stage == "align_on" and it["name"] == "method" and not _is_image(s.p.workflow(p.pid)):
            # issue #165: a stack has no plate solution at this point (Astrometry comes after it); an imported image
            # that carries one can be aligned through it
            from ..stages.align_on import NO_PLATE_STACK
            r["disabled_choices"] = {"plate": texts.translate(NO_PLATE_STACK, language())}
    else:
        r.update(label=_(it["label"]), help=_(it["help"]), unit=_(it["unit"]), suggested=it["default"], tip="",
                 reason=_(it.get("reason") or "proposed value"), value=it["default"], changed=False,
                 choices=[(c, _(c)) for c in it["choices"]] if it["choices"] else None)
    where = STAGE_STEP.get(stage)
    r["where"] = _(where) if where and _home_step(stage) != step and step != "post" else ""
    return r


def _home_step(stage: str):
    """The key of the block that computes this stage (compared by key, so that it holds in every language)."""
    from .graphnode import BY_KEY
    return next((k for k, b in BY_KEY.items() if stage in b.get("stages", [])), None)


def _stages_of_step(s, p, step: str) -> list[str]:
    """The engine stages whose settings a block's panel lists (the half-stacks are the block's own)."""
    from .graphnode import BY_KEY
    step, sid = _split(step)
    sid = _own_session(s, p, sid)
    step, _t, num = step.partition("~")               # a graph's later node (issue #47): its own stage
    if step not in BY_KEY:
        return []
    if step == "post":
        return [x for x in s.all_stages(p) if x in OUTPUT_STAGES]
    return [x for x in (f"{st}@{sid}" if sid else f"{st}~{num}" if num else st for st in BY_KEY[step]["stages"])
            if x in s.all_stages(p)]


def needed_stages(s, p, step: str) -> set[str]:
    """Every stage the rows of this block come from (so that the panel can ask the worker for them)."""
    out = set()
    sid = _split(step)[1]
    num = _split(step)[0].partition("~")[2]
    for _t, items in CATALOG.get(catalog_key(p, _split(step)[0]), []):
        for it in items:
            st = _stage_of(s, p, it, sid, num) if it["kind"] == "engine" else None
            if st:
                out.add(st)
    out |= {x for x in _stages_of_step(s, p, step) if x not in ("inventory", "reference")}
    if step in ("selection", "crop"):
        # its thresholds, its zone are the stack's settings; a Crop after an Image: the Image's (no stack to wait for)
        out.add("stack" if step == "selection" or "stack" in s.all_stages(p) else "image")
    return out


def loading(s, p, step: str) -> bool:
    """Whether the settings of some stage of this block are still on their way from the worker."""
    return any(s.params(p, st) is None for st in needed_stages(s, p, step))


def stack_methods(s, p) -> list[str]:
    """The stacking methods the engine offers this workflow (the choices of its ``method`` setting), [] while the
    worker has not described the stage or when the engine has no choice of method."""
    info = s.param_info(p, *STACK_METHOD)
    keys = list(info.choices or []) if info is not None else []
    return [k for k in keys if k != "drizzle"] if colour_frames(s, p) else keys


#: the Classic stack's settings that do not apply to frames already in colour: nothing is demosaiced
NO_DEBAYER = ("classic_debayer", "classic_cfa_balance")
#: the stacking settings a monochrome sensor has no use for
NO_COLOUR_STACK = {("stack", "white_balance"), ("stack", "classic_debayer"), ("stack", "classic_cfa_balance")}


def colour_frames(s, p) -> bool:
    """Whether the workflow stacks frames already in colour (issue #57): the Classic stack is its only method."""
    return bool(getattr(s, "colour_frames", lambda _p: False)(p))


def stack_method(s, p) -> str | None:
    """The stacking method of the workflow (the effective value), None when the engine has no choice of method."""
    info = s.param_info(p, *STACK_METHOD)
    if info is None or not info.choices:
        return None
    return "classic" if colour_frames(s, p) else info.value


def method_advice(s, p) -> tuple[str, str] | None:
    """The engine's automatic stacking method: (method, its reason in the language shown), or None when the method
    is the user's or the default (``ParamInfo.origin`` of ``method`` is not "auto")."""
    info = s.param_info(p, *STACK_METHOD)
    if info is None or info.origin != "auto" or info.value not in (info.choices or []):
        return None
    why = getattr(info, "reason", "") or ""
    return info.value, texts.format_reason(why, getattr(info, "reason_args", None), language()) if why else ""


def selection_rule_text(s, p) -> str:
    """The active frame selection rule in plain words (translated): what decides which frames are left out."""
    rule = s.selection_rule(p)
    if rule == "thresholds":
        return _("Frames under the minimum transparency or over the maximum star size below are left out.")
    if rule == "sota":
        off = s.param_value(p, "stack", "selection_transparency") == "off"
        return (_("Frames far worse than the night's median (over 2.5 σ) in star size or roundness are left out, "
                  "then those weighing less than 5 % of the best one.") if off else
                _("Frames far worse than the night's median (over 2.5 σ) in star size, roundness or transparency "
                  "are left out, then those weighing less than 5 % of the best one."))
    if rule == "all":
        return _("Every aligned frame is kept with the same weight: none is sorted out.")
    return _("Every aligned frame is kept, except those weighing less than 5 % of the best one.")


def method_text(key: str) -> tuple[str, str]:
    """(name, what it does) of a stacking method, translated."""
    name, what = METHOD_TEXTS.get(key, (texts.choice_label(key, "en"), ""))
    return _(name), _(what) if what else ""


def setting_method(r: dict) -> str | None:
    """The stacking method a setting belongs to: the catalogue's ``method``, else an engine setting of the stack named
    after a method ("classic_debayer"); None: every method."""
    if r.get("method"):
        return r["method"]
    if r.get("stage") == "stack" and "_" in r.get("name", ""):
        head = r["name"].split("_", 1)[0]
        return head if head in METHOD_TEXTS else None
    return None


def step_settings(s, p, step: str):
    """[(group title, [resolved settings])] for one block of the workflow; the group titles are translated. The
    ◇ settings come in Spec mode only. Only the settings of the workflow's stacking method are listed, with the ones
    every method uses."""
    spec = prefs.spec()
    cur = stack_method(s, p) if step == "empilement" else None
    mono = step == "empilement" and bool(getattr(s, "is_mono", lambda _p: False)(p))

    def mine(r):
        m = setting_method(r)
        if mono and (r.get("stage"), r.get("name")) in NO_COLOUR_STACK:       # one plane: no colours to balance or debayer
            return False
        if cur == "classic" and r.get("name") in NO_DEBAYER and colour_frames(s, p):      # issue #57: no demosaicing
            return False
        return m is None or cur is None or m == cur

    out = []
    for title, items in CATALOG.get(catalog_key(p, step), []):
        rs = [r for r in (resolve(s, p, step, it) for it in items if (it["kind"] == "engine" or spec)
                          and (not it.get("kinds") or (s.param_value(p, "synth_stars", "instrument") or "newton") in it["kinds"]))
              if r is not None and mine(r)]
        if rs:
            out.append((_(title), rs))
    # the engine's settings the catalogue does not place: in "Other settings", by level
    rows = []
    for st in ([] if step == "demi_piles" else _stages_of_step(s, p, step)):
        for info in s.params(p, st) or []:
            bst = st.split("@", 1)[0].split("~", 1)[0]   # "gradient~2": its method on its cards too (round 3)
            if (bst, info.name) in COVERED or (bst, info.name) in HIDDEN or info.level == "internal":
                continue
            it = E(st, info.name, ENGINE_LEVEL.get(info.level, "normal"))
            r = resolve(s, p, step, it, st)
            if r is not None and mine(r):
                rows.append(r)
    if rows:
        out.append((_("Other settings"), rows))
    return out


def fmt(v, typ=None, choices=None) -> str:
    if choices:
        return dict(choices).get(v, str(v))
    if isinstance(v, bool):
        return _("yes") if v else _("no")
    if v is None or v == "":
        return "auto" if typ == "optfloat" else "—"
    if typ == "zone" and v in (NO_ZONE, "aucune"):
        return _("no area drawn")
    comma = language() == "fr"
    if isinstance(v, float):
        if abs(v) >= 1000 or v == int(v) and abs(v) >= 100:
            return f"{v:,.0f}".replace(",", " ")
        t = f"{v:.4g}"
        return t.replace(".", ",") if comma else t
    if isinstance(v, int):
        return f"{v:,}".replace(",", " ") if abs(v) >= 10000 else str(v)
    return str(v)


def parse(text: str, r: dict):
    """A value typed as text (table or text view), or raises ValueError."""
    t = text.strip()
    typ = r["type"]
    if r.get("choices"):
        for val, shown in r["choices"]:
            if t.lower() in (str(val).lower(), shown.lower()):
                return val
        raise ValueError(_("possible choices: {choices}").format(choices=", ".join(c[1] for c in r["choices"])))
    if typ == "bool":
        if t.lower() in ("yes", "oui", "true", "1", "vrai", _("yes").lower()):
            return True
        if t.lower() in ("no", "non", "false", "0", "faux", _("no").lower()):
            return False
        raise ValueError(_("yes or no"))
    if typ == "zone":
        raise ValueError(_("drawn on the image"))
    if typ in ("int", "float", "optfloat"):
        if typ == "optfloat" and t.lower() in ("", "auto", "none"):
            return None
        x = float(t.replace(" ", "").replace(",", "."))
        if not math.isfinite(x):                         # "nan", "inf": text float() reads, not a number typed
            raise ValueError(t)
        if r.get("min") is not None and x < r["min"] or r.get("max") is not None and x > r["max"]:
            raise ValueError(_("out of range {lo} to {hi}").format(lo=fmt(r.get("min")), hi=fmt(r.get("max"))))
        return int(round(x)) if typ == "int" else x
    return "" if t == "—" else t


def decimals_shown(value, least: int) -> int:
    """The decimals of a decimal field: ``least`` (from its step), and at least those its value has, up to 6. A field
    showing fewer would round the value (33.33 with a step of 1 shown 33.3)."""
    try:
        t = f"{abs(float(value)):.6f}".rstrip("0")
    except (TypeError, ValueError):
        return least
    return max(least, len(t.split(".")[1]))


def on_edited(spin, done):
    """Calls ``done()`` at the end of an edit of the spin box only when the user changed its value (typed, arrows,
    wheel): passing through the field (Tab, a click elsewhere) sends nothing. Connected once its value is set."""
    edited = []
    spin.valueChanged.connect(lambda *_a: edited or edited.append(True))

    def end():
        if edited:
            edited.clear()
            done()
    spin.editingFinished.connect(end)


class _StepIsAnEdit:
    """A step (the arrows, the Up and Down keys, the wheel of the focused field) ends an edit as Enter does: its value
    is sent at once, not when the field is left. Sent once the event is over (the panel may be built again by it)."""

    def stepBy(self, steps):                                          # noqa: N802 - Qt's name
        before = self.value()
        super().stepBy(steps)
        if self.value() != before:
            QTimer.singleShot(0, self, self.editingFinished.emit)


class SpinBox(_StepIsAnEdit, QSpinBox):
    pass


class DoubleSpinBox(_StepIsAnEdit, QDoubleSpinBox):
    pass


# ======================================================================== how one setting is shown
class RangeBar(QWidget):
    """The range of a numeric setting: the suggestion (tick) and the current value (dot)."""

    def __init__(self, lo, hi, sugg, cur, parent=None):
        super().__init__(parent)
        self.lo, self.hi, self.sugg, self.cur = float(lo), float(hi), sugg, cur
        self.log = self.lo > 0 and self.hi / self.lo > 100
        self.setFixedHeight(22)
        self.setMinimumWidth(240)
        self.setMaximumWidth(380)

    def _x(self, v, x0, x1):
        if v is None:
            return None
        v = min(max(float(v), self.lo), self.hi)
        if self.log:
            t = (math.log(v) - math.log(self.lo)) / (math.log(self.hi) - math.log(self.lo))
        else:
            t = (v - self.lo) / ((self.hi - self.lo) or 1)
        return x0 + t * (x1 - x0)

    def paintEvent(self, e):                                    # noqa: N802 - Qt's name
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.Antialiasing)
            f = QFont(self.font())
            f.setPointSizeF(8)
            p.setFont(f)
            m = p.fontMetrics()
            a, b = fmt(self.lo), fmt(self.hi)
            x0 = m.horizontalAdvance(a) + 8
            x1 = self.width() - m.horizontalAdvance(b) - 8
            y = 11
            p.setPen(QColor("#6b7280"))
            p.drawText(QRectF(0, 0, x0 - 4, 22), Qt.AlignRight | Qt.AlignVCenter, a)
            p.drawText(QRectF(x1 + 4, 0, self.width() - x1, 22), Qt.AlignLeft | Qt.AlignVCenter, b)
            p.setPen(QPen(QColor("#353b47"), 3, Qt.SolidLine, Qt.RoundCap))
            p.drawLine(QPointF(x0, y), QPointF(x1, y))
            xs = self._x(self.sugg, x0, x1)
            if xs is not None:
                p.setPen(QPen(QColor(ACCENT), 2))
                p.drawLine(QPointF(xs, y - 7), QPointF(xs, y + 7))
            xc = self._x(self.cur, x0, x1)
            if xc is not None:
                changed = self.cur != self.sugg
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(WARN if changed else "#e8ebf0"))
                p.drawEllipse(QPointF(xc, y), 4.5, 4.5)
        finally:
            p.end()


class SettingRow(QFrame):
    """The editor of one setting: the base of the panel's compact row. ``changed(r, value)``; value None goes back to
    the suggestion."""
    changed = Signal(dict, object)                  # resolved setting, new value

    def _editor(self):
        r = self.r
        typ, cur = r["type"], r["value"]
        # ◇ settings, what the options set, a setting that acts on nothing here (``off_why``): shown, not editable
        off = r["kind"] == "new" or bool(r.get("locked")) or bool(r.get("off_why"))
        if r.get("choices"):
            e = QComboBox()
            for val, shown in r["choices"]:
                e.addItem(shown, val)
                why = (r.get("disabled_choices") or {}).get(val)
                if why:                                  # greyed, with its reason on hover
                    item = e.model().item(e.count() - 1)
                    item.setEnabled(False)
                    item.setToolTip(why)
            e.setCurrentIndex(max(e.findData(cur), 0))
            e.setMinimumWidth(220)
            e.currentIndexChanged.connect(lambda i: self.changed.emit(self.r, e.itemData(i)))
        elif typ == "bool":
            e = QCheckBox()
            e.setChecked(bool(cur))
            e.toggled.connect(lambda x: self.changed.emit(self.r, x))
        elif typ == "zone":
            e = QPushButton(_("Draw on image…"))
        elif typ in ("int", "float") and r.get("pending_auto") and not off:
            # set by the engine from the data, not known yet: "auto" (round 3), a number typed is the user's
            e = QLineEdit("")
            e.setFixedWidth(110)
            e.setPlaceholderText("auto")
            e.setToolTip(_("Automatic: set from the data when the previous blocks are done. Type a value to fix it."))

            def typed():
                t = e.text().strip().replace(",", ".")
                try:
                    v = float(t) if t else None
                except ValueError:
                    return
                if v is not None and not math.isfinite(v):     # "nan", "inf": not a number typed
                    return
                if v is not None:
                    lo, hi = r.get("min"), r.get("max")
                    v = max(v, lo) if lo is not None else v
                    v = min(v, hi) if hi is not None else v
                    self.changed.emit(self.r, int(round(v)) if typ == "int" else round(v, 6))
            e.editingFinished.connect(typed)
        elif typ == "int":
            e = SpinBox()
            e.setLocale(QLocale())                  # the language's numbers: a widget keeps its parent's locale
            e.setRange(int(r["min"]) if r.get("min") is not None else -10 ** 9,
                       int(r["max"]) if r.get("max") is not None else 10 ** 9)
            if r.get("step"):
                e.setSingleStep(int(r["step"]))
            e.setValue(int(cur))
            e.setFixedWidth(110)
            e.editingFinished.connect(lambda: e.value() != self.r["value"] and self.changed.emit(self.r, e.value()))
        elif typ == "float":
            e = DoubleSpinBox()
            e.setLocale(QLocale())                  # a decimal comma in French
            v = float(r["suggested"] or 0)
            step = r.get("step") or (10 ** (math.floor(math.log10(abs(v))) - 1) if v else 0.1)
            dec = max(0, int(-math.floor(math.log10(step)))) if step < 1 else 0
            e.setDecimals(decimals_shown(cur, min(dec + 1, 5)))
            e.setRange(r["min"] if r.get("min") is not None else -1e9, r["max"] if r.get("max") is not None else 1e9)
            e.setSingleStep(step)
            e.setValue(float(cur))
            e.setFixedWidth(110)
            on_edited(e, lambda: abs(e.value() - float(self.r["value"])) > 1e-12
                      and self.changed.emit(self.r, round(e.value(), 6)))
        else:
            e = QLineEdit("" if cur is None else fmt(cur, typ) if typ == "optfloat" else str(cur))
            e.setFixedWidth(160)
            e.setPlaceholderText("auto")

            def done():
                t = e.text().strip()
                try:
                    val = parse(t, self.r) if typ == "optfloat" else (t or None)
                except ValueError:
                    return
                if val != self.r["value"]:
                    self.changed.emit(self.r, val)
            e.editingFinished.connect(done)
        if off:
            e.setEnabled(False)
            e.setToolTip("◇ " + _("Not in the engine yet.") if r["kind"] == "new" else
                         r.get("off_why") or _("Set by the options of the workflow."))
        return e
