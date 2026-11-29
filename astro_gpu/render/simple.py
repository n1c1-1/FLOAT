"""Simple rendering: the output of every workflow (the Output block), and of the Raw stack exit.

Works from the outputs of the ``render_simple`` stage: the linear image in display RGB with its sky removed (lin.npy,
the denoised stack when there is one), the same from the raw stack (lin_raw.npy, with denoise), the covered pixels
(valid.npy) and the statistics of the whole image (prep_simple.json). ``render(settings, scale, region)`` returns the
``Layers`` (the image, its scale, notes): a usual automatic stretch:

* the raw stack mixed back into the denoised one, or the faint areas smoothed (noise smoothing);
* a midtones transfer function from black = median - 2.8 MAD to white = the 99.995th percentile, the median sky at
  ``sky`` (linked channels: on the luminance; unlinked: each channel);
* the black point of that curve raised (``black``, the Sky slider's left half): the black slider of a Levels tool on
  the luminance, the curve's midtone kept, each pixel's three channels scaled by its luminance's change (its hue and
  saturation kept), up to where the darkest sky (``sky_floor``) shows at FLOOR_LEVEL;
* the faint tones raised or lowered (``faint``): a generalised hyperbolic stretch (Payne and Cranfield) of the range
  above the sky, its black point and its symmetry point at the sky (the GHS users' placing: the symmetry point at the
  background's peak), on the luminance with the colour ratios kept: the tones just above the sky, the faint
  extensions, rise most, the sky stays where Sky puts it, the bright ones rise least;
* an S-curve for the contrast, then the saturation around the luminance.

In place of the midtones transfer function, a layer may take the colour-preserving arcsinh stretch (``stretch``
"arcsinh": Lupton et al. 2004, ``SimpleRenderEngine._arcsinh``), on the same linear data and with the same black
point: a logarithm for the bright tones, where the transfer function flattens an object hundreds of times brighter
than the sky near white. The faint tones, the contrast and the saturation follow it as they follow the automatic one.

A combination whose colours are made per filter (stages/combine.py, Colours: Per filter) is rendered from its filters,
not from its mix (``per_filter``): each filter stretched on its own, then the filters mixed by the recipe's hues or
matrix (Rector, Levay, Frattare, English & Pu'uohau-Pummill 2007, AJ 133, 598: each filter's greyscale image is
stretched to show its own structure, then given its hue and the layers added). Each filter's curve is the automatic
one on its own statistics (``filter_curve``): black at its median - 2.8 MAD, white at its 99.995th percentile, its
median sky at the Sky setting. The mix adds the filters' signal above their skies (each sky's mean level once
through its curve: the noise of a sky through a curve concave there lowers its mean below its median's level, more for
a noisy filter) through the matrix, and the sky shown is one grey (``filter_sky``): the filters' sky levels averaged
by their share of the luminance, so that filters of unequal noise leave the sky neutral. A pixel over 1 is brought
under it with its colour kept, then the faint tones, the contrast and the saturation, as for any image.

A line added to broadband filters (the H-alpha of an HaRGB, its continuum taken off) is a layer of its own, as in
Rector et al.'s layering: its own curve with its black point at its sky (a line image's sky is about 0: it goes to
black, its negative values to 0; ``line_curve``), its own colour (its column of the matrix: red and the H-beta share in
the channel that receives it), put over the broadband picture in Screen, 1 - (1 - a)(1 - b) per channel
(``screen_lines``): a bright line does not push the picture's colour toward the other channels by clipping, and the
continuum's disk keeps its colour where the line is absent.

Every statistic comes from prep_simple.json, measured once on the whole image at full resolution: a reduced preview,
the full image and a region of it share one curve, so a region is the crop of the full rendering.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pydantic import field_validator

from ..core import devices
from ..core.params import ADVANCED, P, StageParams, check_choice
from . import ops
from .asinh import asinh_factor, asinh_level, strength_for

#: margin rendered around a region, in units of the smoothing radius (plus a few pixels)
REGION_PAD_SIGMAS = 4
#: the base stretches of a layer: the automatic screen transfer, the colour-preserving arcsinh
STRETCHES = ("auto", "arcsinh")


@dataclass
class Layers:
    """A rendering: the image (3, h, w) in display sRGB, 0..1; the scale it is at (1/f); notes on how it was made."""
    final: torch.Tensor
    scale: float
    info: dict


class SimpleSettings(StageParams):
    """The settings of a simple rendering. The defaults are the suggested rendering (Post's sliders at 2)."""

    sky: float = P(0.25, label="Sky brightness", ge=0.02, le=0.6, step=0.01,
                   help="Display level of the median sky after the stretch (0 = black, 1 = white). 0.25 by default: "
                        "the target of the published screen transfer function (the median brought to 0.25).",
                   tip="0.15-0.25 looks natural on screen.")
    black: float = P(0.0, label="Black point", level="internal", ge=0.0, le=1.0, step=0.01,
                     help="The black point of the automatic stretch raised, on the luminance, as a share of its way "
                          "from median - 2.8 MAD (0) to where the darkest sky shows at 0.05 (1); the curve keeps its "
                          "midtone and each pixel its colour. Set by the Sky slider below its default "
                          "(render/sliders.BLACK_TABLE); the Arcsinh does not read it (Sky is greyed under it).")
    contrast: float = P(0.0, label="Contrast", ge=-1.0, le=1.0, step=0.01,
                        help="S-curve after the stretch: above 0 the mid-tones are spread, below they are flattened.")
    saturation: float = P(1.2, label="Saturation", ge=0.0, le=3.0, step=0.05,
                          help="Colour saturation around the luminance, after the stretch. 1 = the colours of the "
                               "stretch.")
    noise_mix: float = P(1.0, label="Denoised share", level=ADVANCED, ge=0.0, le=1.0, step=0.05,
                         help="With Denoise: share of the denoised stack, the rest from the raw stack (finer grain, "
                              "more noise). 1 = the denoised stack alone.")
    smooth_px: float = P(0.0, label="Faint area smoothing", level=ADVANCED, ge=0.0, le=8.0, step=0.1, unit="px",
                         help="Smoothing of the faint areas (Gaussian radius); the bright areas keep full "
                              "resolution.")
    keep_colours: float = P(0.5, label="Keep the colours", ge=0.0, le=1.0, step=0.05,
                            help="How much of the stretch keeps the colours: 0 = each channel through the same curve "
                                 "(the faint colours turn grey, the bright cores white), 1 = the luminance stretched "
                                 "and the three channels scaled with it (Lupton et al. 2004: the colours of the linear "
                                 "image kept). 0.5 by default: the nebulae keep their colour and the bright cores "
                                 "their structure, without the strong reds of 1.")    # bench of 5 November
    faint: float = P(0.0, label="Faint tones", ge=-1.0, le=3.0, step=0.05,
                     help="Raises (above 0) or lowers (below 0) the faint tones just above the sky, without moving "
                          "the sky: a generalised hyperbolic stretch (D. Payne and M. Cranfield) of the range above the "
                          "sky, its symmetry point at the sky. 0 = the automatic stretch as it is, "
                          "by default; above 0 the faint extensions and outer arms come up.",
                     tip="The faint extensions of a nebula, the outer arms of a galaxy. Sky sets the black, this the "
                         "faint tones, as Blacks and Shadows are two controls in photo editors.")
    halpha: float = P(0.0, label="H-alpha", ge=-1.0, le=3.0, step=0.05,
                      help="The H-alpha emission, measured as the red above the continuum of the stars, added to the "
                           "red before the stretch (above 0) or taken out of it (below 0). 0 = the image as it is.")
    stretch: str = P("auto", label="Stretch", choices=list(STRETCHES),
                     help="The curve that brings the linear image to the screen. 'auto': the automatic screen "
                          "transfer (black just under the sky, the sky at Sky, white at the brightest pixels): fine "
                          "for most images, but an object hundreds of times brighter than the sky ends flat near "
                          "white. 'arcsinh': the colour-preserving arcsinh stretch (Lupton et al. 2004), a logarithm "
                          "for the bright tones: a bright core keeps its structure and its colours.")
    stretch_strength: float = P(1.0, label="Strength", ge=0.0, le=2.0, step=0.025,
                                help="Arcsinh: the level its sky lands at, as a multiple of the Sky setting (1: the sky "
                                     "at Sky within the range of the luminance). Below 1 the sky darkens and the bright "
                                     "areas spread apart; above, the faint areas rise and the bright ones flatten.")

    @field_validator("stretch")
    @classmethod
    def _stretch_known(cls, v: str) -> str:
        return check_choice("stretch", v, STRETCHES)


#: the smoothing of the H-alpha emission map (px at full resolution): its noise, not its structures
HALPHA_SIGMA = 1.5
#: Faint tones: the local intensity b of its stretch (1: a broad lift, strongest just above the sky) and its ln(D + 1)
#: per unit of the setting
FAINT_B, FAINT_STRETCH = 1.0, 1.0


def _interp(x: torch.Tensor, xs: torch.Tensor, ys: torch.Tensor) -> torch.Tensor:
    """Piecewise-linear interpolation of x on the increasing table (xs, ys)."""
    i = torch.searchsorted(xs, x.contiguous()).clamp(1, xs.numel() - 1)
    x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
    return y0 + (y1 - y0) * ((x - x0) / (x1 - x0).clamp(min=1e-12))


def faint_tones(y: torch.Tensor, sky: float, k: float) -> torch.Tensor:
    """The display image (3, h, w) with its tones above ``sky`` through a generalised hyperbolic stretch (render/ghs,
    black and symmetry points at the sky, local intensity FAINT_B, ln(D + 1) = |k| FAINT_STRETCH; k < 0 its inverse),
    on the luminance with the colour ratios kept; the tones at or below the sky unchanged."""
    if k == 0:
        return y
    out = y * faint_ratio(y, sky, k)[None]
    return (out / out.amax(0, keepdim=True).clamp(min=1.0)).clamp(0, 1)


def faint_ratio(y: torch.Tensor, sky: float, k: float) -> torch.Tensor:
    """(h, w): the factor ``faint_tones`` scales each pixel's three channels by (the luminance raised or lowered
    over its own), before a pixel over 1 is brought back under it."""
    from .ghs import ghs_unit
    span = max(1.0 - sky, 1e-6)
    spz = 0.0
    D = math.expm1(abs(k) * FAINT_STRETCH)
    L = ops.luminance(y)
    z = ((L - sky) / span).clamp(0, 1)
    if k > 0:
        z2 = ghs_unit(z, D, FAINT_B, spz, 0.0, 1.0)
    else:                                       # the inverse stretch, read back from its table
        xs = torch.linspace(0, 1, 4097, dtype=torch.float64)
        ys = ghs_unit(xs.clone(), D, FAINT_B, spz, 0.0, 1.0)
        z2 = _interp(z.double(), ys.to(z.device), xs.to(z.device)).to(z.dtype)
    L2 = torch.where(L > sky, sky + span * z2, L)
    return L2 / L.clamp(min=1e-6)


def continuum_ratio(stars: np.ndarray) -> float:
    """The red-to-green ratio of the continuum, from the stars of the image (the continuum subtraction of narrow-band
    work, James et al. 2004, A&A 414, 23, with the stars as the continuum's colour): the sums of red and of green over
    the brightest star pixels of ``stars`` (3, H, W): an image of stars alone, or a high-pass of an image where stars
    outshine the nebula at their scale."""
    g = stars[1]
    thr = np.quantile(g[::4, ::4], 0.999)
    m = g > thr
    if m.sum() < 50 or float(g[m].sum()) <= 0:
        return 1.0
    return float(stars[0][m].sum() / g[m].sum())


def emission(x: torch.Tensor, alpha: float, k: float, f: int) -> torch.Tensor:
    """The linear image with its H-alpha emission (red above alpha times the green, smoothed, never negative) times k
    added to its red (k < 0: taken out, -1 leaves the continuum's red)."""
    if k == 0:
        return x
    e = ops.gaussian_blur((x[0] - alpha * x[1]).clamp(min=0), HALPHA_SIGMA / f)
    out = x.clone()
    out[0] = x[0] + k * e
    return out


def mtf(x, m: float):
    """Midtones transfer function (0 -> 0, m -> 0.5, 1 -> 1)."""
    return (m - 1) * x / ((2 * m - 1) * x - m)


def mtf_midtone(xm: float, target: float) -> float:
    """The midtone parameter that brings xm to target."""
    return xm * (1 - target) / (xm - 2 * target * xm + target)


def _anchors(st: dict) -> tuple[float, float, float]:
    """The anchors of a stretch from the statistics of the luminance or of a channel: the black point (median - 2.8
    MAD), the white point (the 99.995th percentile) and where the median sky sits between them (0..1)."""
    c0 = st["median"] - 2.8 * st["mad"]
    hi = max(st["p99995"], c0 + 1e-6)
    return c0, hi, min(max((st["median"] - c0) / (hi - c0), 1e-6), 1 - 1e-6)


#: the Black point setting's end (``black`` 1): the darkest sky shown at the level the published screen transfer's
#: lowest target puts the median sky (the Sky slider's left end before, issue #186)
FLOOR_LEVEL = 0.05
#: the darkest sky (``sky_floor``): the darkest tenth of the sky's local levels, each the median of a square of
#: FLOOR_BOX px of the full image (its noise averaged out, as the sky samples of a background extraction)
FLOOR_BOX = 32
FLOOR_SHARE = 10.0
#: the luminance the raised black point is read on (``black_ratio``) smoothed by this radius (px of the image rendered):
#: read on each pixel's own, its noise sets its factor, and the factor follows the green the luminance weighs most (a
#: dark noisy sky turned green)
BLACK_SMOOTH = 1.0


def sky_floor(L: np.ndarray, valid: np.ndarray, box: int = FLOOR_BOX) -> float:
    """The darkest sky of a luminance (H, W): the FLOOR_SHARE-th percentile of the medians of its ``box`` x ``box``
    squares covered at 90 % (their covered pixels). The whole image's median when no square is covered.

    The median and the MAD of the whole image place the default curve; they are not the sky's level where an object
    fills the field (a galaxy: the median is the sky's, the darkest areas lie below it) or where a faint nebula covers
    it (the Veil: the median stands above the darkest sky). The level a viewer reads as the background is the local
    level of its darkest areas, its noise averaged out."""
    box = max(2, int(box))
    H, W = L.shape
    h, w = H // box, W // box
    if not h or not w or not valid.any():
        return float(np.median(L[valid])) if valid.any() else 0.0
    v = np.asarray(valid[:h * box, :w * box], bool).reshape(h, box, w, box)
    cov = v.mean((1, 3))
    a = np.where(v, np.asarray(L[:h * box, :w * box], np.float32).reshape(h, box, w, box), np.nan)
    ok = cov >= 0.9
    if not ok.any():
        return float(np.median(L[valid]))
    med = np.nanmedian(a.transpose(0, 2, 1, 3)[ok].reshape(int(ok.sum()), -1), axis=1)
    return float(np.percentile(med, FLOOR_SHARE))


def black_point(st: dict, target: float, black: float) -> float:
    """The black point of the automatic stretch of the luminance's statistics ``st`` (with its ``floor``, the darkest
    sky: ``sky_floor``) for the Sky setting ``target`` and the Black point setting ``black``: from median - 2.8 MAD
    (0) to the point that brings the darkest sky to FLOOR_LEVEL through the curve of ``target`` (1), never below the
    first nor above the median."""
    c0, hi, xm = _anchors(st)
    if not black:
        return c0
    m = mtf_midtone(xm, target)
    u = float(mtf(FLOOR_LEVEL, 1 - m))                  # the inverse of the curve: the input shown at FLOOR_LEVEL
    end = (float(st["floor"]) - u * hi) / (1 - u)
    end = min(max(end, c0), float(st["median"]))
    return c0 + float(black) * (end - c0)


def sky_level(st: dict, target: float, black: float = 0.0) -> float:
    """Where the automatic stretch puts the median sky of the luminance's statistics ``st``: the Sky setting
    ``target``, lower once the black point is raised (``black``)."""
    if not black:
        return float(target)
    c0, hi, xm = _anchors(st)
    b = black_point(st, target, black)
    return float(mtf(min(max((st["median"] - b) / (hi - b), 0.0), 1.0), mtf_midtone(xm, target)))


def black_ratio(x: torch.Tensor, st: dict, target: float, black: float) -> torch.Tensor:
    """(h, w): by how much the raised black point (``black_point``) lowers each pixel of a linear image (3, h, w):
    its luminance through the automatic curve of ``target`` (the luminance's statistics ``st``) from the raised black
    point, over the same from the curve's own, the curve's midtone the same. The three channels scaled by it keep the
    pixel's hue and saturation: the Sky slider moves the brightness of the background, not its colour."""
    c0, hi, xm = _anchors(st)
    m = mtf_midtone(xm, target)
    b = black_point(st, target, black)
    L = ops.gaussian_blur(ops.luminance(x), BLACK_SMOOTH)
    before = mtf(((L - c0) / (hi - c0)).clamp(0, 1), m)
    after = mtf(((L - b) / (hi - b)).clamp(0, 1), m)
    return torch.where(before > 1e-9, after / before.clamp(min=1e-9), torch.zeros_like(L)).clamp(0, 1)


#: the highest level the Strength may ask for the sky, within the range of the luminance
ARCSINH_SKY_MAX = 0.95


def arcsinh_strength(st: dict, s) -> float:
    """The stretch factor beta of a layer's Arcsinh stretch: the one that brings the median sky to the Sky setting
    times the Strength setting, as a share of the range from black to the white luminance (Strength 1: where the
    automatic stretch puts it: the two stretches start from the same sky). The Strength is so linear in the level the
    sky lands at: each of its steps moves the sky by the same amount. The rule is the statistics' alone: nothing is
    fitted on an image. 0 (no stretch) when the sky already sits at or above that level."""
    target = float(s.sky) * float(getattr(s, "stretch_strength", 1.0))
    return strength_for(_anchors(st["lum"])[2], min(max(target, 0.0), ARCSINH_SKY_MAX))


def arcsinh_curve(x: torch.Tensor, st: dict, s, linked: bool) -> tuple[torch.Tensor, float]:
    """The colour-preserving arcsinh stretch of a linear image (3, h, w) (Lupton et al. 2004, PASP 116, 133; the
    reference program's asinh transformation, render/asinh.py), before its scale, and the level its sky lands at. With
    the anchors of the automatic stretch: the black point at median - 2.8 MAD (linked: the luminance's; else each
    channel's own) and the data divided so that the luminance's 99.995th percentile is 1; then pixel * asinh(L beta) /
    (L asinh(beta)), L the luminance: the same factor on the three channels. beta is ``arcsinh_strength``."""
    c0, hi, xm = _anchors(st["lum"])
    if linked:
        xl = (x - c0).clamp(min=0)
    else:
        xl = torch.stack([(x[c] - _anchors(st["channels"][c])[0]).clamp(min=0) for c in range(3)])
    beta = arcsinh_strength(st, s)
    w = hi - c0
    return xl * (asinh_factor(ops.luminance(xl) / w, beta) / w)[None], asinh_level(xm, beta)


def arcsinh_headroom(st: dict, saturation: float, linked: bool = True) -> float:
    """By how much the Arcsinh stretch's picture is scaled down, as a whole, so that its brightest channel fits. The
    colours being kept, a channel stands above the luminance by its ratio to it in the stretched image too: with the
    luminance's white point at 1 a blue or red core passes 1. The white point of this stretch is therefore the largest
    of the three channels' own: each channel's 99.995th percentile above the black point, the statistic of the
    automatic stretch's white point (its own white point for the luminance, and for each channel when they are
    stretched apart), read from the statistics of the image the stretch is applied to; its ratio to the luminance's
    is carried through the Saturation setting (a channel c becomes L + saturation (c - L)). Never under 1: a grey
    image keeps the luminance's white point.

    The first rule measured the 99.995th percentile of the stretched picture's largest channel: faint, strongly
    coloured pixels set it (the remains of red stars at a fifth of the range, the sky's noise in one channel), which
    the stretch factor raises most: the nebula stayed in the lower half of the range and the scale grew with the
    Strength. A pixel still over 1 is divided by its largest channel, its colour kept (``SimpleRenderEngine._arcsinh``)."""
    c0, hi, _xm = _anchors(st["lum"])
    tops = []
    for ch in st.get("channels") or []:
        b0 = c0 if linked else _anchors(ch)[0]
        tops.append(ch["p99995"] - b0)
    ratio = max(max(tops, default=0.0) / (hi - c0), 1.0)
    return max(1.0 + max(float(saturation), 0.0) * (ratio - 1.0), 1.0)


#: a filter's own adjustments of its curve (Colours: Per filter), {"black": share 0..1 of the way of its black point
#: (``black_point``, added to the Sky setting's), "stretch": its sky's level as a multiple of the Sky setting}
FILTER_BLACK, FILTER_STRETCH = 0.0, 1.0
#: the highest sky level a filter's Stretch may ask for
FILTER_SKY_MAX = 0.9


def filter_stats(planes: np.ndarray, valid: np.ndarray, box: float = FLOOR_BOX) -> list[dict]:
    """The statistics of each filter of a combination (n, H, W) on its covered pixels: median, MAD, 99.995th
    percentile (``image_stats``'s), and its darkest sky (``sky_floor``, squares of ``box`` px)."""
    v = valid if valid.any() else np.ones_like(valid)
    out = []
    for a in planes:
        x = np.asarray(a, np.float32)
        s = x[v]
        med = float(np.median(s))
        out.append({"median": med, "mad": 1.4826 * float(np.median(np.abs(s - med))),
                    "p99995": float(np.percentile(s, 99.995)), "floor": sky_floor(x, v, max(2, int(round(box))))})
    return out


def filter_curve(st: dict, s, adjust: dict | None = None) -> tuple[float, float, float, float]:
    """(black point, white point, midtone, its sky's mean level after it) of one filter's own curve (Colours: Per filter):
    the automatic curve on the filter's statistics ``st`` (``filter_stats``), its median sky at the Sky setting times
    the filter's Stretch, its black point raised by the Sky setting's Black point plus the filter's own Black (a share
    of the way ``black_point`` measures, capped at 1)."""
    a = adjust or {}
    c0, hi, xm = _anchors(st)
    t = min(max(float(s.sky) * float(a.get("stretch", FILTER_STRETCH)), 0.01), FILTER_SKY_MAX)
    m = mtf_midtone(xm, t)
    black = min(max(float(getattr(s, "black", 0.0)) + float(a.get("black", FILTER_BLACK)), 0.0), 1.0)
    b = black_point(st, t, black) if black and "floor" in st else c0
    hi = max(hi, b + 1e-6)
    # the sky's mean level once through the curve: its median and its noise (the MAD, a Gaussian) through it. The
    # curve is concave there and clips at the black point, so the noise of a sky lowers its mean below where its median
    # lands, more for a noisier filter: mixing each filter's signal above that mean leaves every channel's sky one grey
    z = _NOISE_Z
    xs = np.clip((st["median"] + float(st["mad"]) * z - b) / (hi - b), 0.0, 1.0)
    sky = float((_NOISE_W * mtf(xs, m)).sum())
    return b, hi, m, sky


#: a line's Black (``line_curve``): its black point raised from its sky (0) to this many noise widths (MAD) above it (1)
LINE_BLACK_MADS = 3.0


def line_curve(st: dict, s, adjust: dict | None = None) -> tuple[float, float, float]:
    """(black point, white point, midtone) of a line layer's own curve (module docstring): the black point at the
    line's sky (its median), raised by its own Black up to LINE_BLACK_MADS noise widths above it; the white point and
    the midtone of its automatic curve (``filter_curve``: its 99.995th percentile, its Stretch). The Sky setting's black
    point is the broadband picture's: a line's sky is black already."""
    a = adjust or {}
    _c0, hi, xm = _anchors(st)
    t = min(max(float(s.sky) * float(a.get("stretch", FILTER_STRETCH)), 0.01), FILTER_SKY_MAX)
    m = mtf_midtone(xm, t)
    b = float(st["median"]) + min(max(float(a.get("black", FILTER_BLACK)), 0.0), 1.0) * LINE_BLACK_MADS * float(st["mad"])
    return b, max(hi, b + 1e-6), m


#: the Gaussian's abscissae and weights the mean of a curve over a sky's noise is taken on (``filter_curve``)
_NOISE_Z = np.linspace(-6.0, 6.0, 481)
_NOISE_W = np.exp(-0.5 * _NOISE_Z ** 2) / np.exp(-0.5 * _NOISE_Z ** 2).sum()


def stretch_filters(planes: torch.Tensor, fstats: list[dict], s, adjust: dict | None = None,
                    roles=None, lines=()) -> tuple[torch.Tensor, list[float]]:
    """((n, h, w) each filter through its own curve (``filter_curve``; a line layer, a role in ``lines``, through
    ``line_curve``); its sky's mean level (a line's: 0)): the first half of ``per_filter``, which Post's mix of a
    combination's filters takes as its planes (client/postmix.py). ``adjust``: {role: the filter's own adjustments},
    ``roles`` naming the planes."""
    out = torch.empty_like(planes)
    skies = []
    for k in range(planes.shape[0]):
        a = (adjust or {}).get(roles[k]) if roles is not None else None
        if roles is not None and roles[k] in lines:
            b, hi, m = line_curve(fstats[k], s, a)
            sky = 0.0
        else:
            b, hi, m, sky = filter_curve(fstats[k], s, a)
        torch.sub(planes[k], b, out=out[k])
        out[k].div_(hi - b).clamp_(0, 1)
        out[k] = mtf(out[k], m)
        skies.append(sky)
    return out, skies


def filter_sky(mat: np.ndarray, skies) -> float:
    """The grey level the sky of a mix of filters stretched apart is shown at: the filters' sky levels averaged by
    their share of the luminance through the mix (``mat``: rows R, G, B, a column per filter, the intensities in)."""
    lam = np.asarray(LUM_ROW, np.float64) @ np.asarray(mat, np.float64)
    lam = np.clip(lam, 0, None)
    sk = np.asarray(skies, np.float64)
    return float((lam * sk).sum() / lam.sum()) if lam.sum() > 0 else float(sk.mean()) if sk.size else 0.0


#: the luminance's weights (render/ops.luminance)
LUM_ROW = (0.2126, 0.7152, 0.0722)


def per_filter_end(y: torch.Tensor, offset, sky: float, s) -> torch.Tensor:
    """The end of a mix of filters stretched apart, before ``finish``: ``y`` (3, h, w), the matrix on the stretched
    filters (``stretch_filters``), minus ``offset`` (3,), the matrix on their skies' levels, so that each filter adds
    its signal above its sky; plus the sky's grey (``filter_sky``); under 0 clipped, a pixel over 1 divided by its
    largest channel (its colour kept), then the faint tones around that sky."""
    off = torch.as_tensor(np.asarray(offset, np.float32), device=y.device)
    y = (y - off[:, None, None] + sky).clamp(min=0)
    y = y / y.amax(0, keepdim=True).clamp(min=1.0)
    if getattr(s, "faint", 0.0):
        y = faint_tones(y, sky, float(s.faint))
    return y


def screen_lines(y: torch.Tensor, lines) -> torch.Tensor:
    """The broadband picture ``y`` (3, h, w) with each line layer over it in Screen, 1 - (1 - a)(1 - b) per channel:
    ``lines`` [(its colour (3,): its column of the matrix, its intensity in; its stretched image (h, w))]."""
    for col, img in lines:
        a = (torch.as_tensor(np.asarray(col, np.float32), device=y.device)[:, None, None] * img[None]).clamp(0, 1)
        y = 1 - (1 - y) * (1 - a)
    return y


def per_filter(planes: torch.Tensor, fstats: list[dict], mat, s, adjust: dict | None = None,
               roles=None, on=None, lines=()) -> torch.Tensor:
    """(3, h, w): a combination's picture with its colours made per filter (module docstring), before ``finish``:
    each filter (``planes`` (n, h, w), balanced, linear) through its own curve (``stretch_filters``), the stretched
    filters mixed by ``mat`` (rows R, G, B, a column per filter, the intensities in), the sky one grey
    (``per_filter_end``). ``on``: which filters are in the mix (all by default; a filter out of it adds neither its
    signal nor its sky, the sky's grey stays all the filters'); ``lines``: the roles that are line layers, put over the
    others in Screen (``screen_lines``). The block's render and the editor's preview call it; Post's mix calls its
    parts around its own matrix (client/postmix.py)."""
    S, skies = stretch_filters(planes, fstats, s, adjust, roles, lines)
    mat = np.asarray(mat, np.float64)
    line = np.asarray([roles is not None and r in lines for r in (roles or [None] * len(skies))], bool)
    wide = mat * (~line)[None]                          # the broadband filters' mix
    use = wide if on is None else wide * np.asarray(on, np.float64)[None]
    M = torch.as_tensor(use.astype(np.float32), device=planes.device)
    n, h, w = S.shape
    y = per_filter_end((M @ S.reshape(n, -1)).reshape(3, h, w), use @ np.asarray(skies), filter_sky(wide, skies), s)
    return screen_lines(y, [(mat[:, k], S[k]) for k in np.nonzero(line)[0] if on is None or on[k]])


def _smoothstep(x: torch.Tensor, a: float, b: float) -> torch.Tensor:
    t = ((x - a) / max(b - a, 1e-12)).clamp(0, 1)
    return t * t * (3 - 2 * t)


def _mix_stats(a: dict, b: dict | None, w: float) -> dict:
    """Statistics of w * a + (1 - w) * b, interpolated (the medians and spreads of the two stacks differ little)."""
    if b is None or w >= 1:
        return a
    return {k: w * a[k] + (1 - w) * b[k] for k in ("median", "mad", "p99995")}


class SimpleRenderEngine:
    """Renders a render_simple folder. Same interface as ``RenderEngine``: ``render(s, scale, region, fit)``,
    ``crop``, ``SC``, ``H``, ``W``, ``dev``; ``fit`` is accepted and ignored (the statistics are in the folder)."""

    def __init__(self, prep_dir: str | Path, device: str = "cuda:0"):
        self.dir = Path(prep_dir)
        self.dev = torch.device(devices.usable(device))
        self.prep = json.loads((self.dir / "prep_simple.json").read_text(encoding="utf-8"))
        self.M = np.array(self.prep["M"], np.float64)
        self.SC = float(self.prep.get("drizzle_scale", 1.0))
        self.crop = self.prep["crop"]                                    # x0, x1, y0, y1
        self._host = {"lin": torch.from_numpy(np.load(self.dir / "lin.npy"))}
        if self.prep.get("filters") and (self.dir / "filters.npy").exists():    # a combination's colours per filter
            self._host["filters"] = torch.from_numpy(np.load(self.dir / "filters.npy"))
        if (self.dir / "lin_raw.npy").exists():
            self._host["raw"] = torch.from_numpy(np.load(self.dir / "lin_raw.npy"))
        self.H, self.W = self._host["lin"].shape[-2:]
        self.valid_host = torch.from_numpy(np.load(self.dir / "valid.npy"))
        self.has_raw = "raw" in self._host
        self._proxy: dict = {}
        self.last_fit = None

    @classmethod
    def from_array(cls, rgb, device: str = "cpu", linked: bool = True, sample: int = 2) -> SimpleRenderEngine:
        """An engine on a linear image in memory (a stage result Post shows as a layer): (H, W), (H, W, 3) or (3, H, W),
        any dtype. The covered pixels are the finite ones that are not 0 in every channel; the statistics of the
        stretch are measured on every ``sample``-th pixel of them (the median and the spreads move by a fraction of a
        level)."""
        a = np.asarray(rgb)
        if a.ndim == 2:
            a = a[None]
        elif a.ndim == 3 and a.shape[0] not in (1, 3) and a.shape[2] in (1, 3):
            a = np.moveaxis(a, -1, 0)
        if a.ndim != 3 or a.shape[0] not in (1, 3):
            raise ValueError(f"expected an image (H, W), (H, W, 3) or (3, H, W), got {a.shape}")
        a = np.ascontiguousarray(a, np.float32)
        if a.shape[0] == 1:
            a = np.repeat(a, 3, 0)
        finite = np.isfinite(a).all(0)
        if not finite.all():
            a = np.where(finite[None], a, 0).astype(np.float32)
        valid = finite & (a != 0).any(0)
        if not valid.any():
            valid = finite
        eng = cls.__new__(cls)
        eng.dir = None
        eng.dev = torch.device(devices.usable(device))
        H, W = a.shape[1:]
        sl = (slice(None), slice(None, None, sample), slice(None, None, sample))
        v = valid[sl[1:]]
        eng.prep = {"M": np.eye(3).tolist(), "crop": [0, W, 0, H], "drizzle_scale": 1.0, "linked": bool(linked),
                    "stats": image_stats(a[sl], v if v.any() else np.ones_like(v)), "exit": "image"}
        eng.M = np.eye(3)
        eng.SC = 1.0
        eng.crop = eng.prep["crop"]
        eng._host = {"lin": torch.from_numpy(a)}
        eng.H, eng.W = H, W
        eng.valid_host = torch.from_numpy(valid)
        eng.has_raw = False
        eng._proxy = {}
        eng.last_fit = None
        return eng

    def continuum(self) -> float:
        """The continuum's red-to-green ratio of this image (``continuum_ratio``), measured once: on its high-pass (the
        image minus a 4 px blur), where the stars outshine the nebula."""
        if getattr(self, "_alpha", None) is None:
            import cv2
            a = self._host["lin"].numpy().astype(np.float32)
            hp = np.stack([a[c] - cv2.GaussianBlur(a[c], (0, 0), 4) for c in range(3)])
            self._alpha = continuum_ratio(np.maximum(hp, 0))
        return self._alpha

    #: the image the darkest sky is measured on (``floor``)
    FLOOR_OF = "lin"

    def floor(self) -> float:
        """The darkest sky of the image (``sky_floor``) on the luminance of its linear image, every second pixel (the
        squares of FLOOR_BOX px of the full image), measured once, when the Black point setting first asks for it."""
        if getattr(self, "_floor", None) is None:
            a = self._host[self.FLOOR_OF][:, ::2, ::2].numpy()
            L = 0.2126 * a[0] + 0.7152 * a[1] + 0.0722 * a[2]
            self._floor = sky_floor(L, self.valid_host[::2, ::2].numpy(), FLOOR_BOX // 2)
        return self._floor

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self._host.values()) + self.valid_host.numel()

    def fit_of(self, s=None, scale: float = 0.25) -> dict:
        return {"key": "", "f": max(1, int(round(1 / scale))), "stats": {}}

    # ------------------------------------------------------------------ helpers
    def _layer(self, name: str, f: int, box) -> torch.Tensor:
        """A layer on the device in float32, cut to the box (x0, x1, y0, y1) and reduced by f (box aligned on f)."""
        key = (name, f, box)
        if key in self._proxy:
            return self._proxy[key]
        x0, x1, y0, y1 = box
        t = (self.valid_host if name == "valid" else self._host[name])[..., y0:y1, x0:x1].to(self.dev)
        if name == "valid":
            t = t if f == 1 else F.avg_pool2d(t[None, None].float(), f)[0, 0] > 0.99
        else:
            t = t.float() if f == 1 else F.avg_pool2d(t.float()[None], f)[0]
        if f > 1 or box != (0, self.W, 0, self.H):      # the full resolution of the whole grid is not kept on the device
            if len(self._proxy) > 12:
                self._proxy.clear()
            self._proxy[key] = t
        return t

    # ------------------------------------------------------------------ public
    @torch.no_grad()
    def render(self, s: SimpleSettings, scale: float = 1.0, region=None, fit: dict | None = None, *,
               draft: bool = False, stop=None) -> Layers:
        """``draft`` and ``stop`` are accepted for the engine's interface: a simple rendering is quick and exact."""
        from ..core.determinism import deterministic
        with deterministic():
            return self._render(s, scale, region)

    def _geometry(self, scale: float, region):
        """(f, the region (x0, x1, y0, y1) on multiples of f, the box rendered around it with a margin for the
        smoothings)."""
        f = max(1, int(round(1 / scale)))
        Hf, Wf = self.H // f * f, self.W // f * f
        if region is None:
            x0, x1, y0, y1 = 0, Wf, 0, Hf
            box = (0, Wf, 0, Hf)
        else:
            x0, x1, y0, y1 = (int(round(float(v))) for v in region)
            x0, x1 = sorted((min(max(x0, 0), Wf), min(max(x1, 0), Wf)))
            y0, y1 = sorted((min(max(y0, 0), Hf), min(max(y1, 0), Hf)))
            x0, y0 = x0 // f * f, y0 // f * f
            x1, y1 = min(-(-x1 // f) * f, Wf), min(-(-y1 // f) * f, Hf)
            if x1 <= x0 or y1 <= y0:
                raise ValueError(f"empty region {list(region)} on a {self.W} x {self.H} grid")
            pad = -(-int(REGION_PAD_SIGMAS * 8.0 + 8) // f) * f          # the widest smoothing, 8 px
            box = (max(0, x0 - pad), min(Wf, x1 + pad), max(0, y0 - pad), min(Hf, y1 + pad))
        if box == (0, Wf, 0, Hf) and f == 1:
            box = (0, self.W, 0, self.H)
        return f, (x0, x1, y0, y1), box

    def _finish(self, y: torch.Tensor, f: int, reg, box, region, info: dict) -> Layers:
        """The rendering of the box, outside the covered pixels black, cut to the region."""
        x0, x1, y0, y1 = reg
        y[:, ~self._layer("valid", f, box)] = 0
        bx0, _, by0, _ = box
        y = y[:, (y0 - by0) // f:(y1 - by0) // f, (x0 - bx0) // f:(x1 - bx0) // f]
        if region is not None:
            info["region"] = [x0, x1, y0, y1]
        return Layers(y, 1.0 / f, info)

    @staticmethod
    def tone(x: torch.Tensor, st: dict, s: SimpleSettings, linked: bool) -> torch.Tensor:
        """The base stretch of a linear image, the automatic one (linked: on the luminance's statistics; else each
        channel on its own) or the Arcsinh, then the faint tones, the contrast and the saturation."""
        sky = s.sky                                # where the sky sits once stretched (Faint tones turns around it)
        arcsinh = getattr(s, "stretch", "auto") == "arcsinh" and not st.get("stretched")
        if st.get("stretched"):                    # an image already stretched (issue #43): as it is
            y = x.clamp(0, 1)
        elif arcsinh:
            y, sky = SimpleRenderEngine._arcsinh(x, st, s, linked)
        elif linked:
            y = SimpleRenderEngine._stretch(x, st["lum"], s.sky)
        else:
            y = torch.stack([SimpleRenderEngine._stretch(x[c], st["channels"][c], s.sky) for c in range(3)])
        k = 0.0 if st.get("stretched") or arcsinh else float(getattr(s, "keep_colours", 0.0))
        if k > 0:
            # the luminance stretched and the channels scaled by its gain (Lupton et al. 2004, PASP 116, 133): the
            # ratios of the linear image kept; the black point first, as the stretch has it
            lum = st["lum"]
            c0 = lum["median"] - 2.8 * lum["mad"]
            xl = (x - c0).clamp(min=0)
            L = ops.luminance(xl)
            gain = SimpleRenderEngine._stretch(L + c0, lum, s.sky) / L.clamp(min=1e-6)
            yk = xl * gain[None]
            m = yk.amax(0, keepdim=True).clamp(min=1.0)              # a channel over 1: the colour kept, scaled down
            y = (1 - k) * y + k * (yk / m)
        black = 0.0 if st.get("stretched") or arcsinh else float(getattr(s, "black", 0.0))
        if black:                                  # the black point raised on the luminance, each pixel's colour kept
            y = y * black_ratio(x, st["lum"], s.sky, black)[None]
            sky = sky_level(st["lum"], s.sky, black)
        if getattr(s, "faint", 0.0) and not st.get("stretched"):    # an image already stretched keeps its tones
            y = faint_tones(y, sky, float(s.faint))
        return SimpleRenderEngine.finish(y, s)

    @staticmethod
    def finish(y: torch.Tensor, s: SimpleSettings) -> torch.Tensor:
        """The end of ``tone`` on a stretched image (3, h, w): the contrast's S-curve, then the saturation around the
        luminance."""
        if s.contrast != 0:
            y = (y + s.contrast * (3 * y * y - 2 * y ** 3 - y)).clamp(0, 1)
        Ly = ops.luminance(y)[None]
        return (Ly + s.saturation * (y - Ly)).clamp(0, 1)

    @staticmethod
    def colour_factor(x: torch.Tensor, st: dict, s: SimpleSettings) -> tuple[torch.Tensor, float]:
        """(the factor (h, w), the black point): ``tone``'s stretch of a linear colour image (3, h, w) as one factor
        per pixel, the same on its three channels: the colour-preserving stretch (Lupton et al. 2004, PASP 116, 133),
        the luminance (the luminance's statistics ``st``) brought to the screen and the channels scaled with it, by
        the automatic curve (``tone`` with Colours at 1) or the Arcsinh, a pixel over 1 brought under it, then the
        Faint tones, also a factor on the luminance, as the raised black point is (``black_ratio``; the black point
        returned stays the curve's own, median - 2.8 MAD). ``x``'s stretch is ``factor * (x - black point)`` (clipped at
        0),
        which ``finish`` ends: a factor is linear, so the channels of a mix of images can be stretched before the mix
        as well as after it (Post's combination layer, client/postfusion.py)."""
        lum = st["lum"]
        c0, hi, xm = _anchors(lum)
        xl = (x - c0).clamp(min=0)
        L = ops.luminance(xl)
        if getattr(s, "stretch", "auto") == "arcsinh":
            room = arcsinh_headroom(st, float(s.saturation), True)
            beta = arcsinh_strength(st, s)
            w = hi - c0
            g = asinh_factor(L / w, beta) / w / room
            sky = asinh_level(xm, beta) / room
        else:
            g = SimpleRenderEngine._stretch(L + c0, lum, s.sky) / L.clamp(min=1e-6)
            sky = s.sky
        g = g / (xl * g[None]).amax(0).clamp(min=1.0)
        black = 0.0 if getattr(s, "stretch", "auto") == "arcsinh" else float(getattr(s, "black", 0.0))
        if black:                                  # the black point raised: one more factor on the luminance
            g = g * black_ratio(x, lum, s.sky, black)
            sky = sky_level(lum, s.sky, black)
        if getattr(s, "faint", 0.0):
            y = xl * g[None]
            r = faint_ratio(y, sky, float(s.faint))
            g = g * r / (y * r[None]).amax(0).clamp(min=1.0)
        return g, float(c0)

    def _render(self, s: SimpleSettings, scale: float, region) -> Layers:
        f, reg, box = self._geometry(scale, region)
        st = self.prep["stats"]
        if "filters" in self._host:                # a combination's colours per filter: from its filters
            fp = self.prep["filters"]
            y = per_filter(self._layer("filters", f, box), fp["stats"], fp["matrix"], s, fp.get("adjust"),
                           fp["roles"], lines=fp.get("lines") or ())
            return self._finish(self.finish(y, s), f, reg, box, region,
                                {"stretch": "per filter", "linked": False, "noise_mix": 1.0})
        x = self._layer("lin", f, box)
        linked = bool(self.prep.get("linked", True))
        mix = float(s.noise_mix) if self.has_raw else 1.0
        if mix < 1:
            x = mix * x + (1 - mix) * self._layer("raw", f, box)
        if s.smooth_px > 0:
            # faint areas smoothed, bright ones kept (decided on the denoised luminance, from its 40th to 85th
            # percentile)
            w = _smoothstep(ops.luminance(self._layer("lin", f, box)), st["lum_p40"], st["lum_p85"])[None]
            x = w * x + (1 - w) * ops.gaussian_blur(x, s.smooth_px / f)
        raw = self.prep.get("stats_raw")
        mixed = {"lum": _mix_stats(st["lum"], raw and raw["lum"], mix),
                 "channels": [_mix_stats(st["channels"][c], raw and raw["channels"][c], mix) for c in range(3)],
                 "stretched": bool(st.get("stretched"))}
        if getattr(s, "black", 0.0):
            mixed["lum"] = {**mixed["lum"], "floor": self.floor()}
        if s.halpha:
            x = emission(x, self.continuum(), float(s.halpha), f)
        y = self.tone(x, mixed, s, linked)
        return self._finish(y, f, reg, box, region, {"stretch": getattr(s, "stretch", "auto"), "linked": linked,
                                                     "noise_mix": mix})

    @staticmethod
    def _arcsinh(x: torch.Tensor, st: dict, s: SimpleSettings, linked: bool) -> tuple[torch.Tensor, float]:
        """The colour-preserving arcsinh stretch of a linear image (``arcsinh_curve``), scaled as a whole so that its
        brightest channel's white point fits (``arcsinh_headroom``), and the level its sky lands at. A pixel still over
        1 is divided by its largest channel, its colour kept (Lupton et al. 2004)."""
        room = arcsinh_headroom(st, float(s.saturation), linked)
        y, sky = arcsinh_curve(x, st, s, linked)
        y = y / room
        return (y / y.amax(0, keepdim=True).clamp(min=1.0)).clamp(0, 1), sky / room

    @staticmethod
    def _stretch(x: torch.Tensor, st: dict, target: float) -> torch.Tensor:
        """Linked or one channel: black at median - 2.8 MAD, white at the 99.995th percentile, the median at target."""
        c0, hi, xm = _anchors(st)
        m = mtf_midtone(xm, target)
        return mtf(((x - c0) / (hi - c0)).clamp(0, 1), m).clamp(0, 1)


def image_stats(lin: np.ndarray, shown: np.ndarray) -> dict:
    """The statistics a simple rendering needs, on the shown pixels of a linear (3, H, W) image: of the luminance
    and of each channel (median, MAD, 99.995th percentile), and the luminance's 40th and 85th percentiles."""
    def one(v: np.ndarray) -> dict:
        med = float(np.median(v))
        return {"median": med, "mad": 1.4826 * float(np.median(np.abs(v - med))),
                "p99995": float(np.percentile(v, 99.995))}
    L = (0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2])[shown]
    out = {"lum": one(L), "channels": [one(lin[c][shown]) for c in range(3)]}
    out["lum_p40"], out["lum_p85"] = (float(v) for v in np.percentile(L, [40, 85]))
    return out
