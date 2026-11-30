"""The stages of v2 projects (``V2_STAGES``) and the tables the stage keys need.

``V2_STAGES()`` is ``stages.all_stages()`` (the stages v1's ``Pipeline`` runs) followed by the stages only v2
workflows have (``NEW_STAGES``). ``core/workflow.py`` builds the chains on it and ``core/store.py`` keys the results
with the tables below.
"""
from __future__ import annotations

from ..core.stage import Stage

#: fields an ``auto()`` can set, per stage: never stripped from a key at their static default (a stored value equal to
#: the default overrides the automatic one)
AUTO_FIELDS: dict[str, frozenset[str]] = {
    "calibrate": frozenset({"workers"}),
    "register": frozenset({"workers"}),
    "stack": frozenset({"scale", "pixfrac", "min_transparency", "half_block", "drizzle_rejection", "method"}),
    "astrometry": frozenset({"ra", "dec", "target", "pixel_um", "focal_mm"}),
    "color": frozenset({"aperture"}),
    "denoise": frozenset({"adaptation"}),                # long when the half-stacks' noise is not dithered
}
#: settings whose default changed after results had been keyed under the previous one: {stage: {field: the previous
#: default}}. The key holds such a field's effective value unless it is the previous default (core/store.py), so a
#: definition that stored the previous default keeps its key and one that leaves the field unset gets a new one
KEY_BASELINE: dict[str, dict[str, object]] = {
    "stack": {"selection": "thresholds"},
}
#: settings removed from a stage: a definition that still stores one is read without it
RETIRED: dict[str, frozenset[str]] = {
    # gain, read_noise, core_tolerance: the drizzle rejection measures the spread, it has no noise model
    "stack": frozenset({"rejection", "weighting", "normalisation", "scale_rule", "gain", "read_noise",
                        "core_tolerance"}),
    "register": frozenset({"channel_align", "fwhm_method"}),
    # white_temp: the white reference is a spectrum of Siril's database (white_ref), Siril offers no blackbody
    "color": frozenset({"correction", "hii_weight", "camera_profile", "synthetic_weight", "profile_tolerance",
                        "white_temp"}),
    "background": frozenset({"sky_order", "large_scale_px"}),
    # the network trained from scratch on each image, replaced by the pretrained one (stages/denoise.py)
    # and the automatic adaptation of the monochrome stacks of few frames (issue #45)
    "denoise": frozenset({"iterations", "patch", "batch", "learning_rate", "reuse_model", "mono_adapt"}),
    # the deep catalogue and the faint stars of the star model (the Stars block before its network)
    "catalogs": frozenset({"deep_stars", "g_deep", "g_faint", "max_faint"}),
    # the combinations' balance is not a percentile (stages/combine.py): the narrow-band ones equalise their filters
    # to the H-alpha, the broadband ones use Siril's linear match to the red (RGB) or the luminance (LRGB); the
    # narrow-band ones mix their hues as they are: no lightness of the filters, no colour smoothing
    "combine_sho": frozenset({"percentile", "lightness", "smoothing", "radius"}),
    "combine_ho": frozenset({"percentile", "lightness", "smoothing", "radius"}),
    "combine_rgb": frozenset({"percentile"}),
    "combine_lrgb": frozenset({"percentile"}),
    # a setting of 2026-11-17 withdrawn (tuned on two test images): definitions saved with it still load
    "star_removal": frozenset({"halos"}),
}
#: removed settings whose last value stays in every key, so that the results computed with it keep their keys:
#: {stage: {field: value}} (the Moffat star measure and the drizzle coverage rule are now the only behaviour)
KEY_CONSTANTS: dict[str, dict[str, object]] = {
    "stack": {"scale_rule": "coverage"},
    "register": {"fwhm_method": "moffat"},
}
#: fields without effect on the results (left out of the keys)
NON_KEY: dict[str, frozenset[str]] = {
    "calibrate": frozenset({"workers"}),
    "register": frozenset({"workers"}),
    "image": frozenset({"path"}),                                # the file is keyed by its name, size and date (core/store.py)
    "align_on": frozenset({"reference"}),                        # the reference workflow's keys stand for it (core/store.py)
}
from .combine import STAGES as _COMBINE  # noqa: E402 (the combinations' stages)

# a combination's inputs' folders: their workflows' keys stand for them (core/store.source_part)
# and the folders of the plate solution it hands on (the keys of the solution's stages stand for them); its recipe is in
# its source part (core/store.source_part; the four types' frozen recipes are their stages and versions); its inputs'
# filter bands are read from their image files' headers, which those files' keys stand for
NON_KEY.update({st: frozenset({"inputs", "solution", "recipe", "bands"}) for st in _COMBINE})
#: the stages only v2 workflows have (issue #43: the sessions' join and the image source)
NEW_STAGES = ("gradient", "render_simple", "star_removal", "sessions", "image", "align_on", *_COMBINE, "deconv",
              "synth_stars")


def new_stages() -> list[Stage]:
    from .align_on import AlignOn
    from .combine import ALL as COMBINATIONS
    from .deconv import Deconv
    from .gradient import Gradient
    from .image import ImageSource
    from .render_simple import RenderSimple
    from .sessions import Sessions
    from .star_removal import StarRemoval
    from .synth_stars import SynthStars
    return [Gradient(), RenderSimple(), StarRemoval(), Sessions(), ImageSource(), AlignOn(), *(c() for c in COMBINATIONS),
            Deconv(), SynthStars()]


def V2_STAGES() -> list[Stage]:            # noqa: N802 (a table, built on first use: it imports every stage)
    """``all_stages()`` in their order, then ``NEW_STAGES`` (``core/workflow.ORDER`` places them)."""
    from . import all_stages
    return all_stages() + new_stages()
