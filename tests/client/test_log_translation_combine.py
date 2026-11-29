"""The combination's log lines and the recipe stage's name reach the French window translated."""
from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from astro_gpu.client import app as appmod  # noqa: E402,F401
from astro_gpu.client import i18n  # noqa: E402
from astro_gpu.client.services.run import engine_text  # noqa: E402


def test_sky_removed_and_neutralisation_lines_are_in_french():
    i18n.set_language("fr")
    try:
        assert engine_text("sky removed (level, noise): R -0.06, 0.019").startswith("ciel retiré")
        out = engine_text("simple output 5933 x 4896 from stack/drz_full, useful frame x 0-5933, y 0-4896; "
                          "sky: fusion's background neutralisation")
        assert "neutralisation du fond" in out and "fusion's" not in out
    finally:
        i18n.set_language("en")


def test_hbeta_line_is_in_french_whole():
    i18n.set_language("fr")
    try:
        out = engine_text("H-beta: 0.64 of Ha to green (the dust-free default: 486 nm in V: 1 x 2.0 / 3.0 nm "
                          "(the widths of I and V) x (555 / 814 nm, their pivots)^2 / 2.86, channels in F_nu)")
        assert out.startswith("H-bêta") and "largeurs" in out and "dans V" in out and "green" not in out
    finally:
        i18n.set_language("en")


def test_a_recipe_combination_line_in_the_console_does_not_recurse():
    """The console names a recipe's stage by its block's row; a stage no row holds falls back to its title, and the
    two never call each other for ever (the run ended with an unexpected error)."""
    from types import SimpleNamespace
    from astro_gpu.client.services.run import RunController
    job = SimpleNamespace(stage="combine_recipe", key="k", wf=[1], block="combine_recipe")
    me = SimpleNamespace(track=SimpleNamespace(plan=None), model=SimpleNamespace(title=lambda s: s),
                         names={}, _titles=(None, {}))
    me.track.jobs = [job]
    me._row_title = lambda j: RunController._row_title(me, j)
    me.block_title = lambda j: RunController.block_title(me, j)
    me.stage_title = lambda s: RunController.stage_title(me, s)
    assert RunController.stage_title(me, "combine_recipe") == "combine_recipe"


def test_the_color_block_s_per_filter_line_is_in_french_in_the_window_and_in_a_reopened_project(tmp_path):
    """The Color block's line after a combination made per filter: the engine's log file is in English (as every
    line of it), the window's Journal says it in French, live or read back from that file."""
    from astro_gpu.client.logview import last_run_text
    from astro_gpu.stages.color import PER_FILTER
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "journal.md").write_text(f"## run\n- 2026-11-29 21:04:40 [color] {PER_FILTER}\n",
                                                  encoding="utf-8")
    i18n.set_language("fr")
    try:
        assert engine_text(PER_FILTER).startswith("pas de balance des couleurs : la combinaison avant ce bloc")
        out = last_run_text(tmp_path)
        assert "[color] pas de balance des couleurs" in out and "no colour balance" not in out
        from astro_gpu.client.panel import COLOR_PER_FILTER
        assert i18n._(COLOR_PER_FILTER).startswith("Sans effet ici")
    finally:
        i18n.set_language("en")


def test_a_combination_s_mix_line_is_in_french():
    """The combination's last line (its title, its filters, each one's scale) reaches the French window translated."""
    i18n.set_language("fr")
    try:
        out = engine_text("HaRGB from R, G, B, Ha; channel scales R 1, G 0.8177, B 0.7846, Ha 0.02931")
        assert out.startswith("HaRVB à partir de R, G, B, Ha ; échelles des canaux R 1, G 0,8177") and "from" not in out
    finally:
        i18n.set_language("en")
