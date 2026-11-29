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
