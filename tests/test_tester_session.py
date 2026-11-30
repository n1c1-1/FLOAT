"""tools/tester/session.py: a usability session's own settings keep its files inside the session's folder."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _session():
    spec = importlib.util.spec_from_file_location("tester_session", ROOT / "tools" / "tester" / "session.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_a_session_caches_its_calibrated_frames_in_its_own_folder_unless_the_tester_chose_another(tmp_path):
    """A new session's settings put its cache of calibrated frames (and its new projects) inside the session, not in the
    user's own cache in the home folder; a cache the tester chose in the session is kept when it starts again."""
    s = _session()
    sdir = tmp_path / "session"
    f = s.session_settings(sdir, "fr")
    data = json.loads(f.read_text(encoding="utf-8"))
    assert f == sdir / "settings" / "astro_gpu" / "settings.json"
    assert data["cache_dir"] == (sdir / "cache").as_posix() and data["last_folder"] == (sdir / "projects").as_posix()
    assert data["language"] == "fr"
    data["cache_dir"] = (tmp_path / "elsewhere").as_posix()
    f.write_text(json.dumps(data), encoding="utf-8")
    again = json.loads(s.session_settings(sdir, "en").read_text(encoding="utf-8"))
    assert again["cache_dir"] == (tmp_path / "elsewhere").as_posix() and again["language"] == "en"
