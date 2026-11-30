"""The main window of the client.

Home: the recent projects and the sections of folders. A project has three modes over the same blocks:
* Graph: the workflows as a graph of blocks, the tools on top, the selected block's settings on the right;
* Inspect: the image of one block, large, the workflow as a strip, the same settings with the measurements;
* Post: the workflows' layers, masks and filter layers (Post is the Inspect view of the Post block).
Settings hold the application preferences; the language takes effect at once (the menus, Home and the project screen
are built again). Spec mode shows, disabled and marked ◇, what the engine does not have yet.

The shell opens, creates and lists v2 projects (core/project2) and never writes into a project unless the user edits
it or saves it elsewhere; a project of an older version (v1) is imported first (previous.py), its folder untouched.
Once a project is open the window holds, for it:
* ``s``: the ProjectModel (model.py) every view reads and edits; its edits wait for Save (the project is written by
  Save, and before a run; meanwhile a recovery copy is kept, drafts.py);
* ``run``: the RunController (services/run.py): the plan dialog, the detached run, its progress and the Log console;
* ``render``: the RenderWorker of Post (services/render.py), made when Post is first shown and kept while the project
  is open, so that a rebuilt screen (a change of language) does not load the engines again.
The views are built again with the project screen: ``graph`` (GraphPage), ``tune`` (TuneView, holding Frames and the
Post page; made the first time Inspect is shown or reached). Classes: ``Main`` (the window), ``OpenProject`` (the open
project as the shell knows it), ``PageHolder`` (makes a page, Inspect or Post, the first time it is shown).

    python -m astro_gpu.client [project folder]
"""
from __future__ import annotations

import html
import os
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QCoreApplication, QEvent, QEventLoop, QLibraryInfo, QLocale, QObject, Qt, QTimer, QTranslator
from PySide6.QtGui import QAction, QFont, QFontMetrics, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QButtonGroup,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QStackedWidget,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .. import __version__, api
from ..core import project2
from ..core.files import write_json
from ..core.project import Target
from . import APP_MOTTO, APP_NAME, drafts, journal, prefs, templatefiles
from . import layout as lay
from .gcguard import GuiGarbageCollector
from .home import HomeView, ask_project_name, forget_state
from .i18n import _, language, plain_error, plural, quoted, set_language
from .icons import app_icon
from .icons import icon as make_icon
from .icons import IconLabel, icon_only, set_icon
from .logview import LogPanel
from .services.run import duration_text
from .services.worker import ApiWorker, Machine, machine_info
from .settingsdlg import SettingsDialog, auto_device, device_items
from .widgets import NEW, QSS, WARN, cap_dialog, clear, label, size_within

EXTRA_QSS = ("QSlider:horizontal { margin-left: 6px; margin-right: 6px; }"
             "QMenuBar { background: #1c1f26; } QMenuBar::item:selected { background: #2b3446; }")
HELP = """<h2>{title}</h2>
<p><i>{motto}</i></p><p>{p1}</p><p>{p2}</p>"""

_qt_translator: QTranslator | None = None


def apply_language(code: str):
    """The language of the texts, of Qt's own buttons (Yes, No…) and of the numbers (a decimal comma in French)."""
    global _qt_translator
    set_language(code)
    lang = language()
    QLocale.setDefault(QLocale(QLocale.French, QLocale.France) if lang == "fr"
                       else QLocale(QLocale.English, QLocale.UnitedStates))
    app = QCoreApplication.instance()
    if app is None:
        return
    if _qt_translator is not None:
        app.removeTranslator(_qt_translator)
        _qt_translator = None
    if lang != "en":
        t = QTranslator(app)
        if t.load(f"qtbase_{lang}", QLibraryInfo.path(QLibraryInfo.TranslationsPath)):
            app.installTranslator(t)
            _qt_translator = t


def no_block(w) -> bool:
    """A workflow with no block placed after its source (GUI exploration 6.5: it is not "up to date", it has nothing
    to compute); a Combine channels computes itself, a workflow made before the free graph has its blocks; an image is
    computed to go to Post as it is, whether stretched or linear."""
    from ..core.project2 import is_fusion
    from ..core.workflow import source_of
    return w.blocks is not None and not is_fusion(w) and source_of(w) not in ("stretched", "image") and \
        all(b.get("block") == "output" for b in w.blocks)


def images_only(s) -> bool:
    """Whether every workflow starts from an Image block (no Session): what is missing then is its file, not "lights
    or image" (GUI exploration round 2: the "Already stretched image" template)."""
    srcs = [q.source for q in s.paths if not (q.source and "fusion" in q.source)]
    return bool(srcs) and all(isinstance(x, dict) and "path" in x for x in srcs)


def machine_text(machine: Machine | None, device: str) -> tuple[str, bool]:
    """The machine named in the top bar, and whether a GPU computes (orange without one)."""
    if machine is None:
        return "", True
    if device == "cpu":
        return _("CPU only"), False
    if not machine.gpus:
        return _("CPU only (no GPU)"), False
    g = machine.gpu(device) or max(machine.gpus, key=lambda x: x.memory_gb)
    return g.name, True


class OpenProject:
    """The open project as the shell knows it: its folder, its definition and its history (for the Log). The model of
    the views (``Main.s``) shares the definition and the history."""

    def __init__(self, root: Path, definition: project2.Project2):
        self.root = Path(root)
        self.definition = definition
        self.history: list[tuple] = []

    @property
    def name(self) -> str:
        return self.definition.name

    @property
    def target(self) -> str:
        return self.definition.target.name or ""

    def log(self, template: str, **args):
        """A history line: an English template and its arguments, translated when shown."""
        self.history.append((time.strftime("%H:%M:%S"), template, args))


class SessionLog:
    """The history of what the window does outside a project (Home's Log): Settings' Clear unused, for one. Read by a
    LogPanel as a project's history is."""
    root = None

    def __init__(self):
        self.history: list[tuple] = []

    def log(self, template: str, **args):
        self.history.append((time.strftime("%H:%M:%S"), template, args))


class Placeholder(QWidget):
    """A centred dim note in an empty place (tests stand it in for a page)."""

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.setObjectName("root")
        v = QVBoxLayout(self)
        v.addStretch(1)
        t = label(title, "dim")
        t.setAlignment(Qt.AlignCenter)
        v.addWidget(t)
        v.addStretch(1)


class PageHolder(QWidget):
    """A page's place, the page made the first time it is shown or reached (``ensure``), not when the project opens:
    Post in Inspect (its engines: on the CPU, a layer's engine takes seconds), Inspect in the modes (#115: its viewers,
    frames page and browser froze the screen 0.2 s as a project opened, hidden)."""

    def __init__(self, make, parent=None):
        super().__init__(parent)
        self.setObjectName("root")
        self._make = make
        self._making = False                         # what the page's making reaches for meanwhile is not made twice
        self.page = None
        self._v = QVBoxLayout(self)
        self._v.setContentsMargins(0, 0, 0, 0)

    def ensure(self):
        if self.page is None and not self._making:
            self._making = True
            try:
                page = self._make()
            finally:
                self._making = False
            self.page = page
            self._v.addWidget(page)
        return self.page

    def showEvent(self, e):                                          # noqa: N802 - Qt's name
        super().showEvent(e)
        self.ensure()


#: a word said with a link (Undo, Undo there) stays at least this long (ms), and while the mouse is over it
LINK_MS = 10000
#: an edit is copied for the recovery after a crash this long after it (ms)
RECOVERY_MS = 3000
#: the place of the project's name in the bar above the pages: fixed, so that the tabs never move with a name's length
TITLE_W = 250
#: an unattended run (the test suite, a walkthrough script) answers the save question beforehand: "save", "discard" or
#: "cancel"; never set, the question is asked, with or without a screen
SAVE_ANSWER_ENV = "FLOAT_SAVE_ANSWER"


class Banner(QFrame):
    """A failure said without stopping the user: a strip over the window, until it is closed or replaced; ``ask``: with
    what can be done about it."""

    def __init__(self):
        super().__init__()
        self.setObjectName("banner")
        self.setStyleSheet("QFrame#banner { background: #3a2f1c; border-bottom: 1px solid #5a4a26; }")
        h = QHBoxLayout(self)
        h.setContentsMargins(10, 5, 6, 5)
        h.addWidget(IconLabel("warning", 16, "warning"))
        self.text = label("", "", wrap=True)
        h.addWidget(self.text, 1)
        self.actions_box = QHBoxLayout()
        h.addLayout(self.actions_box)
        self.close_b = icon_only(QToolButton(), "remove", _("Close"))
        self.close_b.setAutoRaise(True)
        self.close_b.clicked.connect(self.hide)
        h.addWidget(self.close_b)
        self.hide()

    def say(self, text: str, tip: str = ""):
        """``tip``: what is read on hover only (the whole path of a folder the strip names)."""
        self.ask(text)
        self.text.setToolTip(tip)

    def ask(self, text: str, *actions):
        """``actions``: (words, what they do); each closes the strip first."""
        clear(self.actions_box)
        for words, fn in actions:
            b = QPushButton(words)
            b.clicked.connect(lambda _x=False, f=fn: (self.hide(), f()))
            self.actions_box.addWidget(b)
        self.close_b.setVisible(not actions)
        self.text.setText(text)
        self.text.setToolTip("")
        self.show()


class _FieldUndo(QObject):
    """Ctrl+Z (Ctrl+Y) with the cursor in a field of the window: the field's own Undo while it has something to undo
    (what was typed in it), else the window's Undo, as Edit > Undo (after Apply, the notice says Ctrl+Z while the cursor
    is often still in the field: the field took the key and did nothing)."""

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self._on = None                                  # the field of the window that has the keyboard now
        # only the field that has the keyboard is watched, never the whole application: a filter on every event of
        # the application crashed now and then (access violation) while windows were made and destroyed
        QApplication.instance().focusChanged.connect(self._focus)

    def _focus(self, _old, new):
        if self._on is not None:
            try:
                self._on.removeEventFilter(self)
            except RuntimeError:                         # the field is gone with its page
                pass
            self._on = None
        try:
            mine = isinstance(new, (QLineEdit, QPlainTextEdit, QAbstractSpinBox)) and new.window() is self.window
        except RuntimeError:
            mine = False
        if mine:
            new.installEventFilter(self)
            self._on = new

    def eventFilter(self, obj, e):                                    # noqa: N802 - Qt's name
        if e.type() != QEvent.ShortcutOverride or not isinstance(obj, (QLineEdit, QPlainTextEdit, QAbstractSpinBox)):
            return False
        undo = e.matches(QKeySequence.Undo)
        if not (undo or e.matches(QKeySequence.Redo)) or obj.window() is not self.window:
            return False
        field = obj.findChild(QLineEdit) if isinstance(obj, QAbstractSpinBox) else obj    # a spin box's own text
        if isinstance(field, QLineEdit):
            left = field.isUndoAvailable() if undo else field.isRedoAvailable()
        elif isinstance(field, QPlainTextEdit):
            doc = field.document()
            left = doc.isUndoAvailable() if undo else doc.isRedoAvailable()
        else:
            left = True
        if left:
            return False
        e.ignore()                                     # not the field's: the window's shortcut takes the key
        return True


class Main(QMainWindow):
    def __init__(self, worker: ApiWorker | None = None):
        super().__init__()
        self._field_undo = _FieldUndo(self)             # Ctrl+Z in a field with nothing left to undo: the window's
        self.worker = worker or ApiWorker(self)
        self.worker.done.connect(self._worker_done)
        from .services.selftest import job as card_test_job
        card_test_job().changed.connect(self._card_tested, Qt.QueuedConnection)
        self.worker.failed.connect(self._worker_failed)
        self.project: OpenProject | None = None
        self.s = None                                # the ProjectModel of the views
        self._live_cache = None                      # the open project's definition while Clear unused asks
        self._recovery_mine = False                  # the recovery copy of this project is this session's
        self._recovery_timer = QTimer(self)
        self._recovery_timer.setSingleShot(True)
        self._recovery_timer.setInterval(RECOVERY_MS)
        self._recovery_timer.timeout.connect(self._write_recovery)
        drafts.clean_orphans()
        self.run = None                              # the RunController of the project
        self.render = None                           # the RenderWorker of Post (made when Post is first shown)
        self.machine: Machine | None = None
        self.home: HomeView | None = None
        from .services import extracts
        # a catalogue's download ends (it goes on with Settings closed): the blocks waiting for it can run
        extracts.job().finished.connect(self.sky_changed, Qt.QueuedConnection)
        self.proj_screen: QWidget | None = None
        self._inspect_holder: PageHolder | None = None   # Inspect's place in the modes (its views: ``tune``…)
        self.graph = self.tune = self.frames = self.browser = self.steps = self.post_holder = None
        self.mode = 0
        self._last_step = None                       # the block Inspect showed before Post
        self._pending = False
        self._run_widget = None
        self._thumb_of = None                        # the Post image last left as the project's Home picture
        self._flash = ""                             # a word said for a few seconds in place of the status line
        self._flash_timer = QTimer(self)
        self._flash_timer.setSingleShot(True)
        self._flash_timer.timeout.connect(self._flash_end)
        self._flash_html = ""                        # the word said with its link, as the status line shows it
        self._post_lists = journal.Lists()           # the stamps of Post's own steps (the window's one order of Undo)
        self._undone_at: dict[int, int] = {}         # an undone step's stamp -> the stamp its change had (see _history_do)
        self._made_at: dict[int, int] = {}           # a redone step's stamp -> the stamp its change had before its Undo
        self.setAcceptDrops(True)                    # files dropped where no page takes them: said (dropped_elsewhere)
        self.screens = QStackedWidget()
        self.banner = Banner()
        root = QWidget()
        rv = QVBoxLayout(root)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.setSpacing(0)
        rv.addWidget(self.banner)
        rv.addWidget(self.screens, 1)
        self.session_log = SessionLog()              # Home's Log: what the window does outside a project
        self.home_logp = LogPanel(self.session_log)
        self.home_logp.setVisible(False)
        rv.addWidget(self.home_logp)
        self.screens.currentChanged.connect(lambda _i: self._sync_home_log())
        self.setCentralWidget(root)
        self.status = label("", "small")
        self.status.setTextInteractionFlags(Qt.LinksAccessibleByMouse)
        self.status.linkActivated.connect(self._flash_linked)          # a word's link (Undo there)
        self.statusBar().addWidget(self.status, 1)
        self.refine_note = label("", "small")                       # Post's full resolution on its way: said here,
        self.statusBar().addPermanentWidget(self.refine_note)       # never over the picture
        self.spec_note = label("", "small")
        self.statusBar().addPermanentWidget(self.spec_note)
        self.b_log = QPushButton(_("Log"))
        self.b_log.setCheckable(True)
        self.b_log.setObjectName("toggle")
        self.b_log.toggled.connect(self.toggle_log)
        self.statusBar().addPermanentWidget(self.b_log)
        self.statusBar().setStyleSheet("QStatusBar { background: #1c1f26; border-top: 1px solid #2a2f38; }")
        self.setMinimumSize(*lay.MIN_WINDOW)
        # a greyed control says why on hover, the window active or not (the run's window, a dialog just closed or another
        # program in front: Qt shows no tooltip over an inactive window, and the testers saw greyed controls without
        # their reason, 4 of 5 tried)
        self.setAttribute(Qt.WA_AlwaysShowToolTips)
        self.size_range = None                       # issue #44: the window's size range (layout.py)
        self.compact = False
        self.build_menus()
        # Tab: focus goes on in a field, as in a form; elsewhere it hides the panels (a reference editor's habit)
        for seq, fn in (("Tab", self._tab), ("Shift+Tab", self._shift_tab), ("Backtab", self._shift_tab),
                        ("Shift+Backtab", self._shift_tab)):
            sc = QShortcut(QKeySequence(seq), self)
            sc.setContext(Qt.WindowShortcut)
            sc.activated.connect(fn)
        self.show_home()
        self.worker.submit("machine", machine_info)
        prefs.watch(self._settings_trouble)          # an unreadable settings file, a failed write: said in the banner

    def _settings_trouble(self, kind: str, detail: str):
        if kind == "unreadable" and detail:
            self.banner.say(_("The settings file could not be read: it is kept as {name}, and the default settings "
                              "are used.").format(name=detail))
        elif kind == "unreadable":
            self.banner.say(_("The settings file could not be read nor set aside: the default settings are used, and "
                              "no change is written to it."))
        else:
            self.banner.say(_("The settings cannot be written: {why}").format(why=plain_error(detail)))

    # ------------------------------------------------------------ menus
    def build_menus(self):
        mb = self.menuBar()
        for m in mb.findChildren(QMenu, options=Qt.FindDirectChildrenOnly):
            m.deleteLater()                          # with their actions; later, as one of them may be running
        mb.clear()
        has = self.project is not None
        spec = prefs.spec()

        def act(menu, text, fn=None, key=None, checkable=False, enabled=True, new=False, role=None):
            a = QAction(text + ("  ◇" if new else ""), menu)
            if role:
                a.setIcon(make_icon(role, 16))
            if key:
                a.setShortcut(QKeySequence(key))
            a.setCheckable(checkable)
            if fn is not None:
                a.triggered.connect(lambda _checked=False, f=fn: f())     # not the checked flag as an argument
            a.setEnabled(enabled and not new)
            if new:
                a.setToolTip("◇ " + _("Not in the engine yet."))
            menu.addAction(a)
            return a

        f = mb.addMenu(_("File"))
        act(f, _("Home"), self.go_home, "Ctrl+H", role="home")
        act(f, _("New project"), self.new_project, "Ctrl+N", role="new")
        act(f, _("Open images…"), self.open_images, role="open")
        act(f, _("Open project…"), self.open_other, "Ctrl+O", role="open")
        self._recent_menu = f.addMenu(_("Recent projects"))
        self._recent_menu.setToolTipsVisible(True)
        self._fill_recent()
        f.aboutToShow.connect(self._fill_recent)         # a project saved or opened since is listed when the menu opens
        f.addSeparator()
        act(f, _("Save"), self.save, "Ctrl+S", enabled=has, role="save")
        act(f, _("Save as…"), self.save_as, enabled=has, role="save")
        act(f, _("Save as template"), self.save_template, enabled=has, role="save")
        f.addSeparator()
        self.a_export = act(f, _("Export image…"), self.export, "Ctrl+E", enabled=has, role="export")
        if spec:
            act(f, _("Export as script…"), new=True)
        f.addSeparator()
        act(f, _("Close project"), self.close_project, "Ctrl+W", enabled=has, role="close_project")
        act(f, _("Quit"), self.close, "Ctrl+Q", role="quit")
        e = mb.addMenu(_("Edit"))
        self.a_undo = act(e, _("Undo"), self.undo, "Ctrl+Z", enabled=has, role="undo")
        self.a_redo = act(e, _("Redo"), self.redo, "Ctrl+Y", enabled=has, role="redo")
        self.a_redo.setShortcuts([QKeySequence("Ctrl+Y"), QKeySequence("Ctrl+Shift+Z")])
        e.aboutToShow.connect(self._history_texts)       # "Undo: Curves of “Filter”", as the reference editors
        e.addSeparator()
        act(e, _("Settings…"), self.open_settings, "Ctrl+,", role="settings")
        v = mb.addMenu(_("View"))
        act(v, _("Graph"), lambda: self.set_mode(0), "Ctrl+1", enabled=has, role="graph")
        act(v, _("Inspect"), lambda: self.set_mode(1), "Ctrl+2", enabled=has, role="inspect")
        act(v, _("Post"), lambda: self.set_mode(2), "Ctrl+3", enabled=has, role="layers")
        act(v, _("Report"), lambda: self.set_mode(3), "Ctrl+4", enabled=has)
        self.a_frames = act(v, _("Open frames"), self.open_frames, enabled=has, role="inspect")   # the session panel's
        v.aboutToShow.connect(self._frames_action)       # greyed when no session is chosen, with why
        v.addSeparator()
        # 100 %: the key 1 of the image views and the graph (Ctrl+1 is the Graph page above); shown, not bound here,
        # so that a 1 typed in a field stays a 1
        act(v, _("Zoom 100 %") + "\t1", self.zoom_100, enabled=has)
        self.a_hide = act(v, _("Hide panels") + "\tTab", lambda: self.toggle_panels("hidden"), None, True, enabled=has)
        self.a_hide_r = act(v, _("Hide right") + "\t" + QKeySequence("Shift+Tab").toString(QKeySequence.NativeText),
                            lambda: self.toggle_panels("right_hidden"), None, True, enabled=has)   # "Maj+Tab" in French
        self.a_max = act(v, _("Maximise"), lambda: self.toggle_panels("max"), "Ctrl+Space", True, enabled=has)
        act(v, _("Reset layout"), self.reset_layout, enabled=has, role="reset")
        v.addSeparator()
        act(v, _("Log"), lambda: self.b_log.toggle(), "Ctrl+L", role="log")
        self.a_spec = act(v, _("Spec mode"), None, None, True)
        self.a_spec.setChecked(spec)
        self.a_spec.toggled.connect(self.set_spec)
        r = mb.addMenu(_("Run"))
        self.a_run = act(r, _("Run all"), self.launch, "F5", enabled=has, role="run")
        self.a_here = act(r, _("Run to here"), self.run_to_here, "Shift+F5", enabled=has, role="run")   # Inspect's button's name
        r.addSeparator()
        self.a_stop = act(r, _("Stop"), self.stop_run, enabled=False, role="stop")
        h = mb.addMenu(_("Help"))
        act(h, _("Shortcuts"), self.shortcuts, "Ctrl+/")
        act(h, _("About"), self.about, "F1", role="about")
        if spec:
            act(h, _("Glossary"), new=True)
        for m in (f, e, v, r, h):
            m.setToolTipsVisible(True)
        self._update_actions()
        self._sync_layout_marks()

    def _fill_recent(self):
        """File > Recent projects, from the settings as they are now (a project just saved is in them)."""
        rec = self._recent_menu
        rec.clear()
        for r in prefs.recent():
            text = r["name"] + (f" · {r['target']}" if r.get("target") else "")
            a = rec.addAction(text)
            a.triggered.connect(lambda _x=False, path=r["path"]: self.open_project(path))
            a.setToolTip(r["path"])
        rec.setEnabled(bool(prefs.recent()))

    def _update_actions(self):
        """What the menus allow now: Undo / Redo, Stop, Export."""
        s = self.s
        if s is None:
            return
        try:
            # (greyed never on Post: it says why when pressed)
            self.a_undo.setEnabled(self._history_next("undo") is not None or self._post_shown())
            self.a_redo.setEnabled(self._history_next("redo") is not None or self._post_shown())
            for a, how, words in ((self.a_undo, "undo", _("Undo")), (self.a_redo, "redo", _("Redo"))):
                held = self._survey_held(how)            # it would move results the run reads
                if held:
                    a.setEnabled(False)
                a.setToolTip(held or words)
            self.a_stop.setEnabled(self.run is not None and self.run.running)
            self.a_stop.setToolTip(_("Stop the run: what is computed is kept") if self.a_stop.isEnabled()
                                   else _("No run in progress"))             # greyed: why (round 2)
            self.a_export.setEnabled(any(p.rendered for p in s.paths))
            from .services.run import run_here_refusal
            why = run_here_refusal(s, s.sel_step)            # a Session block is not computed: greyed, and why (#29)
            self.a_here.setEnabled(not why)
            self.a_here.setToolTip(_(why) if why else _("Run what the selected block needs, up to it"))
        except RuntimeError:                         # the menus are being rebuilt
            pass

    def _frames_refusal(self) -> str:
        """Why View > Open frames cannot open anything now, '' when a session is chosen."""
        step = getattr(self.s, "sel_step", "") or ""
        chosen = self.project is not None and (step == "sources" or step.startswith("session"))
        return "" if chosen else _("Choose a session first")

    def _frames_action(self):
        try:
            why = self._frames_refusal()
            self.a_frames.setEnabled(not why)
            self.a_frames.setToolTip(why or _("Opens its files in Inspect: add them there, kind by kind, and review "
                                              "its frames"))
        except RuntimeError:                         # the menus are being rebuilt
            pass

    def open_frames(self):
        """View > Open frames: the chosen session's files in Inspect, as its panel's button."""
        why = self._frames_refusal()
        if why:
            self.flash(why)
        else:
            self.set_mode(1)

    # ------------------------------------------------------------ small screens (issue #44)
    def resizeEvent(self, e):                                        # noqa: N802 - Qt's name
        super().resizeEvent(e)
        c = lay.size_class(self.width(), self.height(), self.size_range)
        if c != self.size_range:
            self.size_range = c
            self.apply_layout()

    def apply_layout(self):
        """What the window's size range and the user's choices say: the look, the panels, the bars."""
        cls = self.size_range or lay.LARGE
        comp = lay.compact(cls)
        if comp != self.compact:
            self.compact = comp
            self.setStyleSheet(lay.COMPACT_QSS if comp else "")
        st = lay.state(cls)
        full = bool(st["max"])
        right = "hidden" if st["hidden"] or st["right_hidden"] or full else st["right"]
        left = "hidden" if st["hidden"] or full else st["left"]
        if self.project is not None and self.proj_screen is not None:
            self.proj_bar.setFixedHeight(36 if comp else 46)
            self.proj_bar.setVisible(not full)
            self.statusBar().setVisible(not full)
            self.logp.setVisible(self.b_log.isChecked() and not full)
            if self.graph is not None:
                self.graph.set_layout(right, left)
            self._layout_inspect()
            self._layout_post()
        self._sync_layout_marks()

    def _layout_inspect(self):
        """Inspect's right panel, band of blocks and look, as ``apply_layout`` says (Inspect made after it: when it is
        first shown)."""
        cls = self.size_range or lay.LARGE
        st = lay.state(cls)
        full = bool(st["max"])
        if self._tune is not None:
            right = "hidden" if st["hidden"] or st["right_hidden"] or full else st["right"]
            self._tune.set_layout(right, not st["hidden"] and not full, lay.compact(cls))
        if self._browser is not None:
            self._browser.set_compact(lay.effective(cls) == lay.SMALL)

    def _sync_layout_marks(self):
        """The View menu's check marks: Hide panels, Hide right, Maximise."""
        st = lay.state(self.size_range or lay.LARGE)
        for a, on in ((getattr(self, "a_hide", None), st["hidden"]), (getattr(self, "a_hide_r", None), st["right_hidden"]),
                      (getattr(self, "a_max", None), st["max"])):
            if a is not None:
                a.setChecked(bool(on))

    def _layout_post(self):
        """Post's two sides: the user's choice for this size range, else the layers as the graph's palette (automatic
        on a small window) and the settings docked; Tab hides both, Shift+Tab the settings."""
        page = self._post_holder.page if self._post_holder is not None else None
        view = getattr(page, "view", None)
        if view is None:
            return
        cls = self.size_range or lay.LARGE
        st = lay.state(cls)
        gone = st["hidden"] or st["max"]
        left = "hidden" if gone else st.get("post_left") or ("auto" if st["left"] == "auto" else "docked")
        right = "hidden" if gone or st["right_hidden"] else st.get("post_right") or "docked"
        view.set_layout(left, right)
        view.set_compact(lay.compact(cls))

    def _tab(self):
        self._tab_key(True, "hidden")

    def _shift_tab(self):
        self._tab_key(False, "right_hidden")

    def _tab_key(self, forward: bool, panels: str):
        """Tab (Shift+Tab): the focus goes on in a field, as in a form, and in a block's settings; elsewhere it hides
        the panels (the right one)."""
        fw = QApplication.focusWidget()
        took = "on" if self.project is None or isinstance(fw, (QLineEdit, QAbstractSpinBox, QTextEdit, QPlainTextEdit)) \
            or (isinstance(fw, QComboBox) and fw.isEditable()) else self._settings_take_tab(fw, forward)
        if took == "on":
            self.focusNextPrevChild(forward)
        elif not took:
            self.toggle_panels(panels)

    def _settings_take_tab(self, fw, forward: bool) -> str:
        """Tab never hides the side bars while a settings field could take it: "on" with the focus in a block's
        settings (a list, a box to tick: the focus goes on), "in" with their drawer open over the page (a small window)
        and the focus elsewhere (the focus goes to its first field); "" otherwise."""
        for page in (getattr(self, "graph", None), getattr(self, "_tune", None)):
            pn, dock = getattr(page, "panel", None), getattr(page, "dock", None)
            if pn is None:
                continue
            try:
                if fw is not None and pn.isAncestorOf(fw):
                    return "on"
                if dock is not None and dock.is_open() and pn.isVisible():
                    if forward:
                        w = pn.nextInFocusChain()
                        while w is not pn and not (pn.isAncestorOf(w) and w.isVisible() and w.isEnabled()
                                                   and w.focusPolicy() & Qt.TabFocus):
                            w = w.nextInFocusChain()
                        if w is not pn:
                            w.setFocus(Qt.TabFocusReason)    # the drawer's first field
                    return "in"
            except RuntimeError:                         # a page being closed
                continue
        return ""

    def zoom_100(self):
        """View > Zoom 100 %: the view with the keyboard, else the first view of the page shown (the image of Inspect or
        Post, the graph), at 100 %."""
        def zoom(x) -> bool:                         # the image views (imageview, viewer) and the graph's canvas
            if hasattr(x, "set_zoom_percent"):
                x.set_zoom_percent(100.0)
                return True
            if hasattr(x, "zoom_to"):
                x.zoom_to(1.0)
                return True
            return False
        w = QApplication.focusWidget()
        while w is not None and w is not self:
            if zoom(w):
                return
            w = w.parentWidget()
        page = self.centralWidget()
        for x in page.findChildren(QWidget) if page is not None else ():
            if x.isVisible() and zoom(x):
                return

    def toggle_panels(self, key: str):
        """Tab (hidden), Shift+Tab (right_hidden), Ctrl+Space (max): a toggle, remembered for this size range."""
        if self.project is None:
            return
        cls = self.size_range or lay.LARGE
        lay.remember(cls, **{key: not lay.state(cls)[key]})
        self.apply_layout()

    def _side_chosen(self, side: str, st: str):
        """A panel pinned or folded by the user: his choice from now on, for this size range."""
        lay.remember(self.size_range or lay.LARGE, **{side: st})
        self.apply_layout()

    def _post_panel_chosen(self, side: str, st: str):
        lay.remember(self.size_range or lay.LARGE, **{f"post_{side}": st})
        self.apply_layout()

    def _show_sides(self):
        """The arrow of a hidden side: the panels come back (Tab pressed again)."""
        lay.remember(self.size_range or lay.LARGE, hidden=False, right_hidden=False)
        self.apply_layout()

    def reset_layout(self):
        lay.reset()
        self.apply_layout()
        view = getattr(self.post, "view", None) if self.post is not None else None
        if view is not None:                             # the widths too, at once (the night test pass: kept until
            view._fit_split()                            # the next docking)

    # ------------------------------------------------------------ Home
    def show_home(self, last=None):
        QTimer.singleShot(0, self.offer_recovery)
        if self.project is not None:
            self._leave_thumbnail()                  # Home shows the open project as Post last showed it
        if self.home is None:
            self.home = HomeView(self.worker, last=last)
            self.home.openProject.connect(self.open_project)
            self.home.newProject.connect(self.new_project)
            self.home.openImages.connect(lambda: self.open_images(new=True))     # its own project
            self.screens.insertWidget(0, self.home)
        else:
            self.home.rescan()
        self.screens.setCurrentWidget(self.home)
        self._unflash()
        self.setWindowTitle(f"{APP_NAME} · " + _("Home"))
        self.update_spec_note()

    def go_home(self):
        """File > Home: the project is left (closed, asked first when anything is unsaved); Cancel stays in it. A run in
        progress goes on: opening the project follows it again."""
        if self.project is None:
            self.show_home()
        else:
            self.close_project(go_home=True)

    def new_project(self):
        """The graph at once: the project has no name until its first Save or Run (``name_project``). The project open
        is left first (asked when anything is unsaved), before anything is made."""
        if self.project is not None and not self.close_project(go_home=False):
            return
        if not self.create_project(drafts.new_root().as_posix(), _("Untitled")) and self.project is None:
            self.show_home()

    def new_project_from_template(self, file) -> bool:
        """A template is a blank project: a new project that is its copy (its graph, no frames, no results). The
        project open is left first, as New project does."""
        if self.project is not None and not self.close_project(go_home=False):
            return False
        try:
            d = templatefiles.project_file(file)
            root = drafts.new_root()
            d["name"] = _("Untitled")
            d["created"] = datetime.now().isoformat(timespec="seconds")
            cache = prefs.get("cache_dir")
            d["scratch_dir"] = (Path(cache) / root.name).as_posix() if cache else ""
            root.mkdir(parents=True, exist_ok=True)
            write_json(root / project2.FILE, d, indent=2, default=None)
            project2.load(root)                              # read at once: a file that is not a project fails here
        except (OSError, ValueError, KeyError, project2.LegacyProject) as e:
            self.banner.say(_("The project cannot be created: {why}").format(why=e))
            if self.project is None:
                self.show_home()
            return False
        return self.open_project(root, created=True)

    def save_template(self):
        """File > Save as template: the graph of the open project, without frames, results or paths, in the user's
        folder, in a tab and under a name asked in one small dialog."""
        if self.project is None or self.s is None:
            return
        self._commit_typing()
        if not self.settle_drafts():
            return
        from .gallery import template_dialog
        got = template_dialog(self, "" if drafts.is_untitled(self.project.root) else self.project.name)
        if got is None:
            return
        name, tab = got
        try:
            f = templatefiles.save_user(self.s.template_file(), tab, name)
        except templatefiles.NameTaken as e:
            self.banner.say(_("The template “{name}” of this tab would be replaced: choose another name.")
                            .format(name=e.name))
            return
        except (OSError, ValueError) as e:
            self.banner.say(_("The template cannot be saved: {why}").format(why=e))
            return
        self.project.log('Template "{name}" saved', name=name)
        self.flash(_("Template “{name}” saved · {tab}").format(name=f.stem, tab=_(tab)))

    def open_other(self):
        """Open project…: the project open with edits not saved asks first (Save, Don't save, Cancel), as every way out
        of it does, before the file dialog (a beta tester was asked only after choosing); it is left only once another
        project is chosen."""
        from .home import choose_project
        discard = False
        if not self.settle_drafts():
            return
        if self.unsaved():
            answer = self.ask_save()
            if answer == "cancel":
                return
            if answer == "save":
                self.save()
                if self.unsaved():                       # not saved (named nowhere, or refused): nothing is left
                    return
            discard = answer == "discard"
        f = choose_project(self)
        if f:
            self.open_project(f, discard=discard)

    def create_project(self, root: str, name: str, target: str = "", details: dict | None = None) -> bool:
        """A new v2 project in ``root``, opened. Its calibrated frames go to <cache folder>/<project folder>.
        ``details``: the target's coordinates and the capture data New project gives (issue #38)."""
        try:
            d = details or {}
            p = project2.create(root, name, Target(name=target, ra=d.get("ra"), dec=d.get("dec"),
                                                   focal_mm=d.get("focal_mm"), pixel_um=d.get("pixel_um")))
            cache = prefs.get("cache_dir")
            if cache:
                p.scratch_dir = (Path(cache) / Path(root).name).as_posix()
            # issue #43: each session calibrated with its own frames (with one session, the same as before)
            p.stack_mode = "per_session"
            project2.save(p)
        except (OSError, ValueError, project2.LegacyProject) as e:
            self.banner.say(_("The project cannot be created: {why}").format(why=e))
            return False
        return self.open_project(root, created=True)

    # ------------------------------------------------------------ a project
    def _device(self) -> tuple[bool, str | None]:
        """(a GPU computes, the device asked) from Settings > Compute and the machine. Automatic is the GPU it picks
        (GUI exploration 6.8: its durations were the CPU's); None while the machine is not known yet."""
        dev = prefs.get("device") or "auto"
        if dev == "auto":
            dev = auto_device(self.machine) or "auto"
        if dev == "cpu" or (self.machine is not None and not self.machine.gpus):
            return False, "cpu"
        return True, (None if dev == "auto" else dev)

    def open_project(self, root, created: bool = False, recovered=None, rescued: bool = False,
                     discard: bool = False) -> bool:
        """``recovered``: the definition found after a crash, in place of the file; ``rescued``: it is the copy kept at
        the last save of a project whose graph cannot be read (``open_working_copy``); ``discard``: the open project's
        edits not saved were already answered "Don't save" (``open_other``)."""
        root = Path(root)
        if root.suffix.lower() == Path(project2.FILE).suffix and root.is_file():
            root = root.parent                           # the project's file itself given: its folder is the project
        if self.project is not None and root.as_posix().lower() == self.project.root.as_posix().lower():
            self.show_project()
            self.flash(_("“{name}” is already open").format(name=self.project.name))
            return True
        try:
            d = recovered if recovered is not None else project2.load(root)
        except project2.LegacyProject:
            self.offer_import(root)
            return False
        except project2.EarlierVersionProject:
            self.banner.say(_("This project was saved by an earlier version of FLOAT: convert it first."))
            return False
        except project2.NewerVersionProject:
            self.banner.say(_(project2.NewerVersionProject.MESSAGE))
            return False
        except project2.GraphUnreadable as e:
            self._graph_unreadable(root, e)
            return False
        except FileNotFoundError:
            # the folder's name, its path on hover: the strip is read on a screen shown to others (a tutorial's)
            self.banner.say(_("No project in this folder: {folder}").format(folder=root.name or root.as_posix()),
                            root.as_posix())
            return False                                  # still in the recents: its disk may only be unplugged
        except (OSError, ValueError, KeyError, TypeError):   # said plainly, never the raw error (7.5)
            self.banner.say(_("This project cannot be opened: its file is damaged, or it is not a project file of this "
                              "program."))
            return False
        if self.close_project(go_home=False, discard=discard) is False:      # unsaved edits kept: Cancel
            return False
        try:
            self.banner.hide()                           # an earlier attempt's warning ("No project in this folder")
        except RuntimeError:
            pass
        self.project = OpenProject(root, d)
        forget_state(root)                               # Home reads its state again once it is closed
        self.project.log("Project created" if created else "Project opened")
        if not drafts.is_untitled(root):
            prefs.add_recent(root.as_posix(), d.name, d.target.name or "")
        self._recovery_mine = False                      # a crash's copy is kept until the screen is built
        try:
            self.make_model()
            self.mode = 0
            self._last_step = None
            self.build_menus()
            self.build_project()
            self._recovery_mine = recovered is not None and not rescued
        except Exception as e:  # noqa: BLE001 - the night test pass: a project that failed to build stayed half open,
            import logging      # invisible, the next gestures acting on it; closed, said, the detail in the output
            logging.getLogger(__name__).exception("the project could not be shown")
            self.close_project(go_home=True, discard=True)
            self.banner.say(_("This project cannot be shown: {why}").format(why=plain_error(f"{type(e).__name__}: {e}")))
            return False
        self.run.attach()                            # a run that goes on (started before, or elsewhere): follow it
        self.run.before_run = lambda: self.settle_drafts() and self._named_for_run()
        if recovered is not None:
            self.s.edited()                              # it waits for Save, as before the crash
        if rescued:
            self.project.log("Opened from the copy kept at its last save: its graph could not be read")
            self.banner.say(_("Opened from the copy kept at its last save: its graph is drawn again from it. The project "
                              "file is left as it is until you save."))
        return True

    def _graph_unreadable(self, root: Path, e) -> None:
        """A project whose graph this version cannot compile (a later bug, a graph of a newer version): said in plain
        words, the technical detail in the output; the copy kept at its last save is offered when there is one."""
        import logging
        logging.getLogger(__name__).warning("the graph of %s cannot be compiled: %s", root.as_posix(), e.cause)
        why = plain_error(e.cause)
        if e.working is None:
            self.banner.say(_("This project cannot be opened: its graph cannot be read by this version ({why}).")
                            .format(why=why))
            return
        if e.working_current:
            text = _("The graph of this project cannot be read by this version ({why}). The copy kept at its last save "
                     "can be opened; nothing is written until you save.")
        else:
            text = _("The graph of this project cannot be read by this version ({why}). The copy kept at an earlier "
                     "save can be opened, without the later changes; nothing is written until you save.")
        self.banner.ask(text.format(why=why), (_("Open copy"), lambda: self.open_working_copy(root)),
                        (_("Cancel"), lambda: None))

    def open_working_copy(self, root) -> bool:
        """The project opened from the definition kept at its last save (core/project2.WORKING_FILE), converted to a graph
        as a project of the previous format; it waits for Save, the file left as it is until then."""
        root = Path(root)
        try:
            d = project2.load_working(root)
        except (OSError, ValueError, KeyError, TypeError):
            self.banner.say(_("This project cannot be opened: the copy kept at its last save cannot be read either."))
            return False
        return self.open_project(root, recovered=d, rescued=True)

    def make_model(self):
        """The model, the run controller and their signals, once per project."""
        from .model import ProjectModel
        from .services.run import RunController
        gpu, device = self._device()
        s = ProjectModel(self.project.definition, self.worker, history=self.project.history, gpu=gpu, device=device,
                         readonly=bool(getattr(self, "readonly", False)))      # a test harness may ask: never write
        self.s = s
        for sig in (s.pathsChanged, s.currentChanged, s.costChanged, s.sourcesChanged, s.readyChanged):
            sig.connect(self.request_refresh)
        s.dirtyChanged.connect(lambda _d: self._title())
        s.dirtyChanged.connect(self._saved_or_not)
        s.editMade.connect(self._recovery_timer.start)
        self.run = RunController(s, window=self, console=lambda: getattr(self, "logp", None))
        self.run.runningChanged.connect(lambda _on: self.request_refresh())
        # Inspect's Run to here greys while a run is in progress (issue #33)
        self.run.runningChanged.connect(lambda _on: getattr(self._tune, "request_refresh", lambda: None)())  # if made
        self.run.updated.connect(self._run_updated)
        self.run.finished.connect(self._run_finished)
        self.run.logRequested.connect(lambda: self.b_log.setChecked(True))
        self._run_widget = self.run.status_widget()
        sb = self.statusBar()                       # the run's progress and Stop, left of the Log toggle
        sb.removeWidget(self.b_log)
        sb.addPermanentWidget(self._run_widget)
        sb.addPermanentWidget(self.b_log)
        self.b_log.show()

    def render_worker(self):
        """Post's render worker: one per project, kept while it is open (its engines stay loaded)."""
        if self.render is None:
            from .services.render import RenderWorker, default_device_pref
            gpu, _device = self._device()
            self.render = RenderWorker(self.s.p, device=default_device_pref() if gpu else "cpu")
        return self.render

    def _leave_thumbnail(self, saving: bool = False):
        """The composition Post last showed becomes the project's picture on Home (``cache/thumb.jpg``, written by the
        worker), when it is the project as saved: never a composition with changes not saved (the testers' pass 2: Home
        showed a version the user chose not to save). ``saving``: the changes are being saved now."""
        holder = self._post_holder
        page = holder.page if holder is not None else None
        view = getattr(page, "view", None)
        src = getattr(view, "src", None)
        img = getattr(src, "img1", None)
        if img is None or self.s is None or self.s.readonly or self.project is None:
            return
        if not saving and self.unsaved():
            return
        crop = getattr(view, "crop", None)              # the picture as Post shows it: its crop applied (the report and
        crop = tuple(crop) if crop else None            # Home showed the whole canvas)
        if self._thumb_of == (id(img), crop):
            return                                   # written already
        self._thumb_of = (id(img), crop)
        size = src.size() if hasattr(src, "size") else None
        from .home import THUMB
        self.worker.submit(f"thumb:{self.project.root}", _write_thumb, self.project.root / THUMB,
                           cropped_half(img, crop, size).copy())

    def show_project(self):
        if self.proj_screen is not None:
            self.screens.setCurrentWidget(self.proj_screen)
            self.refresh()

    def settle_drafts(self, gradient_only: bool = False) -> bool:
        """A block holding a draft is left (another page, Home, Close, Run, Save): its question first (Apply, Try
        variant, Discard, Stay; blockdraft.settle). False when the user stays. ``gradient_only``: only the Gradient
        view's draft (the panels show theirs on the Graph and in Inspect alike)."""
        if self.project is None or self.s is None:
            return True
        from .blockdraft import settle
        self._commit_typing()                            # what is typed goes to the draft first
        if not settle(self._grad_editor(), self) or not all(settle(ed, self) for ed in self._family_editors()):
            return False
        if gradient_only:
            return True
        pn = None
        for holder in (self.graph, self._tune):
            pn = getattr(holder, "panel", None) if holder is not None else None
            if pn is not None:
                break
        return settle(pn, self)

    def unsaved(self) -> bool:
        """THE question every way out of the project asks first: is anything not saved? What is being typed, Post's
        last edit (a slider, a filter, a version) are taken into the definition first; then every kind of edit (the
        graph, the table, a block's settings, a combination, Post, the project's form) is the model's one mark."""
        if self.project is None or self.s is None:
            return False
        self._commit_typing()
        self._flush_post()
        return bool(self.s.dirty)

    def ask_save(self) -> str:
        """The project has edits not saved: "save", "discard" or "cancel", as the user answers. The window may be drawn
        without a screen (a usability session answers the box as a user would): it is asked all the same. Only an
        unattended run (the test suite) gives its answer beforehand, in ``SAVE_ANSWER_ENV``."""
        preset = os.environ.get(SAVE_ANSWER_ENV, "")
        if preset in ("save", "discard", "cancel"):
            return preset
        # the words of its case (the hand pass: an "Untitled" project never saved, nothing computed, was told of "the
        # last save" and of "computed results"): a project never saved leaves nothing behind (drafts.discard)
        name = self.project.name
        if drafts.is_untitled(self.project.root):
            computed = any(self.s.state(q, st) in ("done", "stale") for q in self.s.paths for st in self.s.all_stages(q))
            box = QMessageBox(QMessageBox.Warning, _("Project not saved"), _('Save "{name}"?').format(name=name)
                              if computed else _('Close "{name}" without saving?').format(name=name), parent=self)
            box.setInformativeText(_("This project was never saved: without saving, its workflows and its computed "
                                     "results are not kept.") if computed else
                                   _("This project was never saved: without saving, its workflows are not kept."))
        else:
            box = QMessageBox(QMessageBox.Warning, _("Unsaved changes"),
                              _('Save the changes made to "{name}"?').format(name=name), parent=self)
            box.setInformativeText(_("Without saving, the changes since the last save are lost (the computed results "
                                     "stay)."))
        b_save = box.addButton(_("Save"), QMessageBox.AcceptRole)
        b_drop = box.addButton(_("Don't save"), QMessageBox.DestructiveRole)
        box.addButton(_("Cancel"), QMessageBox.RejectRole)
        box.setDefaultButton(b_save)
        box.exec()
        return "save" if box.clickedButton() is b_save else "discard" if box.clickedButton() is b_drop else "cancel"

    def close_project(self, go_home=True, discard=False) -> bool:
        """Close the project, asking first when it has edits not saved (a run in progress goes on: opening the
        project follows it again). False when the user cancels. ``discard``: closed without its edits, no question
        (Save As wrote them elsewhere)."""
        save = not discard
        if self.project is not None and not discard:
            if not self.settle_drafts():
                return False
            if self.unsaved():
                answer = self.ask_save()
                if answer == "cancel":
                    return False
                save = answer == "save"
                if save and drafts.is_untitled(self.project.root) and not self.name_project():
                    return False
                if save and self.s.changed_on_disk():  # another window's work is not replaced: closing waits
                    self.banner.say(_("Another window of the program saved this project since it was opened here: "
                                      "nothing is replaced. Save as… keeps this window's work in another folder."))
                    return False
        if self.project is not None and save and self.s is not None:
            try:                                         # written before anything is let go: a failure keeps it open
                self.s.flush()
            except Exception as e:  # noqa: BLE001 - a full disk, a locked file: said, nothing closed
                self.banner.say(_("The project cannot be saved: {why}").format(
                    why=plain_error(f"{type(e).__name__}: {e}")))
                return False
        if self.project is not None:
            self._recovery_timer.stop()
            if self.run is not None:
                self.run.close()
                if self._run_widget is not None:
                    self.statusBar().removeWidget(self._run_widget)
                    self._run_widget.deleteLater()
                    self._run_widget = None
                self.run.deleteLater()
                self.run = None
            self._leave_thumbnail(saving=save)
            self._flush_post()
            if self.s is not None:
                from .services.inspect import _services
                # taken out: the service holds its model, so the weak key never let either go (GUI exploration 4: a
                # project closed stayed in memory with its workers and image cache, ≈ 10 MB a reopening)
                sv = _services.pop(self.s, None)
                self.s.close(save)
                if sv is not None:
                    sv.stop()
            if self.render is not None:
                self.render.stop()
                self.render = None
            if self._recovery_mine:
                drafts.clear_recovery(self.project.root)
            drafts.discard(self.project.root)            # a project without a name: nothing left behind
            forget_state(self.project.root)              # nor a state Home was still reading as it opened
            self.project = None
            self.s = None
            self._unflash()                              # its word (an Undo's) is never said in the next one (#149)
            if self.proj_screen is not None:
                self.screens.removeWidget(self.proj_screen)
                self.proj_screen.deleteLater()
                self.proj_screen = None
            self.report = self.graph = self.tune = self.frames = self.browser = self.steps = self.post_holder = None   # (steps held
            self.build_menus()                                                       # the closed model, GUI expl. 4)
            self._inspect_holder = None
        if go_home:
            self.show_home()
        return True

    def build_project(self):
        """The project screen, built again for a new project or a change of language."""
        old = self.proj_screen
        if old is not None:
            self.screens.removeWidget(old)
            old.deleteLater()
        screen = QWidget()
        screen.setObjectName("root")
        sv = QVBoxLayout(screen)
        sv.setContentsMargins(0, 0, 0, 0)
        sv.setSpacing(0)
        bar = QFrame()
        bar.setObjectName("panel")
        bar.setStyleSheet("QFrame#panel { border-bottom: 1px solid #2a2f38; }")
        h = QHBoxLayout(bar)
        h.setContentsMargins(12, 0, 12, 0)
        self.title = QLabel()
        self.title.setStyleSheet("font-size: 11pt;")
        self.title.setFixedWidth(TITLE_W)             # the tabs keep their place: a long name is cut, whole in the tooltip
        h.addWidget(self.title)
        h.addSpacing(30)
        self.mode_btns = []
        g = QButtonGroup(screen)
        for i, name in enumerate((_("Graph"), _("Inspect"), _("Post"), _("Report"))):
            b = QPushButton(name)
            b.setObjectName("seg")
            b.setCheckable(True)
            # no keyboard focus: an exclusive group's buttons take the arrow keys and click their neighbour (the
            # tester: a Right arrow on a slider whose panel was built again went to the Report tab); Ctrl+1 to 4
            b.setFocusPolicy(Qt.NoFocus)
            b.clicked.connect(lambda _x=False, k=i: self.set_mode(k))
            g.addButton(b)
            h.addWidget(b)
            self.mode_btns.append(b)
        h.addStretch(1)
        self.device_name = QLabel(_("GPU"))           # the list's name, the same word in both languages
        self.device_name.setToolTip(_("Where the run computes"))
        h.addWidget(self.device_name)
        self.device_cb = QComboBox()                  # where the run computes: a GPU of the machine, or the CPU
        self.device_cb.setToolTip(_("Where the run computes"))
        self.device_cb.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.device_cb.activated.connect(lambda _i: self.set_device(self.device_cb.currentData()))
        h.addWidget(self.device_cb)
        h.addSpacing(6)
        self.bt_run = set_icon(QPushButton(_("Run")), "run", 16, "on_accent")
        self.bt_run.setObjectName("primary")
        self.bt_run.clicked.connect(self.launch)
        h.addWidget(self.bt_run)
        bar.setFixedHeight(46)
        self.proj_bar = bar
        sv.addWidget(bar)
        self.modes = QStackedWidget()
        sv.addWidget(self.modes, 1)
        self.logp = LogPanel(self.project)
        self.logp.setVisible(self.b_log.isChecked())
        sv.addWidget(self.logp)
        # the modes: Graph, and Inspect (which holds Frames and Post), made the first time it is shown or reached
        self.modes.addWidget(self.graph_page())
        self.tune = self.frames = self.browser = self.post_holder = None     # a rebuilt screen's: made again
        self._inspect_holder = PageHolder(self._make_inspect)
        self.modes.addWidget(self._inspect_holder)
        self.modes.addWidget(self.report_page())
        self.proj_screen = screen
        self.screens.addWidget(screen)
        self.screens.setCurrentWidget(screen)
        if self.run is not None:
            self.run.retranslate()                   # the console of the last run, in the new Log panel
        self.set_mode(self.mode)
        self.apply_layout()

    def report_page(self) -> QWidget:
        """Report: the measures of a workflow, read-only (issue #81)."""
        from .report import ReportPage
        self.report = ReportPage(self.s, self.steps)
        self.report.said.connect(self.flash)
        return self.report

    def graph_page(self) -> QWidget:
        """Graph: the toolbar of optional blocks, the GraphView and the block Panel."""
        from .graphview.page import GraphPage
        from .steps import Steps
        self.steps = Steps(self.s)
        page = GraphPage(self.s, self.steps)
        page.openBlock.connect(lambda: self.set_mode(2 if self.s.sel_step == "final" else 1))
        page.openPost.connect(lambda: self.set_mode(2))
        page.openLayer.connect(self.open_layer)
        page.templateProject.connect(lambda f: QTimer.singleShot(0, lambda: self.new_project_from_template(f)))
        page.addSession.connect(self.add_session)
        page.variantMade.connect(self._variant_made)
        page.changed.connect(self.request_refresh)
        page.sideChosen.connect(self._side_chosen)
        page.view_action.connect(self._page_action)
        page.sidesShown.connect(self._show_sides)
        # one Undo for the window: the page's keys, its notices' Undo links and Edit > Undo all go to the window's (the
        # page's own Ctrl+Z beside the menu's was an ambiguous key: with the focus in the page, neither ran)
        page.bridge.history = (self.undo, self.redo)
        self._graph_bridge = page.bridge
        from PySide6.QtGui import QShortcut
        mine = {QKeySequence(k) for k in ("Ctrl+Z", "Ctrl+Y", "Ctrl+Shift+Z")}
        for sc in page.findChildren(QShortcut):
            if sc.key() in mine:
                sc.setEnabled(False)
        self.graph = page
        if self.run is not None:
            self.run.watch_graph(page.graph)
        return page

    def _make_inspect(self) -> QWidget:
        page = self.inspect_page()
        self._layout_inspect()                       # the window's layout, applied before Inspect was made
        return page

    def _inspect(self):
        """Inspect made now if it was not yet (what reaches for its views: a test, Add session, Post)."""
        if self._inspect_holder is not None and self.project is not None:
            self._inspect_holder.ensure()

    # Inspect's views, made with it (``inspect_page``): None while no project is open
    @property
    def tune(self):
        self._inspect()
        return self._tune

    @tune.setter
    def tune(self, v):
        self._tune = v

    @property
    def frames(self):
        self._inspect()
        return self._frames

    @frames.setter
    def frames(self, v):
        self._frames = v

    @property
    def browser(self):
        self._inspect()
        return self._browser

    @browser.setter
    def browser(self, v):
        self._browser = v

    @property
    def post_holder(self):
        self._inspect()
        return self._post_holder

    @post_holder.setter
    def post_holder(self, v):
        self._post_holder = v

    def inspect_page(self) -> QWidget:
        """Inspect: TuneView, with Frames (FramesView and its browser) and the Post page."""
        from .frames import FramesView
        from .sources import SourcesView
        from .tune import TuneView
        s = self.s
        self.browser = SourcesView(s)
        self.browser.toast.connect(self.flash)
        self.browser.refused.connect(self._drop_refused)
        self.frames = FramesView(s, self.browser)
        self.post_holder = PageHolder(self.post_page)
        tune = TuneView(s, self.steps, self.frames, self.post_holder)
        tune.back.connect(lambda: self.set_mode(0))
        tune.pick.connect(self._strip_pick)
        tune.workflow.connect(lambda _i: self.request_refresh())
        tune.runHere.connect(self.run_to_here)
        tune.openPost.connect(lambda: self.set_mode(2))
        tune.removeTool.connect(self._remove_tool)
        tune.toasted.connect(self.flash)
        if getattr(tune, "grad_editor", None) is not None:   # the draft's own steps: Edit › Undo / Redo follow them
            tune.grad_editor.historyChanged.connect(self._update_actions)
        for ed in (tune.family_editors() if hasattr(tune, "family_editors") else []):   # the family's drafts: the same
            ed.historyChanged.connect(self._update_actions)
        tune.sideChosen.connect(lambda st: self._side_chosen("right", st))
        tune.sidesShown.connect(self._show_sides)
        tune.can_post = self.browser.can_post = lambda: True    # Post takes Inspect's images as layers
        # the Project block chosen in the graph (a click, its double-click, Enter): its form (issue #89)
        tune.project_open = lambda: self.graph is not None and self.graph.project_open()
        tune.sendToPost.connect(self._send_to_post)
        self.browser.sendToPost.connect(self._send_to_post)
        self.frames.imported.connect(self.request_refresh)
        self.browser.goChain.connect(lambda k: self.select(step=k) if s.path is not None else None)
        self.tune = tune
        return tune

    def _drop_refused(self, text: str):
        """Files dropped off the places of Inspect: said in the strip until it is closed or files are added ("": the
        strip goes if it still says that, never another word it holds)."""
        if text:
            self.banner.say(text)
            self._refusal = text
        elif self.banner.isVisible() and self.banner.text.text() == getattr(self, "_refusal", None):
            self.banner.hide()

    def post_page(self) -> QWidget:
        """Post: PostPage3, on the project's render worker (made the first time Post is shown)."""
        from .post3 import PostPage3
        from .services.inspect import resolve_key
        page = PostPage3(self.s, worker=self.render_worker())
        page.set_image_resolver(lambda key, p=self.s.p: resolve_key(p, key))   # the layers Inspect sent, reopened
        page.goWorkflow.connect(lambda: self.set_mode(0))
        page.openImages.connect(self.open_images)
        page.runAll.connect(self.launch)
        page.view.openImages.connect(self.open_images)
        # nothing is computed without the user's Run: Post's own Run (its bar over outdated results) runs; what Post asks
        # by itself (an image's kind changed) is marked to compute and said, with a Run link (the testers: changing the
        # kind started a run)
        page.view.stale_run.clicked.disconnect()
        page.view.stale_run.clicked.connect(lambda _c=False: self.launch())
        page.view.runAsked.connect(self._post_to_compute)
        page.view.goResults.connect(self._go_results)
        page.view.recomputeAsked.connect(lambda blocks: self.run.recompute_blocks(blocks) if self.run is not None else None)
        page.view.card_source = self.report              # the night card, for its Export
        page.view.undoChanged.connect(self._update_actions)   # Edit > Undo / Redo follow each step (a crop too)
        page.view.undoChanged.connect(self._post_seen)        # its steps stamped as they come (journal.py)
        for b in (page.view.b_undo, page.view.b_redo):        # (its own arrows: read after they acted)
            b.clicked.connect(self._post_seen)
        page.view.toasted.connect(self.flash)            # what a change of Post did beyond Post (a branch removed)
        page.view.tipped.connect(lambda t, w, v=page.view: self.flash(t, (w, v.tip_off)))   # a tip, its never again
        page.view.refining.connect(lambda on: self.refine_note.setText(_("Refining…") if on else ""))
        page.view.goProcessing.connect(lambda pid, k: (self.select(index=self.s.index_of(pid), step=k),
                                                       self.set_mode(1)))
        page.view.panelChosen.connect(self._post_panel_chosen)
        page.view.dock.arrow.clicked.connect(self._show_sides)
        page.view.ldock.arrow.clicked.connect(self._show_sides)
        QTimer.singleShot(0, self._layout_post)
        QTimer.singleShot(0, self._update_actions)       # Post is shown now: Undo / Redo are its own
        return page

    @property
    def post(self):
        """The Post page, made now if it was not yet."""
        return self.post_holder.ensure() if self.post_holder is not None else None

    def _flush_post(self):
        """Post's last edit into the project's definition in memory (it goes there just after an edit, when the event
        loop comes back: a close or a rebuild may come first). Nothing is written: Save does."""
        page = self._post_holder.page if self._post_holder is not None else None
        view = getattr(page, "view", None)
        if view is not None and hasattr(view, "flush"):
            try:
                view.flush()
            except RuntimeError:                     # gone with the window
                pass

    def _post_to_compute(self):
        """Post asked for a computation by itself (an image's kind changed): its change is in the definition, so what it
        changes is to compute (Outdated or not computed, on the graph and in Post); the status line says so, with a
        Run link. Only the user's Run computes it."""
        self.flash(_("Image kind changed: to compute at the next run"), (_("Run"), self.launch))

    def _send_to_post(self, name: str, source, key):
        """Send to Post of a viewer of Inspect: the image becomes a layer of Post, which is shown."""
        self.post.add_image_layer(name, source, key)
        self.set_mode(2)

    def open_layer(self, lid: int):
        """Post, with this layer selected (a Stars and background block's Open in Post)."""
        self.set_mode(2)
        if self.post is not None:
            self.post.view.select_layer(lid)

    def _post_shown(self) -> bool:
        return self.s is not None and self.mode == 2 and self._post_holder is not None and \
            self._post_holder.page is not None

    def select(self, index=None, step=None):
        """Select a workflow and a block (the scope follows the block, as a click on the graph does); a block holding a
        draft asks first."""
        s = self.s
        if s is not None and ((step is not None and step != s.sel_step) or (index is not None and index != s.current))                 and not self.settle_drafts():
            return
        if self.graph is not None:
            self.graph.select(index, step)
        else:
            self.s.select(index, step)

    def set_mode(self, i: int):
        """0 Graph, 1 Inspect the chosen block, 2 Post (Inspect of the Post block)."""
        s = self.s
        if self.project is None:
            return
        if self.screens.currentWidget() is not self.proj_screen:
            self.screens.setCurrentWidget(self.proj_screen)
        was_post = self.mode == 2 and s is not None and s.sel_step == "final"
        was = self.mode
        if i != self.mode and 0 <= self.mode < len(self.mode_btns):
            # the tab clicked is lit by its group at once: the page shown keeps its tab while a block's draft asks
            # (the tester: Post underlined, Inspect on screen with its question), the other one only once it is left
            self.mode_btns[self.mode].setChecked(True)
        # Inspect's block page left for the Graph asks too: the page is the block's, a setting not applied is asked
        # when it is left (only the Gradient view's draft is asked going to Inspect: its panel is the same there)
        if i != self.mode and not self.settle_drafts(gradient_only=i in (0, 1) and not (was == 1 and i == 0)):
            return                                       # a block's draft: Stay
        if s is not None:
            if i == 2:
                if s.sel_step not in ("final", "composition"):
                    self._last_step = s.sel_step
                s.scope = None
                s.pending_change = None
                if s.sel_step != "final":
                    s.select(step="final")
            elif i == 1 and s.sel_step == "final":
                self.select(step=self._last_step or ("post" if s.path is not None else "sources"))
        if i == 1 and was != 1 and self.frames is not None:
            self.frames.open_on_load()                   # a session's frames open on Load (#186)
        self.mode = i
        self.modes.setCurrentIndex(0 if i == 0 else 2 if i == 3 else 1)
        self.mode_btns[i].setChecked(True)
        if i == 3:
            self.report.refresh()
        if i == 2 and not was_post and self._post_holder is not None and self._post_holder.page is not None:
            self._post_holder.page.refresh()
        elif was_post and i != 2 and self._post_holder is not None and self._post_holder.page is not None:
            self._post_holder.page.leave()     # Post's engines and caches go only when memory is short
        if i == 0 and was != 0 and self.graph is not None and getattr(self.graph, "graph", None) is not None:
            self.graph.graph.rebuild()             # the arrows of the images sent to Post meanwhile (from another mode:
            #                                        the graph shown already follows every change made on it)
        self.refresh()

    def _strip_pick(self, k: str):
        if k == "final":
            self.set_mode(2)
        else:
            self.request_refresh()

    def _go_results(self, pid: int):
        """'Show workflow →' of a layer: Inspect on that workflow's Output."""
        self._last_step = "post"
        self.select(index=self.s.index_of(pid), step="post")
        self.set_mode(1)

    def _page_action(self, op: str, ident):
        """What a block's menu or panel asks of the window: "recompute", Recompute of a block whose
        result is of an earlier version of its method. The run's window opens on the plan: what is computed again and
        how long, before anything runs."""
        if op != "recompute" or self.s is None or self.run is None:
            return
        try:
            node = self.s.block_map.node(ident)
        except Exception:  # noqa: BLE001 - a graph that cannot be read now: nothing to plan
            node = None
        if node is None or not node.paths:
            return
        self.run.recompute(node.paths, node.ref)

    def _variant_made(self, pid: int, orig: int):
        """A variant opens in Inspect compared with its original."""
        if self.tune is not None:
            self.tune.cmp_pid = orig

    def _remove_tool(self):
        if self.graph is not None:
            self.graph.remove_tool(self.graph.current_node(), None)

    # ------------------------------------------------------------ refresh
    def _title(self):
        """The window's title: the project's name, a star when it has edits not saved (issue #1)."""
        if self.project is not None:
            star = " *" if self.s is not None and self.s.dirty else ""
            self.setWindowTitle(f"{APP_NAME} · {self.project.name}{star}")

    def project_name(self) -> str:
        """The project's name (bold) and its target in the title's place, cut with "…" to fit it: the tabs after the
        title never move with the length of a name. Its tooltip: the whole text when it is cut, and the project's
        folder (the owner did not know where his project was saved), as the reference apps show a document's path on
        its name."""
        pr = self.project
        self.title.ensurePolished()                  # its style sheet's size
        font = self.title.font()
        bold = QFont(font)
        bold.setBold(True)
        room = TITLE_W - 4
        name = QFontMetrics(bold).elidedText(pr.name, Qt.ElideRight, room)
        out = "<b>" + html.escape(name) + "</b>"
        sep = "  ·  "
        left = room - QFontMetrics(bold).horizontalAdvance(name) - QFontMetrics(font).horizontalAdvance(sep)
        if pr.target and left > 40:
            out += sep + html.escape(QFontMetrics(font).elidedText(pr.target, Qt.ElideRight, left))
        whole = pr.name + (sep + pr.target if pr.target else "")
        where = (_("Not saved yet") if drafts.is_untitled(pr.root)
                 else _("Folder: {path}").format(path=os.path.normpath(str(pr.root))))
        self.title.setToolTip("\n".join(t for t in (whole if QFontMetrics(bold).horizontalAdvance(whole) > room
                                                    else "", where) if t))
        return out

    def request_refresh(self, *_a):
        if not self._pending:
            self._pending = True
            QTimer.singleShot(0, self.refresh)

    def refresh(self):
        self._pending = False
        pr = self.project
        if pr is None or self.proj_screen is None:
            return
        s = self.s
        self.title.setText(self.project_name())
        self._title()
        self.update_device_combo()
        btn = self.mode if self.mode in (0, 3) else (2 if s is not None and s.sel_step == "final" else 1)
        if self.mode != btn:
            self.mode = btn
        self.mode_btns[btn].setChecked(True)
        self.update_run_button()
        if self.logp.isVisible():
            self.logp.refresh()
        self.update_spec_note()
        self._update_actions()

    def update_device_combo(self):
        """The combo left of Run: the machine's GPUs and the CPU, the one the run computes on chosen (Automatic: the
        GPU it picks); orange on the CPU; not while a run goes (it keeps the device it started on)."""
        cb = self.device_cb
        dev = prefs.get("device") or "auto"
        m = self.machine
        items = device_items(m, dev)                   # the same list as Settings > Compute (GUI exploration 6.9)
        cb.blockSignals(True)
        if [(cb.itemText(i), cb.itemData(i)) for i in range(cb.count())] != [(t, d) for t, d, _tip in items]:
            cb.clear()
            for t, d, tip in items:
                cb.addItem(t, d)
                cb.setItemData(cb.count() - 1, tip, Qt.ToolTipRole)
        _text, gpu = machine_text(m, dev)
        cb.setCurrentIndex(max(cb.findData(dev), 0))
        cb.blockSignals(False)
        cb.setStyleSheet("" if gpu else f"QComboBox {{ color: {WARN}; }}")

    def update_run_button(self):
        """The Run button (Run · the time of Run all) and the status line (workflows, what is left to run)."""
        s = self.s
        frames = bool(s is not None and s.has_data())          # lights, or an Image's file
        running = self.run is not None and self.run.running
        n = len(s.paths) if s is not None else 0
        cost = s.cost() if s is not None and s.ready and s.paths else None
        todo = cost is not None and cost.jobs > 0
        empty = s is not None and bool(s.paths) and all(no_block(w) for w in s.p.workflows)
        self.device_cb.setEnabled(not running)
        self.device_cb.setToolTip(_("A run computes on the device it started on") if running else
                                  _("Where the run computes"))
        if running:
            self.bt_run.setText(_("Running · {pct} %").format(pct=int(round(100 * self.run.progress()))))
            self.bt_run.setEnabled(True)
            self.bt_run.setToolTip(_("Show the run"))
        else:
            why = self.run_refusal(cost)
            # no duration on a refused Run (round 2: "≈ 3 h 03" with the lights' folder gone, "≈ 10 min" on a fusion
            # that cannot run)
            self.bt_run.setText(_("Run") + (f"  ·  {duration_text(cost.seconds, cost.measured)}"
                                            if todo and frames and not empty and not why else ""))
            self.bt_run.setEnabled(todo and not why)
            self.bt_run.setToolTip(why)                       # a greyed Run says why (6.7, #15)
        self.a_run.setEnabled(frames and not empty and (todo or running))
        self.a_run.setToolTip(_("Run every workflow, up to the review pauses") if self.a_run.isEnabled() else
                              self.run_refusal(cost) or _("All up to date"))       # greyed: why (round 2)
        from .graphnode import earlier_blocks
        earlier = earlier_blocks(s) if s is not None and s.ready and n else 0
        if not n:
            line = _("No workflow yet") if s is not None and s.ready else ""
        else:
            line = plural(n, "{n} workflow", "{n} workflows")
            if s.error:
                line += "  ·  " + _("cannot be read")
            elif not s.ready:
                line += "  ·  " + _("reading the project…")
            elif not frames:                              # no estimate without frames (issue #47)
                line += "  ·  " + (_("Image: choose its file") if images_only(s) else
                                   _("nothing to compute: add lights or image"))
            elif empty:                                   # never "all up to date" with nothing placed (6.5, #13)
                # its Image or Session is a block on screen: what is missing is a block after it (round 3)
                line += "  ·  " + (_("nothing after Session: place a block") if not any(
                                       q.source is not None for q in s.paths) else
                                   _("nothing after the sources: place a block"))
            elif running:                                 # the run says its own time left (issue #67)
                pass
            elif todo and self.run_refusal(cost):         # refused: said with its reason, never a time to run
                line += "  ·  " + self.run_refusal(cost)  # (round 2; report shots: the reason only in a tooltip)
            elif todo:
                line += "  ·  " + _("to run: {t}").format(t=duration_text(cost.seconds, cost.measured))
                if self.waiting_text():
                    line += "  ·  " + self.waiting_text()
            elif cost is not None and self.waiting_text():
                # a block waits for an input (a combination with a port to wire): never "all up to date" (the
                # reviewer's test: the block said "Waiting: S II to wire", the status line "all up to date")
                line += "  ·  " + self.waiting_text()
            elif cost is not None:
                # "all up to date" only over results computed: never with nothing computed (a combination waiting for
                # its inputs, sessions without blocks: a beta tester), and the workflows with frames and no block said
                if not any(s.state(v, st) == "done" for v in s.paths for st in s.all_stages(v)):
                    line += "  ·  " + _("nothing computed yet: place blocks, or wire the inputs")
                else:
                    if not earlier:                       # a result of an earlier version is not "up to date"
                        line += "  ·  " + _("all up to date")
                    idle = [w.name for w in s.p.workflows if no_block(w) and w.source is None
                            and any(x.lights for x in s.p.sessions_of(w.id))]
                    if idle:
                        line += "  ·  " + plural(len(idle), "{names}: no block yet", "{names}: no block yet",
                                                 names=", ".join(quoted(x) for x in idle))
        if earlier and not running:                       # counted beside the rest (the graph shows them amber)
            line += "  ·  " + plural(earlier, "{n} block in an earlier version", "{n} blocks in an earlier version")
        self._line = line
        self.status.setText(self._flash_html or self._flash or line)    # a word's link stays while it is said

    def run_refusal(self, cost=None) -> str:
        """Why Run cannot run now, translated ('' when it can): one place for the Run button's tooltip (GUI exploration
        6.5, 6.7, #13, #15). The fusions that cannot run (the model's ``run_problems``, when it has it) are said
        too."""
        s = self.s
        if s is None or not s.ready:
            return ""
        if not s.paths:
            return _("No workflow: place a block")
        if not s.has_data():
            return _("Image: choose its file") if images_only(s) else _("Nothing to compute: add lights or image")
        if all(no_block(w) for w in s.p.workflows):
            return _("No block: place one")
        problems = getattr(s, "run_problems", lambda: [])()
        if problems:
            from .runs import refusal_text
            return refusal_text(problems)
        if cost is not None and not cost.jobs:
            return self.waiting_text() or _("All up to date")
        return ""

    def waiting_text(self) -> str:
        """"1 block waits for an input" when blocks wait (a combination with an input to wire: the graph's
        ``waits``), "" when none does."""
        s = self.s
        try:
            n = sum(1 for nd in s.block_map.nodes if getattr(nd, "waits", ""))
        except Exception:  # noqa: BLE001 - no map of the blocks now: nothing said
            return ""
        return plural(n, "{n} block waits for an input", "{n} blocks wait for an input") if n else ""

    def _run_updated(self):
        if self.run is not None and self.run.running and self.proj_screen is not None:
            self.update_run_button()

    def _run_finished(self, status: str, text: str):
        self.flash(text)
        if self.render is not None:
            self.render.refresh()
        self.request_refresh()

    def update_spec_note(self):
        self.spec_note.setText(_("Spec mode · ◇ not in the engine yet") + "   " if prefs.spec() else "")
        self.spec_note.setStyleSheet(f"color: {NEW};")

    def _worker_done(self, channel, _n, result):
        if channel == "machine":
            self.machine = result
            if self.s is not None:
                self.s.set_machine(*self._device())
            self.refresh()
            self.test_card()
        elif channel == "cache.usage":
            self._confirm_clear(result)
        elif channel == "cache.clear":
            freed, n = result
            self.flash(plural(n, "{size} freed in {n} project", "{size} freed in {n} projects",
                              size=_gb_text(freed)))

    def _worker_failed(self, channel, _n, text):
        if channel.startswith("cache."):
            why = plain_error(text)
            self.banner.say(_("The cache cannot be cleared: {why}").format(why=why))
            # the details the sentence points to: in the Log, Home's too (no project open)
            self.log_event("The cache cannot be cleared: {why}", detail=text, why=why)

    # ------------------------------------------------------------ files
    def save(self):
        """Save: the edits written into the project (nothing is written before, issue #1), a field still being typed
        in included (its focus taken away: it applies what it holds, as Enter would)."""
        self._commit_typing()
        if not self.settle_drafts():
            return
        self._flush_post()
        if self.project is not None and drafts.is_untitled(self.project.root):
            self.name_project()
            return
        try:
            saved = self.s is None or self.s.flush()
        except (OSError, ValueError) as e:               # a full disk, a locked file: said, the edits wait
            self.banner.say(_("The project cannot be saved: {why}").format(why=plain_error(f"{type(e).__name__}: {e}")))
            return
        if not saved:
            self.banner.say(_("Another window of the program saved this project since it was opened here: nothing is "
                              "replaced. Save as… keeps this window's work in another folder."))
            return
        self._said_saved()

    def _said_saved(self):
        """A save said: "Project saved", or the notice of a save that could not write the graph (graphmodel.flush)."""
        note = getattr(self.s, "save_note", "") if self.s is not None else ""
        if note:
            self.banner.say(note)
        else:
            self.flash(_("Project saved"))
        self._leave_thumbnail()                          # the project as saved: Home's picture

    def _suggested_name(self) -> str:
        """The name a project without one is proposed: the name typed in its form (issue #89), else its target the
        user gave, else none (the field empty and focused): never a name taken from a folder or a file ("lights", the
        folder of its frames, was proposed: nothing is deduced from names)."""
        s = self.s
        if s.name and s.name not in ("Untitled", _("Untitled")):
            return s.name
        if s.target_state().name:
            return s.target_state().name
        return ""

    def name_project(self) -> bool:
        """A project without a name is given its name and folder, once: at its first Save or Run (its results will be
        written there, and Save as moves them). False when cancelled."""
        got = ask_project_name(self, self._suggested_name())
        if got is None:
            return False
        root, name = got
        p, old = self.project.definition, self.project.root
        if self.s.path is not None:
            p.current = self.s.path.pid
        # the graph as it is now, its entries as the named folder finds them, written with the definition: the
        # definition alone made absolute was written without the graph it carried (that of the opening)
        q = self.s.copy_for(root)
        mine = {s.id: s for s in q.sessions}
        for ses in p.sessions:
            for kind in project2.KINDS:
                setattr(ses, kind, list(getattr(mine[ses.id], kind)) if ses.id in mine else
                        [p.abspath(x) for x in getattr(ses, kind)])
        p.graph = q.graph
        p.name = name
        cache = prefs.get("cache_dir")
        p.scratch_dir = (Path(cache) / root.name).as_posix() if cache else ""
        try:
            project2.save(p, root)
        except (OSError, ValueError, project2.LegacyProject) as e:
            self.banner.say(_("The project cannot be saved: {why}").format(why=e))
            return False
        self.project.root = root
        self.s.relocated(root)
        self.s.flush()
        drafts.clear_recovery(old)
        drafts.discard(old)
        prefs.add_recent(root.as_posix(), name, p.target.name or "")
        if hasattr(self.s, "named"):
            self.s.named(name)                           # no Undo gives the saved project back its "Untitled"
        self.title.setText(self.project_name())
        self._title()
        if self.graph is not None:
            self.graph.rebuild()                         # the Project block reads the name: it kept "Untitled" on the graph
        self._said_saved()
        return True

    def open_images(self, new: bool = False):
        """Images as layers of Post, one Image workflow each (the graph follows), computed by the user's Run: nothing is
        ever computed without it (the testers' pass 2: a run started by itself once the name was saved). From Home
        (``new``) or with no project open, they are a new project of their own, the project open left first (asked
        when anything is unsaved), never another project; from a project's File menu or Post, they join it. A file
        this version cannot open, or a raw frame, is said at once, before anything is made."""
        from .gallery import ask_files
        files = ask_files(self, {"images": 1})
        if not files:
            return
        why = image_refusal(files)
        if why:
            self.banner.say(why)
            return
        joins = self.project is not None and not new
        if new or self.project is None:
            if self.project is not None and not self.close_project(go_home=False):
                return
            self.new_project()
        if self.project is not None and self.graph.place_images(files) is not None:
            filled = getattr(self.graph, "filled", 0)    # an Image block with no file took the first: the graph stays
            if getattr(self.graph, "placed_new", True):
                self.set_mode(2)
            if joins:                                    # added to the project open: said, as its Undo says it
                from .graphview.page import images_added
                self.flash(images_added(files, filled=filled))

    def _named_for_run(self) -> bool:
        """Before a run: a project never saved is named and saved (asked, as Save asks); a saved one with edits is saved
        without a question, the status line says so; a save that fails stops the run, its reason said."""
        if self.project is None:
            return True
        if drafts.is_untitled(self.project.root):
            return self.name_project()
        if self.s is not None and self.s.dirty:
            self._commit_typing()
            self._flush_post()
            try:
                saved = self.s.flush()
            except (OSError, ValueError) as e:
                self.banner.say(_("The project cannot be saved: {why}").format(why=e))
                return False
            if not saved:
                self.banner.say(_("Another window of the program saved this project since it was opened here: nothing "
                                  "is replaced. Save as… keeps this window's work in another folder."))
                return False
            self._said_saved()
        return True

    # ------------------------------------------------------------ the recovery after a crash
    def _write_recovery(self):
        if self.s is not None and self.s.dirty:
            drafts.write_recovery(self.project.root, self.project.name, self.project.definition.to_dict())
            self._recovery_mine = True

    def _saved_or_not(self, dirty: bool):
        # saved: the copy of this project goes, this session's or one a crash left (the night test pass: the project
        # opened from Home, saved, and the older copy was still offered: Reopen would have taken the work back)
        if not dirty and self.project is not None:
            self._recovery_timer.stop()
            drafts.clear_recovery(self.project.root)
            self._recovery_mine = False

    def offer_recovery(self):
        """What a crash left: said on Home, kept until the user chooses."""
        found = drafts.recoveries() if self.project is None else []
        if not found:
            return
        rec = found[0]
        self.banner.ask(_("Unsaved work found: “{name}” ({when})").format(name=rec.get("name") or "", when=rec.get("saved")),
                        (_("Reopen"), lambda: self.reopen_recovered(rec)), (_("Ignore"), lambda: self.ignore_recovered(rec)))

    def reopen_recovered(self, rec: dict):
        root = Path(rec["root"])
        if not drafts.is_untitled(root) and not (root / project2.FILE).exists():
            self.banner.say(_("Its folder is not found: {folder}").format(folder=root.as_posix()))
            return
        try:
            d = project2.Project2.from_dict(rec["definition"], root)
            root.mkdir(parents=True, exist_ok=True)
        except (OSError, ValueError, KeyError, TypeError):
            drafts.clear_recovery(root)
            self.banner.say(_("This work cannot be reopened: its copy is damaged."))
            return
        self.open_project(root, recovered=d)

    def ignore_recovered(self, rec: dict):
        drafts.clear_recovery(rec["root"])
        drafts.discard(rec["root"])
        self.offer_recovery()

    @staticmethod
    def _commit_typing():
        w = QApplication.focusWidget()
        if isinstance(w, (QLineEdit, QAbstractSpinBox, QPlainTextEdit)):
            w.clearFocus()                               # editingFinished (a note: its focus out): what is typed applies

    def save_as(self):
        """The project, its edits included, in another folder with its results (moved: _move_results), then
        opened in place of the project, which keeps what it had on disk (as Save As does in reference apps:
        cancelled, nothing is written; GUI exploration 4)."""
        if self.project is None:
            return
        self._commit_typing()
        if not self.settle_drafts():
            return
        self._flush_post()                               # Post's last edit into the definition (not written)
        d = QFileDialog.getExistingDirectory(self, _("Save as…"), prefs.last_folder())
        prefs.remember_folder(d)
        if not d:
            return
        root = Path(d)
        if (root / project2.FILE).exists() or (root / project2.V1_FILE).exists():
            self.banner.say(_("This folder already holds a project."))
            return
        old = self.project.definition
        if self.s is not None and self.s.path is not None:
            old.current = self.s.path.pid                # the copy opens on the workflow shown
        p = self.s.copy_for(root)                        # the same graph, its entries as the copy finds them
        p.name = root.name                               # two projects of one name on Home otherwise (GUI exploration 4, Q8)
        p.reference_image = old.reference_path()
        cache = prefs.get("cache_dir")
        p.scratch_dir = (Path(cache) / root.name).as_posix() if cache else ""
        try:
            project2.save(p, root)
        except (OSError, ValueError, project2.LegacyProject) as e:
            self.banner.say(_("The project cannot be saved: {why}").format(why=e))
            return
        if not self._move_results(self.project.root, root):
            return
        self.close_project(go_home=False, discard=True)  # its edits went into the copy: no question
        self.open_project(root)

    def _move_results(self, old, root) -> bool:
        """Save as takes the project's results along (the owner: hours of computation were left behind, the copy
        opened as to compute again), MOVED, never copied (his rule: no copies of several gigabytes left on the
        disks): the results, the logs, the run's state and the thumbnail go into the new folder, the window kept
        alive meanwhile; the folder left keeps its project file, to compute again if it is ever opened. On one disk
        the move is a rename; across disks each part is copied whole, then taken away from where it was. False,
        said in the banner, when it fails: the project stays open where it was."""
        import shutil
        import threading
        if old is None:
            return True
        old, root = Path(old), Path(root)
        todo = [(old / n, root / n) for n in ("store", "logs", "state.json") if (old / n).exists()]
        if (old / "cache" / "thumb.jpg").exists():
            todo.append((old / "cache" / "thumb.jpg", root / "cache" / "thumb.jpg"))
        # the calibrated frames of a project that keeps them in its own folder go too, to where the copy keeps its
        # own (the cache folder of the settings, else its own folder): nothing of several gigabytes stays behind
        cache = prefs.get("cache_dir")
        scratch = Path(cache) / root.name if cache else root / "scratch"
        if (old / "scratch").is_dir() and not scratch.exists():
            todo.append((old / "scratch", scratch))
        if not todo:
            return True
        out = {}

        def work():
            try:
                for a, b in todo:
                    b.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(a), str(b))
            except OSError as e:
                out["error"] = e

        th = threading.Thread(target=work, daemon=True)
        self.banner.say(_("Moving the results into the new folder…"))
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            th.start()
            while th.is_alive():
                QApplication.processEvents(QEventLoop.ExcludeUserInputEvents)
                th.join(0.05)
        finally:
            QApplication.restoreOverrideCursor()
        if "error" in out:
            self.banner.say(_("The results could not be moved: {why}").format(why=out["error"]))
            return False
        self.banner.hide()                               # the move is over: its notice goes with it
        return True

    def offer_import(self, root: Path):
        """A project made with an older version: it opens once imported as a new project, in a folder the user
        chooses; its own folder is never written."""
        d = self.import_dialog(root)
        ok = d.exec()
        new = d.result_root
        d.release()
        d.deleteLater()
        if ok and new is not None:
            if self.open_project(new):
                self.project.log('Imported from "{folder}"', folder=Path(root).as_posix())
                self.flash(_("Project imported: {name}").format(name=self.project.name))

    def import_dialog(self, root: Path):
        from .previous import PreviousVersionDialog
        return PreviousVersionDialog(root, self)

    # ------------------------------------------------------------ frames, runs, export, undo
    def add_session(self):
        """Add a session…: a new empty session, opened in Inspect, where its files are added (issue #43)."""
        s = self.s
        if s is None:
            return
        # "+ Session": it joins the flow it is drawn with (else the one shown), or one of its own (decision 1)
        sid = s.new_session(getattr(getattr(self.graph, "graph", None), "plus_session_pid", None))
        self.flash(_("Session “{name}” added · its files in Inspect").format(name=s.session(sid).name))
        self.select(step=f"session@{sid}" if s.separate_sessions() else "sources")
        if self.browser is not None:
            self.browser.show_session(sid)
            self.frames.show_page(1)
        self.set_mode(1)

    def export(self):
        """File > Export image… (the Export dialog of Post, on the composition of its layers)."""
        if self.s is None:
            return
        if not any(p.rendered for p in self.s.paths):
            self.flash(_("Nothing to export: no workflow computed"))
            return
        self.post.export(self)

    def launch(self):
        """Run all (F5, the Run button): the run starts at once, its window following it (issue #51); without
        frames, the window says why nothing runs."""
        if self.s is not None and not self.s.has_data():
            self.flash(_("Nothing to compute: add lights or image"))
            return
        if self.s is not None and self.s.paths and all(no_block(w) for w in self.s.p.workflows):
            self.flash(_("No block: place one"))     # an empty workflow is not run
            return
        if self.run is not None:
            self.run.launch(start=True)

    def run_to_here(self):
        """Run to the selected block (Shift+F5): as F5 without data, nothing opens and why is said (round 2: a window
        announced a disk need with no frames)."""
        s = self.s
        busy = self.run is not None and self.run.running
        if s is not None and not busy and s.path is not None and not s.has_data(s.path):
            self.flash(_("Nothing to compute: add lights or image"))
            return
        if self.run is not None:
            self.run.run_to_here()

    def stop_run(self):
        """Stop the run: the job in progress keeps its checkpoints; the next run resumes."""
        if self.run is not None:
            self.run.stop()

    def undo(self):
        """Edit > Undo, Ctrl+Z on any page and a notice's Undo link: the window's one entry point (the focus never
        decides). One chronological order for the window (journal.py): the latest change is taken back wherever it
        was made, never an older one of the page shown. The workflows' steps are undone on the Graph and in Inspect,
        Post's on Post, the Gradient draft's in its view; a step of another page is said with an "Undo there" link
        that opens that page and undoes there. A step that would compute again results computed and up to date asks
        first (HistoryCard), as a change of setting does."""
        self._history("undo")

    def redo(self):
        """Edit > Redo: the latest step undone, while nothing was changed since (one order for the window)."""
        self._history("redo")

    def _post_view(self):
        page = self._post_holder.page if self._post_holder is not None else None
        return getattr(page, "view", None)

    def _post_seen(self, *_a):
        """Post's lists read again (journal.Lists): its new steps get their stamp now."""
        view = self._post_view()
        if view is not None:
            for steps in (view.undo, view.redo):
                self._post_lists.seen(steps)

    def _history_tops(self, how: str, raw: bool = False) -> list:
        """The next step of each history of the window: [(where, stamp, extra)]. A step redone counts in the Undo
        lists at the time its change was made, not at the time of its Redo (``raw``: the stamps as they are)."""
        found = self._history_lists(how)
        if raw or how != "undo":
            return found
        return [(where, self._made_at.get(seq, seq), extra) for where, seq, extra in found]

    #: the list a step lives in: the workflows' steps are one list, whether made in the Graph or in Post
    _HISTORY_OF = {"graph": "model", "post_model": "model"}

    def _history_lists(self, how: str) -> list:
        from .post3 import ModelStep
        s = self.s
        out = []
        steps = s._undo if how == "undo" else s._redo
        if steps:
            out.append(("post_model" if steps[-1].from_post else "graph", journal.seq_of(steps[-1]), None))
        view = self._post_view()
        own = getattr(view, how, None) if view is not None else None
        if own and not isinstance(own[-1], ModelStep):
            out.append(("post", self._post_lists.top(own), None))
        ed = self._grad_editor()
        top = ed.history_top(how) if ed is not None else None
        if top is not None:
            out.append(("draft", top[0], top[1]))
        for ed in self._family_editors():                # a combination's, Combine layers' draft: (its editor, workflow)
            top = ed.history_top(how)
            if top is not None:
                out.append(("comb_draft", top[0], (ed, top[1])))
        d = getattr(s, "pending_change", None)          # a block's draft in the panel: its edits are steps too
        top = d.top(how) if d is not None else None
        if top is not None:
            out.append(("block_draft", top, None))
        return out

    def _grad_editor(self):
        return getattr(self._tune, "grad_editor", None) if self._tune is not None else None

    def _comb_editor(self):
        return getattr(self._tune, "comb_editor", None) if self._tune is not None else None

    def _family_editors(self) -> list:
        """The editors of the combination family's blocks in Inspect (tune.TuneView.family_editors)."""
        tv = self._tune
        return tv.family_editors() if tv is not None and hasattr(tv, "family_editors") else []

    def _history_next(self, how: str):
        """The step the window's Undo (``how`` "undo") or Redo takes next: (where, stamp, extra) with ``where`` "graph"
        (a step of the workflows), "post_model" (a step of the workflows made in Post), "post" (Post's own step) or
        "draft" (the Gradient draft's, ``extra`` its workflow); None when there is none (for Redo: also when a change
        was made since the latest Undo)."""
        if self.s is None:
            return None
        self._post_seen()
        found = self._history_tops(how)
        if not found:
            return None
        best = max(found, key=lambda c: c[1])
        # a change made since: nothing comes back over it. A later step of the same list is a step redone (a change
        # there empties its Redo), and a step redone elsewhere counts at the time of its change: neither is a change
        # made since (in Post, the second Ctrl+Y after two Ctrl+Z said "Nothing to redo")
        mine = self._HISTORY_OF.get(best[0], best[0])
        if how == "redo" and any(c[1] > best[1] and self._HISTORY_OF.get(c[0], c[0]) != mine
                                 for c in self._history_tops("undo")):
            return None
        return best

    def history_words(self, how: str) -> str:
        """The words of the step the window's next Undo (``how`` "undo") or Redo takes, nothing moved; "" when it is
        not said (or there is none)."""
        nxt = self._history_next(how)
        if nxt is None or self.s is None:
            return ""
        where, _seq, extra = nxt
        if where in ("graph", "post_model"):
            return self.s.next_words(how)
        if where == "post":
            view = self._post_view()
            return view.next_words(how) if view is not None else ""
        if where == "draft":
            return _("Gradient draft")
        if where == "comb_draft":
            ed, pid = extra
            q = self.s.view(pid)
            return _("{block} draft").format(block=ed.title(q)) if q is not None else ""
        d = getattr(self.s, "pending_change", None)
        return _("{block} draft").format(block=getattr(d, "title", "")) if d is not None else ""

    def _history_texts(self):
        """Edit > Undo / Redo name their step when the menu opens ("Undo: Saturation of “Filter”")."""
        for a, how, plain, named in ((self.a_undo, "undo", _("Undo"), _("Undo: {what}")),
                                     (self.a_redo, "redo", _("Redo"), _("Redo: {what}"))):
            try:
                what = self.history_words(how) if a.isEnabled() else ""
            except Exception:  # noqa: BLE001 - a name never stops the menu from opening
                what = ""
            what = what if len(what) <= 60 else what[:59] + "…"
            a.setText(named.format(what=what).replace("&", "&&") if what else plain)

    def _survey_held(self, how: str) -> str:
        """Why the next Undo (``how`` "undo") or Redo waits: it is Use survey's, which moves results to the trash or
        back, and a run in progress reads them; "" when it can be done."""
        s = self.s
        if s is None or self.run is None or not self.run.running:
            return ""
        steps = s._undo if how == "undo" else s._redo
        nxt = self._history_next(how)
        if nxt is None or nxt[0] != "graph" or not steps or getattr(steps[-1], "moved", None) is None:
            return ""
        return _("A run is in progress: it reads the results Use survey moved. Undo and Redo of it come back when "
                 "it ends.")

    def _where_shown(self, where: str, extra=None) -> bool:
        """Whether the page shown is the one where a step of ``where`` is undone."""
        if where in ("post", "post_model"):
            return self._post_shown()
        if where == "draft":
            ed = self._grad_editor()
            return self.mode == 1 and ed is not None and ed.view is not None and ed.p is not None and ed.p.pid == extra
        if where == "comb_draft":
            ed, pid = extra
            return self.mode == 1 and ed.page_shown() and ed.p is not None and ed.p.pid == pid
        if where == "block_draft":
            return self.mode in (0, 1)
        return not self._post_shown()

    #: where the step of the next Undo / Redo was made, as the status line says it when another page is shown
    _ELSEWHERE = {"undo": {"graph": "The last change was made in the Graph", "post": "The last change was made in Post",
                           "post_model": "The last change was made in Post",
                           "draft": "The last change was made in the Gradient draft",
                           "comb_draft": "The last change was made in a block's draft",
                           "block_draft": "The last change was made in a block's draft"},
                  "redo": {"graph": "The last change undone was made in the Graph",
                           "post": "The last change undone was made in Post",
                           "post_model": "The last change undone was made in Post",
                           "draft": "The last change undone was made in the Gradient draft",
                           "comb_draft": "The last change undone was made in a block's draft",
                           "block_draft": "The last change undone was made in a block's draft"}}

    def _history(self, how: str, there: bool = False):
        s = self.s
        if s is None:
            return
        card = getattr(self, "_history_card", None)
        try:
            waiting = card is not None and card.isVisible()
        except RuntimeError:                             # its widget is gone
            waiting = False
        if waiting:
            card.ok.setFocus()                           # a question waits: it is answered first
            return
        undo = how == "undo"
        nxt = self._history_next(how)
        if nxt is None:
            self.flash(_("Nothing to undo") if undo else _("Nothing to redo"))
            return
        held = self._survey_held(how)
        if held:
            self.flash(held)
            return
        where, _seq, extra = nxt
        if not there and not self._where_shown(where, extra):
            self.flash(_(self._ELSEWHERE[how][where]),
                       (_("Undo there") if undo else _("Redo there"), lambda: self._history_in(where, how, extra)))
            return
        if where in ("graph", "post_model"):
            from .graphmodel import confirm_on
            # while a run goes, a step of the workflows taken back is asked as a change made meanwhile is said: the run
            # goes on with what it started with (a beta tester's Ctrl+Z took the lights out without a word)
            running = bool(getattr(getattr(self, "run", None), "running", False))
            cost = s.history_cost(how) if (confirm_on() or running) and hasattr(s, "history_cost") else None
            if running or (cost is not None and cost.lost and confirm_on()):
                from .historycard import HistoryCard
                step = (s._undo if undo else s._redo)[-1]
                self._history_card = HistoryCard(self, how, s.next_words(how), cost,
                                                 lambda: self._history_do(where, how, extra, step), said=self.flash,
                                                 running=running)
                return
        self._history_do(where, how, extra)

    def _history_do(self, where: str, how: str, extra=None, step=None):
        """``_history_step``, and the time of the change kept with the step it moved: undone, a step goes to a Redo
        list, and comes back, redone, to an Undo list where it counts at the time its change was made. Else every
        step redone looked like a change made after the Undo of the steps still to redo."""
        bridge = getattr(self, "_graph_bridge", None)
        if bridge is not None:
            bridge.toast_close.emit()                   # the toast that offered the Undo goes, whatever started it
        self._post_seen()
        other = "redo" if how == "undo" else "undo"
        taken = max((c[1] for c in self._history_tops(how)), default=0)
        mark = journal.now()
        self._history_step(where, how, extra, step)
        if self.s is None:
            return
        self._post_seen()
        for _where, seq, _extra in self._history_tops(other, raw=True):
            if seq > mark and how == "undo":
                self._undone_at[seq] = taken
            elif seq > mark and taken in self._undone_at:
                self._made_at[seq] = self._undone_at.pop(taken)

    def _history_step(self, where: str, how: str, extra=None, step=None):
        """The step taken back (or redone) where it was made; ``step``: the workflows' step a question was asked for
        (nothing is done when another one came meanwhile)."""
        s = self.s
        undo = how == "undo"
        if s is None:
            return
        if step is not None:
            steps = s._undo if undo else s._redo
            if not steps or steps[-1] is not step:
                return
        if where in ("post", "post_model"):
            view = self._post_view()
            if view is not None and self._post_shown():
                (view.do_undo if undo else view.do_redo)()
                self._post_seen()
            elif where == "post_model":
                words = s.next_words(how)
                if (s.undo if undo else s.redo)():
                    self._say_restored(*(("Undone", "Undone: {what}") if undo else ("Redone", "Redone: {what}")),
                                       words=words or _("a change of the workflows (Post)"))
            return
        if where == "draft":
            ed = self._grad_editor()
            if ed is not None and (ed.undo if undo else ed.redo)(extra):
                self.flash((_("Undone: {what}") if undo else _("Redone: {what}")).format(what=_("Gradient draft")))
            return
        if where == "comb_draft":
            ed, pid = extra
            if (ed.undo if undo else ed.redo)(pid):
                self.flash((_("Undone: {what}") if undo else _("Redone: {what}")).format(
                    what=_("{block} draft").format(block=ed.title(s.view(pid)))))
            return
        if where == "block_draft":
            d = s.pending_change
            if d is not None and d.move(how) is not None:
                s.draftChanged.emit()
                self.flash((_("Undone: {what}") if undo else _("Redone: {what}")).format(
                    what=_("{block} draft").format(block=getattr(d, "title", ""))))
            return
        words = s.next_words(how)
        if (s.undo if undo else s.redo)(graph=True):
            self._say_restored(*(("Undone", "Undone: {what}") if undo else ("Redone", "Redone: {what}")), words=words)

    def _history_in(self, where: str, how: str, extra=None):
        """A notice's link: the page of the step shown, and the step undone (or redone) there."""
        if self.project is None:
            return
        if where in ("post", "post_model"):
            self.set_mode(2)
        elif where == "draft":
            if self.s is not None and self.s.view(extra) is not None:
                self.select(index=self.s.index_of(extra), step="fond")
            self.set_mode(1)
        elif where == "comb_draft":
            ed, pid = extra                               # the family's editor and the workflow of its draft
            if self.s is not None and self.s.view(pid) is not None:
                self.select(index=self.s.index_of(pid), step=ed.KEY)
            self.set_mode(1)
        elif self._post_shown():
            self.set_mode(0)
        self._history(how, there=True)

    def _say_restored(self, plain: str, said: str, words: str = ""):
        """The Undo / Redo message and Log line: what was undone or redone, in the words of its step (``words``: the
        step's words read before it moved). A step without words is said as a change of the workflows, never a bare
        "Undone" (a beta tester in Inspect could not tell what had gone)."""
        what = getattr(self.s, "restored", "") or words or _("a change of the workflows (Graph)")
        if what:
            self.s.log(said, what=what)
            self.flash(_(said).format(what=what))
        else:
            self.s.log(plain)
            self.flash(_(plain))

    def clear_cache(self):
        """Clear the unused results of the closed projects Home knows (the recent ones and those of its sections) and
        the outdated ones of the open project (those no block of its graph uses now), after a confirmation (read in
        the worker: it walks the stores)."""
        from .home import section_rows
        open_root = self.project.root if self.project is not None else None
        live = self.s.p if self.s is not None and open_root is not None else None
        self._live_cache = live
        self.worker.submit("cache.usage", _closed_usage, section_rows(), [r["path"] for r in prefs.recent()],
                           open_root, live)

    def _confirm_clear(self, found):
        total = sum(b for _r, b, _s in found)
        kept = [Path(r).name for r, _b, shared in found if shared]
        if kept:                       # said where it can be read again: the Log (Home's too), whatever else follows
            self.log_event("Results kept, the store is outside the project's folder or shared with another project: "
                           "{names}", names=", ".join(kept))
        if not total:
            self.flash(_("The projects hold no unused results.") if not kept else
                       _("Results kept: the store is outside the project's folder or shared with another project."))
            return
        text = plural(len(found), "{size} of results no workflow uses, in {n} project. Clear them?",
                      "{size} of results no workflow uses, in {n} projects. Clear them?",
                      size=_gb_text(total))
        if QMessageBox.question(self, _("Clear unused"), text) == QMessageBox.Yes:
            self.worker.submit("cache.clear", _clear_closed, [r for r, b, _s in found if b], self._live_cache)

    # ------------------------------------------------------------ settings, language, spec mode, log
    def open_settings(self, page: str | None = None):
        d = SettingsDialog(self.worker, self.machine, can_clear=True, parent=self)
        if page:
            d.show_page(page)
        d.languageChanged.connect(self.change_language)
        d.deviceChanged.connect(self.set_device)
        d.specChanged.connect(self.set_spec)
        d.homeChanged.connect(lambda: self.home.rescan() if self.home is not None else None)
        d.clearCache.connect(self.clear_cache)
        d.densityChanged.connect(self.apply_layout)
        d.exec()
        d.deleteLater()
        self.sky_changed()                               # a catalogue installed there: planned again at once

    def sky_changed(self, *_a):
        """The data of the sky on this computer may have changed (star data installed, a survey fetched): what the runs
        can compute is planned again."""
        if self.s is not None and hasattr(self.s, "sky_changed"):
            self.s.sky_changed()

    def change_language(self, code: str):
        if not self.settle_drafts():                     # the project's screen is built again: a draft is asked first
            prefs.set("language", language())            # Stay: the window keeps its language, the settings too
            return
        apply_language(code)
        self.build_menus()
        self.b_log.setText(_("Log"))
        on_home = self.home is not None and self.screens.currentWidget() is self.home
        last = None
        if self.home is not None:
            last = self.home.last
            self.screens.removeWidget(self.home)
            self.home.deleteLater()
            self.home = None
        self.show_home(last)
        if self.project is not None:
            self._flush_post()                       # Post is made again from the project: its last edit first
            if self.s is not None:
                self.s._rebuild_views()              # the workflows' default names, in the new language
            self.build_project()
            if on_home:
                self.show_home()

    def test_card(self):
        """The card test once in the background (first launch, a changed card or driver): never in the tests."""
        if "PYTEST_CURRENT_TEST" in os.environ:
            return
        from .services.selftest import job
        pref = prefs.get("device") or "auto"
        job().start(pref, auto_device(self.machine) if pref == "auto" else pref)

    def _card_tested(self):
        """A new profile from the card test: Post follows it at its next render (a run reads it when it starts)."""
        if self.render is not None:
            from .services.render import default_device_pref
            self.render.pref = default_device_pref() if self._device()[0] else "cpu"
            self.render._busy_at, self.render._last_busy = 0.0, "?"

    def set_device(self, device: str):
        prefs.set("device", device)
        self.test_card()
        if self.s is not None:
            self.s.set_machine(*self._device())
        if self.render is not None:                  # Post picks its device again before its next render
            from .services.render import default_device_pref
            self.render.pref = default_device_pref() if self._device()[0] else "cpu"
            self.render._busy_at, self.render._last_busy = 0.0, "?"
        self.refresh()

    def set_spec(self, on: bool):
        if on != prefs.spec():
            prefs.set("spec_mode", on)
        self.build_menus()
        self.update_spec_note()
        if self.graph is not None:
            self.graph.request_refresh()
        if self._tune is not None:
            self._tune.request_refresh()
        self.refresh()

    def toggle_log(self, on):
        logp = getattr(self, "logp", None)
        if logp is not None and self.project is not None:
            logp.setVisible(on)
            if on:
                logp.refresh()
        self._sync_home_log()

    def _on_home(self) -> bool:
        return self.home is not None and self.screens.currentWidget() is self.home

    def _sync_home_log(self):
        """Home's Log shown on Home when the Log button is on (a project's own Log stays in its screen)."""
        hl = getattr(self, "home_logp", None)
        if hl is None:
            return
        on = self.b_log.isChecked() and self._on_home() if hasattr(self, "b_log") else False
        hl.setVisible(on)
        if on:
            hl.refresh()

    def log_event(self, template: str, detail: str = "", **args):
        """A line of the Log for what the window does outside a project (Home's Log), and in the open project's Log
        too; ``detail``: a program error's technical text, kept there (i18n.log_detail)."""
        from .i18n import log_detail
        for h in (self.session_log, self.project):
            if h is not None:
                h.log(template, **args)
                log_detail(h, detail)
        for lp in (getattr(self, "home_logp", None), getattr(self, "logp", None)):
            if lp is not None and lp.isVisible():
                lp.refresh()

    def flash(self, text, link=None):
        """A word for four seconds, in place of the status line (the status bar's own message would leave the line
        under it when the bar is laid out again meanwhile). ``link``: (words, function), a link after the text that
        does it: ten seconds then, and longer while the mouse is over it (it was gone before it could be reached)."""
        self._flash = text
        self._flash_link = link[1] if link else None
        if link:
            self._flash_html = f"{html.escape(text)} · <a href='do' style='color: #5ea1ff;'>{html.escape(link[0])}</a>"
            self.status.setText(self._flash_html)
        else:
            self._flash_html = ""
            self.status.setText(text)
        self._flash_timer.start(LINK_MS if link else 4000)

    def _flash_linked(self, _href=""):
        fn, self._flash_link = getattr(self, "_flash_link", None), None
        self._flash_end(force=True)
        if fn is not None:
            fn()

    def _unflash(self):
        """No word said any more, nor a status line: a project closed, Home shown (issue #149: the Undo of one project
        was said over the next one, opened from its window without Home between them)."""
        self._flash = self._flash_html = ""
        self._flash_timer.stop()
        self._line = ""
        self.status.setText("")

    def _flash_end(self, force: bool = False):
        if not force and self._flash_html and self.status.underMouse():
            self._flash_timer.start(1000)            # its link under the mouse: it stays
            return
        self._flash = self._flash_html = ""
        if self.project is not None and self.proj_screen is not None and                 self.screens.currentWidget() is self.proj_screen:
            self.status.setText(getattr(self, "_line", ""))
        else:
            self.status.setText("")

    def about(self):
        d = self.about_dialog()
        d.exec()
        d.deleteLater()

    def shortcut_rows(self) -> list[tuple[str, list[tuple[str, str]]]]:
        """The keys of the window, from the menus' own actions, and of Post, from its key table: [(page, [(keys, what)])]."""
        from .post3 import POST_KEYS

        def keys(seqs):
            return " / ".join(dict.fromkeys(QKeySequence(q).toString(QKeySequence.NativeText) for q in seqs))
        win: list[tuple[str, str]] = []
        # the menus the bar shows: its children also hold the previous ones, waiting to be deleted after a rebuild
        for m in [x.menu() for x in self.menuBar().actions() if x.menu() is not None]:
            for a in m.actions():
                if not a.isSeparator() and a.shortcuts():
                    win.append((keys(a.shortcuts()), a.text().replace("&", "").split("	")[0].strip()))
        win += [(keys(["Tab"]), _("Hide panels")), (keys(["Shift+Tab"]), _("Hide right")),
                (keys(["Return"]), _("Open block")), (keys(["Escape"]), _("Back to Graph"))]
        post = [(keys(seqs), _(label)) for seqs, label, _fn in POST_KEYS]
        return [(_("Window"), win), (_("Post"), post)]

    def shortcuts(self):
        from PySide6.QtWidgets import QTextBrowser
        d = QDialog(self)
        cap_dialog(d)
        d.setWindowTitle(_("Shortcuts"))
        lv = QVBoxLayout(d)
        t = QTextBrowser()
        t.setObjectName("shortcuts")
        t.setStyleSheet('QTextBrowser { background: #12141a; border: 1px solid #353b47; }')
        from html import escape
        t.setHtml("".join(f"<h3>{escape(page)}</h3><table>" + "".join(
            f"<tr><td><b>{escape(k)}</b>&nbsp;&nbsp;</td><td>{escape(w)}</td></tr>" for k, w in rows) + "</table>"
            for page, rows in self.shortcut_rows()))
        lv.addWidget(t, 1)
        b = QPushButton(_("Close"))
        b.clicked.connect(d.accept)
        lv.addWidget(b, 0, Qt.AlignRight)
        d.resize(420, 560)
        d.exec()
        d.deleteLater()

    def about_dialog(self) -> QDialog:
        d = QDialog(self)
        cap_dialog(d)
        d.setWindowTitle(_("About"))
        lv = QVBoxLayout(d)
        t = QLabel(HELP.format(
            title=f"{APP_NAME} {__version__}",
            motto=APP_MOTTO,
            p1=_("Deep-sky images from a camera's raw frames: calibration, registration, stacking, astrometry, "
                 "color calibration on Gaia, denoise, stars and gradient, then the final image in Post. Each "
                 "workflow keeps its own settings; a block shared by several workflows is computed once."),
            p2=_("Shortcuts: Ctrl+1 Graph, Ctrl+2 Inspect, Ctrl+3 Post, Enter opens the selected block, Esc back "
                 "to the graph, Ctrl+Z / Ctrl+Y undo / redo, F5 run.")))
        t.setWordWrap(True)
        t.setTextFormat(Qt.RichText)
        lv.addWidget(t)
        from PySide6.QtWidgets import QTextBrowser

        from .credits import data_sources_html
        src = QTextBrowser()                         # the data the product reads, credited (credits.py)
        src.setObjectName("data_sources")
        src.setOpenExternalLinks(True)
        src.setStyleSheet('QTextBrowser { background: #12141a; border: 1px solid #353b47; }')
        src.document().setDefaultStyleSheet('a { color: #5ea1ff; } th, td { padding-right: 8px; }')
        src.setHtml(data_sources_html())
        lv.addWidget(src, 1)
        b = QPushButton(_("Close"))
        b.clicked.connect(d.accept)
        lv.addWidget(b, 0, Qt.AlignRight)
        d.resize(760, 640)
        return d

    # ------------------------------------------------------------ files dropped where nothing takes them
    def dragEnterEvent(self, e):                                      # noqa: N802 - Qt's name
        """Files dragged over a place of the window that takes none (Home, a template card, Inspect's image or its
        path of blocks): taken, so that the drop says why (the beta testers: refused there without a word, while the
        blank page explained)."""
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dragMoveEvent(self, e):                                       # noqa: N802 - Qt's name
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):                                           # noqa: N802 - Qt's name
        paths = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        if not paths:
            return
        e.acceptProposedAction()
        self.dropped_elsewhere(paths)

    def dropped_elsewhere(self, paths: list):
        """What a drop on a place that takes no files says, by the page shown; on Home, a project's folder (or its
        file) is opened, as Open project would."""
        from ..core import project2
        if self.project is None or (self.home is not None and self.screens.currentWidget() is self.home):
            for p in paths:
                q = Path(p)
                root = q if q.is_dir() and (q / project2.FILE).is_file() else q.parent if q.name == project2.FILE \
                    else None
                if root is not None:
                    self.open_project(str(root))
                    return
            self.flash(_("Frames go on a Session block: New project (or open one), then drop them on it"))
            return
        page = self.graph
        if self.mode == 0 and page is not None and getattr(page, "templates", None) is not None and \
                page.centre.currentWidget() is page.templates:
            self.flash(_("Choose a template first (a click on its card), then drop the frames on its Session block"))
        elif self.mode == 1:
            self.flash(_("Frames go on a Session block's Load tab in Inspect, or on the block in the Graph"))
        else:
            self.flash(_("Frames go on a Session block, or on one of its rows, in the Graph"))

    def closeEvent(self, e):
        if self.close_project(go_home=False) is False:              # unsaved edits kept: Cancel
            e.ignore()
            return
        self.worker.wait(5)                          # what closing the project left to write (Home's thumbnail)
        self.worker.stop()
        super().closeEvent(e)


def image_refusal(files) -> str:
    """Why Open images… cannot open these files, in a sentence, "" when it can: raw frames are a Session's (stacked
    from it), the other files as the Image block says (stages/image.py)."""
    from ..core.project import RAW_EXT, frame_kind
    from ..stages.image import image_problem
    for f in files:
        name = Path(f).name
        if Path(f).suffix.lower() in RAW_EXT or (frame_kind(Path(f)) == "fits" and _mosaic(f)):
            return _("{name} is a raw frame: raw frames are stacked from a Session. Make a new project and add them "
                     "to its Session.").format(name=name)
        why = image_problem(f)
        if why:
            return _(why).format(name=name)
    return ""


def _mosaic(path) -> bool:
    """Whether a FITS file is a camera's raw frame: one plane whose header gives its Bayer pattern (a smart telescope's
    lights, a camera's own capture). Read from its header, never from its name; a file that cannot be read is said by
    the Image block."""
    from ..core import cfa as cfa_mod
    from ..io.frames import read_info
    try:
        pat = read_info(path).cfa
    except Exception:  # noqa: BLE001 - unreadable: image_problem says why
        return False
    return bool(pat) and not cfa_mod.is_colour(pat) and not cfa_mod.is_mono(pat)


def _gb_text(n_bytes: int) -> str:
    from .i18n import number
    gb = n_bytes / 1e9
    return number(gb, 1 if gb >= 0.1 else 2) + " " + _("GB")


def cropped_half(rgb, crop, size):
    """Post's half-resolution picture (``rgb``, H/2 x W/2) cut to its crop (``crop``: [x0, y0, x1, y1] of the canvas of
    ``size`` (W, H)); the whole picture without a crop."""
    if not crop or not size:
        return rgb
    h, w = rgb.shape[:2]
    W, H = size
    sx, sy = w / max(W, 1), h / max(H, 1)
    x0, y0, x1, y1 = crop
    a, b = max(0, int(round(x0 * sx))), max(0, int(round(y0 * sy)))
    c, d = min(w, max(a + 1, int(round(x1 * sx)))), min(h, max(b + 1, int(round(y1 * sy))))
    return rgb[b:d, a:c]


def _write_thumb(path: Path, rgb) -> None:
    """A small JPEG of a composition (worker thread): what Home shows of the project."""
    from PIL import Image
    im = Image.fromarray(rgb)
    im.thumbnail((640, 400))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    im.save(tmp, format="JPEG", quality=88)
    tmp.replace(path)


def _closed_usage(rows: list[dict], recent: list[str], open_root, live=None) -> list[tuple[str, int, bool]]:
    """(project folder, unused bytes, store kept: outside the project's folder) of the projects Home knows (the recent ones, those of the sections: issue #31,
    no workspace) and of the open one when ``live`` (its definition as the window holds it) is given: the same rule
    for both, a result no block of the graph uses now nor kept as its previous one (worker thread)."""
    from .home import known_projects
    out = []
    for root in known_projects(rows, recent):
        if open_root is not None and root.resolve() == Path(open_root).resolve():
            continue
        info = api.project_summary(root)
        if info.running or info.error:
            continue
        try:
            u = api.cache_usage(api.open_project(root))
        except Exception:  # noqa: BLE001 - a project that cannot be read is left alone
            continue
        out.append((str(root), sum(i.bytes for i in u.unused if not i.resumable), u.shared))
    if live is not None and open_root is not None:
        try:
            if api._r2().running(Path(open_root)) is None:       # a run is going: its results are left alone
                u = api.cache_usage(live)
                out.append((str(open_root), sum(i.bytes for i in u.unused if not i.resumable), u.shared))
        except Exception:  # noqa: BLE001 - the open project cannot be read: left alone
            pass
    return out


def _clear_closed(roots: list[str], live=None) -> tuple[int, int]:
    freed = 0
    for r in roots:
        is_open = live is not None and Path(r).resolve() == Path(live.root).resolve()
        freed += api.clear_unused(live if is_open else api.open_project(r))
    return freed, len(roots)


def _warm_up():
    """What the first opening and the first render would otherwise load while the user waits, loaded while Home is
    shown (#115): the stage graph (every stage's module: the keys of any project need it, seconds on a laptop), the
    names of the catalogue (the Project block's target, read in the GUI thread), the FITS reader (the estimates read
    one frame's header), then core/determinism.warm_up."""
    try:
        from ..core.store import key_rules
        key_rules()
        from ..core.skyobjects import names_index
        names_index()
        from astropy.io import fits  # noqa: F401 - loaded here, read by the worker
    except Exception:  # noqa: BLE001 - a warm-up only: the opening loads them anyway
        pass
    try:
        from ..core.determinism import warm_up
        warm_up()
    except Exception:  # noqa: BLE001 - a warm-up only: the render loads it anyway
        pass


def context_menus_on_release(app):
    """A right click opens its menu once the button is up, on every system, as on Windows. Opened at the press (the
    other systems' default), the release of the same click fell on the menu and chose the entry under the pointer: a
    beta tester's right click on a block made a variant at once, no menu seen."""
    hints = app.styleHints()
    if hasattr(hints, "setContextMenuTrigger"):         # Qt 6.8 and later
        hints.setContextMenuTrigger(Qt.ContextMenuTrigger.Release)


#: the file every unexpected error is added to, in the application's own folder (beside its settings)
CRASH_LOG = "crashes.log"


def crash_log_file() -> Path:
    return drafts._base() / CRASH_LOG


def page_shown(w) -> str:
    """The page the window shows, in a few words for the crash log ("Inspect · Calibration · Full")."""
    try:
        if w is None or w.project is None:
            return "Home"
        page = ("Graph", "Inspect", "Post", "Report")[w.mode] if w.mode in (0, 1, 2, 3) else str(w.mode)
        s = w.s
        bits = [page, w.project.name]
        if s is not None and w.mode == 1:
            bits += [str(s.sel_step or ""), s.path.name if s.path is not None else ""]
        return " · ".join(b for b in bits if b)
    except Exception:  # noqa: BLE001 - the crash is written all the same
        return "?"


def log_crash(text: str, page: str = "") -> Path | None:
    """An unexpected error added to the crash log with its date, the program's version and the page shown, so that it
    can be read afterwards (the box shows it once). A disk that refuses it costs only the log."""
    from datetime import datetime
    try:
        f = crash_log_file()
        f.parent.mkdir(parents=True, exist_ok=True)
        with open(f, "a", encoding="utf-8") as out:
            out.write(f"===== {datetime.now():%Y-%m-%d %H:%M:%S} · {APP_NAME} {__version__} · {page}\n{text}\n")
        return f
    except OSError:
        return None


_crash_open = False                                     # the crash box is shown: a further error is only written


def show_error(t, v, tb, window=None):
    """The handler of an unexpected error: written to the crash log, shown in the crash box. An error raised while the
    box is open (a timer's, repeated) is written to the log only: the modal box was shown again over itself."""
    global _crash_open
    text = "".join(traceback.format_exception(t, v, tb))
    log_crash(text, page_shown(window))
    if _crash_open:
        return
    _crash_open = True
    try:
        from PySide6.QtWidgets import QDialog, QDialogButtonBox, QPlainTextEdit, QVBoxLayout
        box = QDialog(window)                           # the app's own colours, resizable, the details scroll
        box.setWindowTitle(APP_NAME)
        box.resize(820, 460)
        lay = QVBoxLayout(box)
        lay.addWidget(label(_("The program hit an unexpected error. The details below help to find it."), wrap=True))
        details = QPlainTextEdit(text)
        details.setReadOnly(True)
        details.setLineWrapMode(QPlainTextEdit.NoWrap)
        lay.addWidget(details, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok)
        buttons.accepted.connect(box.accept)
        lay.addWidget(buttons)
        box.exec()
    finally:
        _crash_open = False


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    f = prefs.settings_file()
    first = f is not None and not f.exists()
    prefs.load()
    if first:                                           # a first launch speaks the system's language
        prefs.set("language", prefs.system_language())
    try:
        templatefiles.import_old()                       # the templates kept in the settings become files, once
    except Exception:  # noqa: BLE001 - never stops the start
        pass
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app._gc = GuiGarbageCollector(app)                  # cycles collected on the GUI thread only (gcguard.py)
    context_menus_on_release(app)
    app.setApplicationName(APP_NAME)
    app.setWindowIcon(app_icon())
    if sys.platform == "win32":                         # the taskbar shows this program's icon, not Python's
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_NAME)
    app.setStyleSheet(QSS + EXTRA_QSS)
    apply_language(prefs.get("language"))

    shown = {}
    sys.excepthook = lambda t, v, tb: show_error(t, v, tb, shown.get("w"))
    threading.Thread(target=_warm_up, name="warm-up", daemon=True).start()
    w = Main()
    shown["w"] = w
    size_within(w, 1680, 1000)                          # a laptop: no taller than its screen (issue #44)
    w.showMaximized()
    if argv:
        w.open_project(argv[0])
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
