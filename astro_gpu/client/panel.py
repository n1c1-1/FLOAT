"""The panel of the selected block, on the right in Graph and Inspect.

One line per setting. What there is to know about a setting (its suggestion and why, its range, its use, a tip)
shows under the list when the setting is clicked or changed. When the block is shared by several workflows, the panel
says which ones a change goes to; a change that would throw away computed results offers Replace or Try as variant.
Blocks with several methods show them as cards: what each does, where it runs, how long on this machine. A Stars and
background block shows its layer's settings in Post (how the stars go back, the sliders): a change here is a change
there, and the other way round (``ProjectModel.set_post_layer``, ``postChanged``).

The settings come from the model's cache of the engine's ``describe`` (the worker fills it): the panel shows what it has
and builds itself again when the rest arrives. The ◇ methods and settings (not in the engine yet) show in Spec mode
only, disabled.

Issue #44: the section titles fold (``layout.Sections``); Alt-click keeps one open and closes the others; on a small window
the panel opens with one section at a time, and the ``layout.Dock`` of its page folds the whole panel to icons.

Classes: ``Panel``, its rows (``CompactRow``), the method cards (``MethodCard``, ``StackMethodCard`` with its
``InfoDot``), ``Details`` (what is known about the setting clicked) and ``ProjectForm`` (the Project block's form, in the
centre of Inspect, issue #89).
"""
from __future__ import annotations

import html
from pathlib import Path

from PySide6.QtCore import QEvent, QLocale, QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from .. import texts
from ..core import workflow as wfl
from . import prefs
from .blockdraft import owned
from .graphmodel import confirm_on
from .graphnode import STATE_WORD, block_state, block_title, kbase
from .i18n import _, all_workflows, hm, language, number, plural
from .names import shown as shown_name
from .icons import IconLabel, IconText, icon_only, set_icon
from .layout import Sections
from .model import NotInEngine, method_of, method_value, methods_of
from .settings import (DoubleSpinBox, RangeBar, SettingRow, decimals_shown, fmt, needed_stages, on_edited, selection_rule_text,
                       step_settings)
from .settings import CATALOG, catalog_key, resolve
from .settings import loading as settings_loading
from .widgets import ACCENT, BAD, NEW, OK, WARN, clear, hline, label, put_back, typed, wheel_scrolls

STATE_COLOR = {"done": "#5fbf7f", "pending": "#8b93a1", "stale": WARN, "running": ACCENT, "failed": BAD,
               "interrupted": WARN, "skipped": "#8b93a1"}
OPTIONAL_BLOCKS = ("debruitage", "etoiles", "deconv")
#: a value typed in a combination's Intensity goes to the draft once the typing pauses this long (no Enter needed)
TYPED_PAUSE_MS = 700
EDITOR_W = 104                      # every editor of a row has this width...
BACK_W = 22                         # ...then the unit column, then the ↺ button (its room kept when hidden)
UNIT_MAX = 76                       # a longer unit wraps on two lines


def kv(rows, pad=14) -> QLabel:
    """Two columns of text: a name and its value."""
    html = "<table cellspacing='0' cellpadding='3'>" + "".join(
        f"<tr><td style='color:#8b93a1; padding-right:{pad}px' valign='top'>{k}</td><td>{v}</td></tr>"
        for k, v in rows) + "</table>"
    lb = QLabel(html)
    lb.setTextFormat(Qt.RichText)
    lb.setWordWrap(True)
    return lb


def unit_column(units) -> int:
    """The width of the unit column of a panel: its longest unit (a longer one than UNIT_MAX wraps), 0 without any.
    The same width on every row puts every editor at the same x."""
    units = [u for u in units if u]
    if not units:
        return 0
    probe = label("", "small")
    probe.ensurePolished()
    return min(UNIT_MAX, max(probe.fontMetrics().horizontalAdvance(u) for u in units) + 6)


def unit_label(text: str, width: int) -> QLabel:
    u = label(text or "", "small")
    u.setFixedWidth(width)
    u.ensurePolished()
    u.setWordWrap(bool(text) and u.fontMetrics().horizontalAdvance(text) > width)
    u.setToolTip(text or "")
    return u


def name_label(text: str) -> QLabel:
    """The name of a setting: on two lines when the row has no room for it (long French names), never cut."""
    n = QLabel(text)
    n.setWordWrap(True)
    return n


def retain(w: QWidget, shown: bool) -> QWidget:
    """Hidden, the widget keeps its room, so that the columns after it do not move."""
    sp = w.sizePolicy()
    sp.setRetainSizeWhenHidden(True)
    w.setSizePolicy(sp)
    if not shown or w.parentWidget() is not None:  # shown without a parent yet, it would open as a window of its
        w.setVisible(shown)                         # own for a moment and close the menu open (Stacking's, 2nd round)
    return w


def spec_mark(row_layout, new):
    """The ◇ mark of what the engine does not have yet: only in Spec mode."""
    if new and prefs.spec():
        mark = QLabel("◇")
        mark.setStyleSheet(f"color: {NEW};")
        mark.setToolTip(_("Not in the engine yet"))
        row_layout.addWidget(mark)


class CommentEdit(QPlainTextEdit):
    """Several lines typed: applied when the focus leaves, as a field's Enter (the panel is not built again under it)."""
    finished = Signal(str)

    def __init__(self, text: str, parent=None):
        super().__init__(text, parent)
        self.setMaximumHeight(120)
        self.setPlaceholderText(_("Notes on this project"))
        self.setStyleSheet("QPlainTextEdit { background: #15171c; border: 1px solid #353b47; border-radius: 4px; }")

    def focusOutEvent(self, e):                                       # noqa: N802
        self.finished.emit(self.toPlainText())
        super().focusOutEvent(e)


# ---------------------------------------------------------------------------------------------- the Project block
#: what the target field's dot says (``ProjectModel.target_state``): green known, orange unknown here, grey empty
TARGET_DOTS = {"known": OK, "unknown": WARN, "empty": "#6b7382"}
#: how complete the block is (``ProjectModel.project_state``, issue #89): the colour of the block and of its line
PROJECT_COLOURS = {"none": BAD, "partial": WARN, "complete": OK}
#: what is known of the capture, kept with the target: (key, name, unit, tooltip)
CAPTURE = (("ra", "RA", "°", "The target's right ascension, when the catalogues here do not know it"),
           ("dec", "Dec", "°", "The target's declination, when the catalogues here do not know it"),
           ("focal_mm", "Focal length", "mm", "The focal length of the instrument: Astrometry starts from it"),
           ("pixel_um", "Pixel size", "µm", "The size of the camera's pixels: Astrometry starts from it"))
#: the shooting details the files do not say, in ``ACQUISITION``'s order: (key, name, tooltip)
SHOOTING = (("instrument", "Instrument", "The telescope or lens, as the Report and the text to paste give it"),
            ("mount", "Mount", "The mount, as the Report gives it"),
            ("filter", "Filter", "The filter in front of the camera, as the Report gives it"),
            ("location", "Location", "Where the frames were taken, as the Report gives it"),
            ("date", "Date", "The night of the shooting: the Report takes it from here, never from the camera's clock"))


def capture_text(t, key: str) -> str:
    return "" if getattr(t, key) is None else f"{getattr(t, key):g}"


def capture_typed(s, key: str, ed: QLineEdit):
    """A capture value typed (a decimal comma taken as a point); what is not a number is left as typed, not applied."""
    text = ed.text().replace(",", ".").strip()
    try:
        value = float(text) if text else None
    except ValueError:
        return
    if value != getattr(s.p.target, key):
        s.set_target_values(**{key: value})


def project_state_line(ps) -> QLabel:
    """What the Project block misses to be complete, in its colour (issue #89)."""
    lb = label("", wrap=True)
    set_project_state(lb, ps)
    lb.setToolTip(_("Red: no target; orange: shooting details missing; green: complete"))
    return lb


def set_project_state(lb: QLabel, ps):
    lb.setText("● " + ps.line)
    lb.setStyleSheet(f"color: {PROJECT_COLOURS[ps.level]}; font-weight: 600;")


class ProjectForm(QScrollArea):
    """The Project block's form, in the centre of Inspect (issue #89): its name, its target (its state as in its panel),
    the capture data, the shooting details the Report reads (the same values: one place in the project, the Report's
    fields and these stay in step) and the comments; at its top, in one line, what is missing for the block to be
    complete. A field applies at Enter or when it is left, as the panel's, through the model's setters (Undo, Save).
    Built once while it is shown: ``load`` puts the project's values back in the fields not being typed in, never
    building them again under the user's fingers, and a field writes only what the user changed in it (issue #131: the
    Report edits the same values). It scrolls on a small window."""

    WIDTH = 640                                          # the form's column, at most
    NAME_W = 140                                         # the column of the fields' names

    def __init__(self, project, parent=None):
        super().__init__(parent)
        self.s = s = project
        self._given: dict = {}                           # {field: the text ``load`` last gave it} (``put_back``)
        self.setObjectName("projectForm")
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setStyleSheet("QScrollArea#projectForm { background: transparent; } "
                           "QScrollArea#projectForm > QWidget > QWidget { background: transparent; }")
        host = QWidget()
        outer = QHBoxLayout(host)
        outer.setContentsMargins(16, 12, 16, 16)
        col = QWidget()                                  # centred, as wide as the room up to WIDTH
        col.setMaximumWidth(self.WIDTH)
        outer.addStretch(1)
        outer.addWidget(col, 100)
        outer.addStretch(1)
        self.v = v = QVBoxLayout(col)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(6)
        self.state = project_state_line(s.project_state())
        v.addWidget(self.state)
        form = self._form(_("Project"))
        self.name = self._field(form, _("Name"), _("The project's name: the top bar, the window's title and Home show it; "
                                                   "its folder keeps its own"))
        self.name.editingFinished.connect(self._name_typed)
        row = QHBoxLayout()
        self.dot = QLabel("●")
        row.addWidget(self.dot)
        self.target = QLineEdit()
        self.target.setToolTip(_("The object photographed: Astrometry starts from it, the Report takes it as its title"))
        self.target.editingFinished.connect(lambda: typed(self.target, self._given) and s.set_target_name(self.target.text()))
        row.addWidget(self.target, 1)
        form.addRow(self._name(_("Target")), row)
        under = QVBoxLayout()                            # what the target's state says, under its field
        under.setSpacing(4)
        self.note = label("", "small", wrap=True)
        under.addWidget(self.note)
        self.replace = QPushButton()
        self.replace.setToolTip(_("The object the solved field shows, in place of the target typed"))
        self.replace.clicked.connect(lambda: s.set_target_name(s.target_state().replace))
        under.addWidget(self.replace, 0, Qt.AlignLeft)
        form.addRow("", under)
        # what Astrometry starts from (the panel's Capture): named by its use, not "Prise de vue" next to the "Fiche de
        # prise de vue" below it in French
        form = self._form(_("Astrometry"))
        self.capture: dict[str, QLineEdit] = {}
        for key, word, unit, tip in CAPTURE:
            row = QHBoxLayout()
            e = QLineEdit()
            e.setPlaceholderText(_("optional"))
            e.setToolTip(_(tip))
            e.setFixedWidth(140)
            e.editingFinished.connect(lambda k=key, x=e: typed(x, self._given) and capture_typed(s, k, x))
            row.addWidget(e)
            row.addWidget(label(unit, "dim"))
            row.addStretch(1)
            form.addRow(self._name(_(word)), row)
            self.capture[key] = e
        form = self._form(_("Shooting details"))
        form.addRow(label(_("What the files do not say. Kept in the project."), "small", wrap=True))
        self.shooting: dict[str, QLineEdit] = {}
        for key, word, tip in SHOOTING:
            self.shooting[key] = e = self._field(form, _(word), _(tip))
            e.editingFinished.connect(lambda k=key, x=e: typed(x, self._given) and s.set_shooting_detail(k, x.text()))
        self._form(_("Comments"))
        self.comment = CommentEdit("")
        self.comment.setToolTip(_("Notes on this project"))
        self.comment.finished.connect(lambda text: typed(self.comment, self._given) and s.set_description(text))
        v.addWidget(self.comment)
        v.addStretch(1)
        self.setWidget(host)
        self.load()

    def _form(self, title: str) -> QFormLayout:
        """A section: its title as the panel's, then its labelled rows."""
        t = label(title)
        t.setStyleSheet("color: #aab2bf; font-weight: 600; margin-top: 10px; margin-bottom: 2px;")
        self.v.addWidget(t)
        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(6)
        self.v.addLayout(form)
        return form

    def _name(self, text: str) -> QLabel:
        """A field's name, all of one width: the fields of every section start at the same x."""
        n = label(text, "dim")
        n.setFixedWidth(self.NAME_W)
        return n

    def _field(self, form: QFormLayout, name: str, tip: str) -> QLineEdit:
        e = QLineEdit()
        e.setToolTip(tip)
        form.addRow(self._name(name), e)
        return e

    def _name_typed(self):
        if not typed(self.name, self._given):
            return
        if not self.s.set_project_name(self.name.text()):    # emptied: the name it had comes back
            self.name.setText(self.s.name)

    def load(self):
        """The project's values in the fields (not in the one being typed in: the one the cursor merely sits in takes
        them, issue #131), the target's state and what is missing."""
        s = self.s
        t, st = s.p.target, s.target_state()
        values = [(self.name, s.name), (self.target, t.name or "")] + \
            [(self.capture[k], capture_text(t, k)) for k in self.capture] + \
            [(self.shooting[k], s.p.acquisition.get(k, "")) for k in self.shooting] + [(self.comment, s.p.description or "")]
        for ed, text in values:
            put_back(ed, text, self._given)
        self.target.setPlaceholderText(st.name or "NGC 7000")
        self.dot.setStyleSheet(f"color: {TARGET_DOTS[st.dot]}; font-size: 13pt;")
        self.note.setText(st.note)
        self.replace.setText(_("Replace by {name}").format(name=st.replace))
        self.replace.setVisible(bool(st.replace))
        set_project_state(self.state, s.project_state())


class CompactRow(SettingRow):
    """A setting on one line: name, value, back to the suggestion."""
    focused = Signal(dict)

    def __init__(self, r: dict, unit_w: int | None = None, parent=None):
        QFrame.__init__(self, parent)
        self.r = r
        if unit_w is None:
            unit_w = unit_column([r.get("unit")])
        self.setObjectName("row")
        self.setStyleSheet("QFrame#row { background: transparent; border-radius: 4px; }"
                           "QFrame#row:hover { background: #20242c; } QLabel { background: transparent; }")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(2)
        h = QHBoxLayout()
        h.setContentsMargins(4, 2, 2, 2)
        h.setSpacing(6)
        outer.addLayout(h)
        name = name_label(r["label"])
        name.setStyleSheet(f"color: {WARN};" if r["changed"] else "")
        h.addWidget(name, 1)
        spec_mark(h, r["kind"] == "new")
        ed = self._editor()
        self.editor = ed                                # the panel gives it the focus back after a rebuild (#24)
        back = r["changed"] and not r.get("locked") and not r.get("off_why")
        if r.get("off_why"):                            # acts on nothing here: greyed, its reason on hover
            name.setEnabled(False)
        if isinstance(ed, QComboBox):                 # a choice: its own line, full width, never truncated
            ed.setToolTip(ed.currentText() if ed.isEnabled() else ed.toolTip())
            line = QHBoxLayout()
            line.setContentsMargins(4, 0, 2, 4)
            line.addWidget(ed, 1)
            line.addWidget(self._back(r, back))
            outer.addLayout(line)
            self.setToolTip(r.get("off_why") or r.get("help") or "")
            return
        ed.setFixedWidth(EDITOR_W)
        h.addWidget(ed)
        h.addWidget(unit_label(r.get("unit") or "", unit_w))
        h.addWidget(self._back(r, back))
        self.setToolTip(r.get("off_why") or r.get("help") or "")

    def _back(self, r, shown: bool) -> QPushButton:
        rb = icon_only(QPushButton(), "reset", _("Back to the suggested value: {v}").format(
            v=fmt(r["suggested"], r["type"], r.get("choices"))), 16, box=BACK_W)
        rb.clicked.connect(lambda: self.changed.emit(self.r, None))
        return retain(rb, shown)

    def mousePressEvent(self, e):                       # noqa: N802 - Qt's name
        self.focused.emit(self.r)
        super().mousePressEvent(e)


def durations_text(times, here: str, estimated: bool = False) -> str:
    """The duration of a method on each device it runs on, as rich text: "GPU ≈ 8 min · CPU ≈ 23 h", the device this
    machine uses in bold. ``times``: {"gpu"|"cpu": (seconds, measured)}, or None while the worker has not read them.
    ``estimated``: every figure is an estimate (the spec's methods the engine does not have yet)."""
    if times is None:
        return "…"
    parts = []
    here = here if here in times else "cpu"                  # a method that only runs on the CPU runs there
    for dev in ("gpu", "cpu"):
        if dev not in times:
            continue
        sec, measured = times[dev]
        d = hm(sec)
        t = html.escape(f"{_(dev.upper())} {'' if (measured and not estimated) or d.startswith('≤') else '≈ '}{d}")
        parts.append(f"<b style='color:#e6edf7'>{t}</b>" if dev == here else t)
    return " · ".join(parts)


class MethodCard(QFrame):
    """One way of computing a block: its name, what it does, how long it takes on each device it runs on (the device
    this machine uses in bold). ``times``: see ``durations_text``; ``here``: "gpu" or "cpu"."""
    clicked = Signal()

    def __init__(self, m, on, ok, times, here, why="", parent=None):
        super().__init__(parent)
        self.ok, self.on = ok, on
        self.setObjectName("meth")
        self.setCursor(Qt.PointingHandCursor if ok and not on else Qt.ArrowCursor)
        border = ACCENT if on else "#353b47"
        self.setStyleSheet(f"QFrame#meth {{ background: {'#2b3446' if on else '#20242c'}; border: 1px solid "
                           f"{border}; border-radius: 6px; }} QLabel {{ background: transparent; }}")
        v = QVBoxLayout(self)
        v.setContentsMargins(10, 6, 10, 6)
        v.setSpacing(1)
        n = IconText("radio_on" if on else "radio_off", _(m["name"]), "selected" if on else "dim")
        n.label.setStyleSheet("font-weight: 600;" + ("" if ok else " color: #6b7280;"))
        v.addWidget(n)
        top = QHBoxLayout()
        top.setSpacing(6)
        spec_mark(top, m.get("new"))
        d = label(durations_text(times, here, bool(m.get("new"))), "small", wrap=True)
        d.setTextFormat(Qt.RichText)
        d.setToolTip(_("Duration on each device; in bold, the one this machine uses · ≈ an estimate"))
        top.addWidget(d, 1)
        v.addLayout(top)
        v.addWidget(label(_(m["what"]), "small", wrap=True))
        if why:
            v.addWidget(label(why, "warn", wrap=True))
            if not ok:
                self.setToolTip(why)                    # greyed: its reason on hover too

    def mousePressEvent(self, e):                       # noqa: N802 - Qt's name
        if self.ok:
            self.clicked.emit()


class InfoDot(IconLabel):
    """A small "i" in a circle: what it is about shows in its tooltip."""

    def __init__(self, tip: str, parent=None):
        super().__init__("info", 16, "dim", parent=parent)
        self.setObjectName("infodot")
        self.setToolTip(tip)
        self.setCursor(Qt.WhatsThisCursor)


class StackMethodCard(QFrame):
    """A stacking method: its name, what it does; when the engine chose it, a discreet "Automatic" outline in the accent
    colour, with an "i" whose tooltip says why. ``clicked`` asks for this method."""
    clicked = Signal()

    def __init__(self, key: str, on: bool, recommended: bool = False, why: str = "", enabled: bool = True,
                 parent=None):
        super().__init__(parent)
        from .settings import method_text
        self.key, self.on, self.recommended, self.ok = key, on, recommended, enabled and not on
        self.setObjectName("meth")
        self.setCursor(Qt.PointingHandCursor if self.ok else Qt.ArrowCursor)
        border = ACCENT if on else "#353b47"
        self.setStyleSheet(f"QFrame#meth {{ background: {'#2b3446' if on else '#20242c'}; border: 1px solid "
                           f"{border}; border-radius: 6px; }} QLabel {{ background: transparent; }}")
        name, what = method_text(key)
        v = QVBoxLayout(self)
        v.setContentsMargins(10, 6, 10, 6)
        v.setSpacing(2)
        top = QHBoxLayout()
        top.setSpacing(6)
        n = IconText("radio_on" if on else "radio_off", name, "selected" if on else "dim")
        n.label.setWordWrap(False)
        n.label.setStyleSheet("font-weight: 600;" + ("" if enabled else " color: #6b7280;"))
        top.addWidget(n)
        top.addStretch(1)
        self.tag = self.info = None
        if recommended:
            self.tag = QLabel(_("Automatic"))
            self.tag.setObjectName("rec")
            self.tag.setStyleSheet(f"QLabel#rec {{ color: {ACCENT}; border: 1px solid {ACCENT}; border-radius: 8px; "
                                   "padding: 0px 7px; font-size: 8.5pt; }")
            top.addWidget(self.tag)
            if why:
                self.info = InfoDot(why)
                top.addWidget(self.info)
        v.addLayout(top)
        if what:
            v.addWidget(label(what, "small", wrap=True))

    def mousePressEvent(self, e):                       # noqa: N802 - Qt's name
        if self.ok:
            self.clicked.emit()


class Details(QFrame):
    """Everything about one setting."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("det")
        self.setStyleSheet("QFrame#det { background: #191c22; border-top: 1px solid #2a2f38; } "
                           "QLabel { background: transparent; }")
        self.v = QVBoxLayout(self)
        self.v.setContentsMargins(12, 10, 12, 10)
        self.v.setSpacing(4)
        self.hide()

    def show_setting(self, r):
        clear(self.v)
        self.v.addWidget(label(r["label"], "h2"))
        if r["type"] in ("int", "float") and r.get("min") is not None and r.get("max") is not None:
            self.v.addWidget(RangeBar(r["min"], r["max"], r["suggested"], r["value"]))
        sug = fmt(r["suggested"], r["type"], r.get("choices"))
        self.v.addWidget(label(_("Suggested: {v}").format(v=sug) + (f" · {r['reason']}" if r.get("reason") else ""),
                               "reason", wrap=True))
        if r.get("help"):
            self.v.addWidget(label(r["help"], "small", wrap=True))
        if r.get("tip"):
            t = label(r["tip"], "small", wrap=True)
            t.setStyleSheet("color: #b9c2cf; font-size: 9pt;")
            self.v.addWidget(t)
        if r.get("drift"):
            self.v.addWidget(label(_("The current result used {v}: the suggested value changed since.").format(
                v=fmt(r.get("result_value"), r["type"], r.get("choices"))), "warn", wrap=True))
        if r.get("locked"):
            self.v.addWidget(label(_("Set by the options of the workflow."), "small", wrap=True))
        if r.get("off_why"):
            self.v.addWidget(label(r["off_why"], "warn", wrap=True))
        if r["kind"] == "new" and prefs.spec():
            self.v.addWidget(label("◇ " + _("Not in the engine yet."), "small"))
        self.show()


class KindDrop(QObject):
    """Files or folders from the file explorer dropped on a Session's kind row (Lights, Darks...): given to ``take``;
    the row is outlined while they are dragged over it."""

    def __init__(self, row, take):
        super().__init__(row)
        self.row, self.take, self.style = row, take, row.styleSheet()
        row.setAcceptDrops(True)
        row.installEventFilter(self)

    def _hot(self, on: bool):
        self.row.setStyleSheet(self.style + (f" QLabel#sectiontitle {{ background: #2b3446; border: 1px dashed {ACCENT};"
                                             " border-radius: 4px; }" if on else ""))

    def eventFilter(self, obj, e):                                    # noqa: N802 - Qt's name
        t = e.type()
        if t in (QEvent.DragEnter, QEvent.DragMove) and e.mimeData().hasUrls() and \
                any(u.isLocalFile() for u in e.mimeData().urls()):
            e.acceptProposedAction()
            if t == QEvent.DragEnter:
                self._hot(True)
            return True
        if t == QEvent.DragLeave:
            self._hot(False)
            return True
        if t == QEvent.Drop:
            self._hot(False)
            paths = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
            if paths:
                e.acceptProposedAction()
                QTimer.singleShot(0, lambda: self.take(paths))    # the panel may be built again by what it adds
            return True
        return False


#: a block of the combination family with nothing wired into it: why its Adjust is greyed
ADJUST_UNWIRED = "Wire its inputs first: Adjust shows them combined"
#: the H-beta share of a combination whose colours are made per filter: why it is greyed (stages/combine.output_matrix)
HBETA_PER_FILTER = ("Only with Colours Measured: in Per filter each filter takes the colour of its wavelength (Rector "
                    "et al. 2007), the H-alpha red, with no H-beta share")
#: a Color block after a combination whose colours are made per filter (stages/color.PER_FILTER): why its settings are
#: greyed
COLOR_PER_FILTER = ("No effect here: the combination before this block makes its colours per filter, from the filters' "
                    "curves and hues, so this block balances nothing. Set the combination's Colours to Measured "
                    "(Adjust on the combination) to calibrate the colours here")


class Panel(QWidget):
    changed = Signal()                  # a setting changed (the window rebuilds the graph)
    openTune = Signal()                 # "Browse frames" and the like
    openPost = Signal()
    addSession = Signal()
    renamed = Signal(int, str)
    openLayer = Signal(int)             # Open in Post (a Post layer's id)
    removeTool = Signal()
    variantMade = Signal(int, int)      # new workflow, the one it is a variant of
    toast = Signal(str)                 # a word to say (what came with a change, why it was refused)
    cutToggled = Signal()               # the block's switch: cut it, or restore it (issue #43)
    recompute = Signal()                # Recompute: the block shown, its result of an earlier version
    selectBlock = Signal(str)           # a greyed block's reason: select the block that was cut
    restoreBlock = Signal(str)          # a greyed block's panel: restore the block that was cut
    sectionsChanged = Signal()          # its sections were built (issue #44: the strip of icons follows)
    draftChanged = Signal()             # the block's draft changed, was applied, made a variant or reset

    def __init__(self, project, steps=None, tune=False, parent=None):
        super().__init__(parent)
        self.s, self.steps, self.tune = project, steps, tune
        self.corner = None                         # the » button that folds the panel (its page's, issue #44)
        self.drop_files = None                     # (session id, kind, paths): files dropped on a Session's kind row
        self.expert = False
        self.focus_key = None
        self.node = None
        self._unit_w = 0                    # the unit column of the rows shown
        self.setObjectName("panel")
        self.setFixedWidth(390)
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        head = QWidget()
        self.hv = QVBoxLayout(head)
        self.hv.setContentsMargins(14, 12, 14, 8)
        self.hv.setSpacing(6)
        v.addWidget(head)
        v.addWidget(hline())
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._sc = sc
        host = QWidget()
        self.bv = QVBoxLayout(host)
        self.bv.setContentsMargins(10, 8, 10, 8)
        self.bv.setSpacing(1)
        sc.setWidget(host)
        self.folds = Sections(self.bv, sc)              # its section titles fold (issue #44)
        v.addWidget(sc, 1)
        self.details = Details()
        v.addWidget(self.details)
        self.bar = None                                 # the draft bar shown (blockdraft.DraftBar), in the header
        self._later = QTimer(self)
        self._later.setSingleShot(True)
        self._later.setInterval(0)
        self._later.timeout.connect(self._rebuild)
        project.paramsChanged.connect(self._params_arrived)
        if hasattr(project, "postChanged"):
            project.postChanged.connect(self._post_changed)
        for sig in (project.selectionChanged, project.readyChanged):
            sig.connect(self._again)
        if hasattr(project, "draftChanged"):             # the draft's step undone or redone by the window
            project.draftChanged.connect(self._again)

    def _again(self, *_a):
        """What the worker was asked for arrived: build the panel again (once, whatever the count of answers)."""
        if self.node is not None:
            self._later.start()

    def _post_changed(self, source):
        """Post changed the composition: a Stars and background block shown here shows it (not while one of its
        sliders is held, nor for a change made here)."""
        if source is not self and self.node is not None and self.node.key == "composition":
            self._later.start()

    def _params_arrived(self, wid: int, stage: str):
        """Settings arrived: only the panel that shows them builds itself again."""
        node = self.node
        if node is None or node.key in ("sources", "final", "composition") or not node.paths:
            return
        if any(q.pid == wid for q in node.paths) and stage in needed_stages(self.s, node.paths[0], node.ref):
            self._later.start()

    def _rebuild(self):
        """Not while a setting is being typed: the editor would go away under the user's fingers."""
        fw = QApplication.focusWidget()
        if fw is not None and self.isAncestorOf(fw) and (isinstance(fw, QPlainTextEdit) or (
                isinstance(fw, QLineEdit | QAbstractSpinBox) and getattr(self, "_typing", False))):
            self._later.start(400)
            return
        self._typing = False                             # typed and applied (Enter): the field keeps its focus, the
        self.refresh(self.node)                          # panel shows what it made (a draft's bar, for one)

    # ------------------------------------------------------------ build
    def refresh(self, node):
        # issue #24: built again at each change; the same block keeps its scroll and the setting being edited keeps
        # the focus (it was lost after Enter or Tab in a number field)
        same = (node is not None and self.node is not None and node.key == self.node.key
                and [q.pid for q in node.paths] == [q.pid for q in self.node.paths])
        fw = QApplication.focusWidget()
        had_focus = fw is not None and self.isAncestorOf(fw)
        if same and had_focus and getattr(self, "_typing", False):
            self.node = node                             # a field is being typed in (edited, not yet applied): built
            self._later.start(400)                       # again after it, never under the user's fingers
            return
        self._typing = False
        scroll = self._sc.verticalScrollBar().value() if same else 0
        self._refresh(node)
        self._finish_sections()
        wheel_scrolls(self, self._sc)                    # the wheel scrolls the panel, not the list under the cursor
        for ed in self.findChildren(QLineEdit):          # what the user types (not what a build puts in) until applied
            ed.textEdited.connect(self._typed, Qt.UniqueConnection)
            ed.editingFinished.connect(self._applied, Qt.UniqueConnection)
        if same:
            # the scroll area as context, never the panel in the lambda: a panel closed meanwhile is not kept with its
            # model (GUI exploration 4: every closed project stayed in memory)
            QTimer.singleShot(0, self._sc, lambda v=scroll, sb=self._sc.verticalScrollBar(): sb.setValue(v))  # noqa: B008
            if had_focus and self.focus_key is not None:
                shown = [self.bv.itemAt(i).widget() for i in range(self.bv.count())]   # not the rows going away
                row = next((r for r in shown if isinstance(r, CompactRow) and r.r.get("key") == self.focus_key), None)
                ed = getattr(row, "editor", None)
                if ed is not None and ed.isEnabled():
                    QTimer.singleShot(0, ed.setFocus)

    def _typed(self, *_a):
        self._typing = True

    def _applied(self):
        self._typing = False

    def _refresh(self, node):
        clear(self.hv)
        clear(self.bv)
        self.bar = None
        self._bar_at = None                             # (a panel without its place: at the end of its header)
        self.folds.reset()
        self.details.hide()
        if node is not None and not self._alive(node):     # its block went away (Ctrl+Z, a removal): the page gives
            node = None                                     # the panel the block selected now
        self.node = node
        if node is None:
            return
        k = node.key
        if k == "project":
            self.project_panel()
        elif k == "session" or (k == "sources" and len(self.s.sessions) == 1):      # #48: even empty, its lists
            self.session_panel(node.sid if node.sid is not None else self.s.sessions[0]["id"])
        elif k == "sources" and self.s.sources_loaded and self.s.stack_mode == "together":
            self.all_nights()
        elif k == "sources":
            self.sources()
        elif k == "image":
            self.image_panel(node)
        elif k == "fusion":
            self.fusion_panel(node)
        elif node.cut or node.grey:
            self.cut_panel(node)
        elif k == "final":
            self.hv.addWidget(label(_("Post"), "h1"))
            from .post3 import tr_name
            rows = []
            for name, pid in self.s.block_map.post_layers:
                q = self.s.view(pid) if pid is not None else None
                if q is None:
                    rows.append((html.escape(tr_name(name, True)), _("image")))
                    continue
                src = _("from {block}").format(block=block_title(q, q.end)) if q.end else ""
                st = self.output_word(q)                           # the graph's state of its last block (BlockMap)
                rows.append((html.escape(tr_name(name)), " · ".join(x for x in (st, src) if x)))
            if rows:
                self.bv.addWidget(self.group_title(_("Layers")))
                self.bv.addWidget(kv(rows, pad=10))
                self.bv.addSpacing(8)
                b = QPushButton(_("Open Post"))
                b.setObjectName("primary")
                if not any(q.rendered for q in self.s.paths):   # opened as its double-click does (2nd round): Post
                    b.setToolTip(_("Nothing computed yet: Post lists the layers to come"))   # lists them

                b.clicked.connect(self.openPost.emit)
                self.bv.addWidget(b, 0, Qt.AlignLeft)
            else:                                         # no layer left: what makes one (control round)
                self.bv.addWidget(label(_("No layer: a block's image becomes one by “To Post” in its menu, or by "
                                          "pulling its ● onto Post."), "dim", wrap=True))
            self.bv.addStretch(1)
        elif k == "composition":
            self.composition(node)
        else:
            self.block(node)
        if node.paths and k not in ("project", "sources", "final"):    # every block's draft: its bar at the foot
            self.draft_bar(node, self.s.path if self.s.path in node.paths else node.paths[0])

    def _alive(self, node) -> bool:
        """Whether a block shown is still in the project: its session and its workflows (GUI exploration 1.6)."""
        if node.key in ("sources", "final", "project"):
            return True
        if node.sid is not None and node.sid not in {x["id"] for x in self.s.sessions}:
            return False
        if node.key == "session":
            return True
        if node.key == "composition" and not node.paths:  # a Combine layers placed on its own: alive while on the graph
            try:
                return self.s.block_map.block_of(node) is not None
            except AttributeError:
                return False
        alive = {q.pid for q in self.s.paths}
        return bool(node.paths) and all(q.pid in alive for q in node.paths)

    PART_WORDS = {"starless": "starless image", "stars": "stars alone"}

    def shown_name(self, q) -> str:
        """A workflow's name as the graph shows it (a combination's: its block's title, model.shown_title)."""
        try:
            return self.s.shown_title(q.pid) or q.name
        except AttributeError:                            # a stand-in model: its name
            return q.name

    def wired_text(self, pid, tip: str, part: str | None = None) -> QLabel:
        """What a wire of the graph chooses, shown read-only (the owner's rule: it is chosen with the wires, never in
        the panel): the workflow it reads (and which of its images), or "not wired" in dim text; the tooltip says
        where it is chosen."""
        q = self.s.view(pid) if pid is not None else None
        if q is None:
            lb = label(_("not wired"), "dim", wrap=True)
        else:
            words = _(self.PART_WORDS[part]) if part in self.PART_WORDS else ""
            lb = label(html.escape(" · ".join(x for x in (self.shown_name(q), words) if x)), None, wrap=True)
        lb.setObjectName("wired")
        lb.setToolTip(tip + "\n" + _("Chosen by its wire on the graph, or in the Table view"))
        return lb

    def wired_row(self, name: str, pid, tip: str, part: str | None = None) -> QHBoxLayout:
        """One input and what is wired into it: its name in bold, then ``wired_text``."""
        row = QHBoxLayout()
        row.setSpacing(10)                                 # the input's name apart from its text (#27)
        row.addWidget(label(f"<b>{html.escape(name)}</b>", None), 0)
        row.addWidget(self.wired_text(pid, tip, part), 1)
        return row

    def reference_row(self, node):
        """Align on: the workflow whose image it brings this one onto (its reference), as its wire on the graph
        chooses it."""
        s = self.s
        p = node.paths[0]
        self.bv.addLayout(self.wired_row(_("Aligned on"), s.align_reference(p),
                                         _("The workflow whose image this one is brought onto: it takes its size and "
                                           "framing")))

    def project_panel(self):
        """The Project block: what it misses to be complete, the target and what is known of the capture, the comments;
        in Graph, the way to its whole form in Inspect (issue #89)."""
        s = self.s
        t, st = s.p.target, s.target_state()
        self.hv.addWidget(label(s.name, "h1"))
        self.hv.addWidget(project_state_line(s.project_state()))
        if not self.tune:
            b = QPushButton(_("Open form"))
            b.setToolTip(_("Opens the block in Inspect: its name, its target and the shooting details the Report reads"))
            b.clicked.connect(self.openTune.emit)
            self.hv.addWidget(b, 0, Qt.AlignLeft)
        self.bv.addWidget(self.group_title(_("Target")))
        row = QHBoxLayout()
        dot = QLabel("●")
        dot.setStyleSheet(f"color: {TARGET_DOTS[st.dot]}; font-size: 13pt;")
        row.addWidget(dot)
        ed = QLineEdit(t.name or "")
        ed.setPlaceholderText(st.name or "NGC 7000")
        ed.editingFinished.connect(lambda: s.set_target_name(ed.text()))
        row.addWidget(ed, 1)
        self.bv.addLayout(row)
        self.bv.addWidget(label(st.note, "small", wrap=True))
        if st.replace:
            b = QPushButton(_("Replace by {name}").format(name=st.replace))
            b.clicked.connect(lambda: s.set_target_name(st.replace))
            self.bv.addWidget(b, 0, Qt.AlignLeft)
        self.bv.addWidget(self.group_title(_("Astrometry")))
        for key, word, unit, tip in CAPTURE:
            row = QHBoxLayout()
            row.addWidget(label(_(word), "dim"), 1)
            e = QLineEdit(capture_text(t, key))
            e.setPlaceholderText(_("optional"))
            e.setToolTip(_(tip))
            e.setFixedWidth(110)
            e.editingFinished.connect(lambda k=key, x=e: capture_typed(s, k, x))
            row.addWidget(e)
            u = label(unit, "dim")
            u.setFixedWidth(22)
            row.addWidget(u)
            self.bv.addLayout(row)
        self.bv.addWidget(self.group_title(_("Comments")))
        note = CommentEdit(s.p.description or "")
        note.finished.connect(s.set_description)
        self.bv.addWidget(note)
        self.bv.addStretch(1)

    def sources(self):
        s = self.s
        self.hv.addWidget(label(_("Frames"), "h1"))
        if not s.sources_loaded:
            b = QPushButton(_("Open frames"))
            b.setObjectName("primary")
            b.clicked.connect(self.openTune.emit)
            self.bv.addWidget(b, 0, Qt.AlignLeft)
            self.bv.addStretch(1)
            return
        self.bv.addWidget(self.group_title(_("Sessions")))
        for ses in s.sessions:
            darks = str(ses["darks"]) if ses["darks"] else _("none")
            self.bv.addWidget(kv([(html.escape(ses["night"]), _("{lights} lights · {flats} flats · darks: {darks}").format(
                lights=ses["lights"], flats=ses["flats"], darks=darks))], pad=10))
            if ses.get("rotation"):
                self.bv.addWidget(label(_("Camera rotated {deg}°: own flats").format(
                    deg=number(ses["rotation"])), "warn", wrap=True))
        self.bv.addSpacing(6)
        self.bv.addWidget(kv([(_("Excluded by hand"), str(len(s.frames_excluded))),
                              (_("Stacking"), _("all sessions together") if s.stack_mode == "together" else
                               _("one stack per session"))]))
        self.bv.addSpacing(8)
        row = QHBoxLayout()
        if not self.tune:
            b = QPushButton(_("Open frames"))
            b.clicked.connect(self.openTune.emit)
            row.addWidget(b)
        a = QPushButton(_("Add session…"))
        a.clicked.connect(self.addSession.emit)
        row.addWidget(a)
        row.addStretch(1)
        self.bv.addLayout(row)
        self.bv.addStretch(1)

    # ------------------------------------------------------------ issue #43: sessions, cut blocks, image source
    KIND_TITLES = (("lights", "Lights"), ("darks", "Darks"), ("flats", "Flats"), ("bias", "Bias"),
                   ("flat_darks", "Dark flats"))       # one name everywhere, as the import's (#49)

    def name_edited(self, ed, old: str, pid: int | None = None, sid: int | None = None):
        """A workflow's or a session's name typed in the panel (GUI exploration 2, decision 8): an empty name, or
        another's, is refused with the reason, the old one back in the field."""
        t = ed.text().strip()
        gone = (sid is not None and sid not in [x.id for x in self.s.p.sessions]) or \
            (pid is not None and self.s.view(pid) is None)
        if t == old or gone:                              # its session or workflow went (Ctrl+Z): nothing to name
            return
        why = self.s.name_problem(t, pid=pid, sid=sid)
        if why:
            ed.setText(old)
            self.toast.emit(_("Name refused: {why}").format(why=why))
        elif sid is not None:
            self.s.rename_session(sid, t)
        else:
            self.renamed.emit(pid, t)

    def session_panel(self, sid: int):
        """A Session block: its name, its filter, and what it holds kind by kind; its files are chosen in its Inspect
        (the one place for them)."""
        from ..core.project2 import FILTERS
        s = self.s
        ses = s.session(sid)
        counts = next((x for x in s.sessions if x["id"] == sid), {})
        top = QHBoxLayout()
        ed = QLineEdit(ses.name)
        ed.setStyleSheet("QLineEdit { font-size: 13pt; font-weight: 600; background: transparent; border: none; "
                         "border-bottom: 1px dashed #3a4150; border-radius: 0; } "
                         f"QLineEdit:focus {{ border-bottom: 1px solid {ACCENT}; }}")
        ed.setToolTip(_("Session name"))
        ed.editingFinished.connect(lambda: self.name_edited(ed, ses.name, sid=sid))
        top.addWidget(ed, 1)
        self.hv.addLayout(top)
        if not self.tune:                                 # as every block: its Delete under its name (expl. 2)
            acts = QHBoxLayout()
            x = QPushButton(_("Delete"))
            why = s.session_removal_problem(sid)
            x.setEnabled(not why)                         # greyed, with why (its menu says the same)
            x.setToolTip(_("Cannot be deleted: {why}").format(why=why) if why else
                         _("Take this session out of the project, its files kept (Del)"))
            x.clicked.connect(self.removeTool.emit)
            acts.addWidget(x)
            acts.addStretch(1)
            self.hv.addLayout(acts)
        row = QHBoxLayout()
        row.addWidget(label(_("Filter"), "dim"))
        cb = QComboBox()
        for f in FILTERS:
            cb.addItem(f or _("none (colour camera)"), f)
        cb.setCurrentIndex(max(0, cb.findData(ses.filter)))
        cb.setToolTip(_("The filter of these lights (a monochrome camera): the workflows by filter and their Combine channels block "
                        "use it; none for a colour camera."))
        cb.currentIndexChanged.connect(lambda _i: s.set_session_filter(sid, cb.currentData()))
        row.addWidget(cb)
        row.addStretch(1)
        self.hv.addLayout(row)
        n = {"lights": counts.get("lights", 0), "darks": counts.get("darks", 0), "flats": counts.get("flats", 0),
             "bias": counts.get("bias", 0), "flat_darks": counts.get("dark_flats", 0)}
        from .graphnode import gone_kinds
        from .frames import type_warning_text
        gone = gone_kinds(s, {sid})
        warns = s.file_warnings(sid)                       # issue #58: files that may be mistakes, shown on their kind
        note = getattr(s, "colour_note", lambda _i: None)(sid)
        if note:                                           # issue #57: the limit of frames already in colour, said
            from .frames import colour_note_text
            lb = IconText("info", colour_note_text(note), "dim", "colour_note")
            self.bv.addWidget(lb)
        for kind, title in self.KIND_TITLES:
            if kind == "lights":
                kept = counts.get("kept", n["lights"])
                # a file the engine does not read (a JPEG added by mistake) is not used (GUI exploration 6.10)
                kept = max(kept - sum(w["n"] for w in warns if w["key"] == "unread" and w["kind"] == "lights"), 0)
                # nor a light that cannot be read (damaged, or not a FITS file: round 3, "5 / 5 used")
                kept = max(kept - getattr(s, "unreadable_lights", lambda _i: 0)(sid), 0)
                count = _("{kept} / {n} used").format(kept=kept, n=n["lights"])
            else:
                count = str(n[kind]) if n[kind] else _("none")
            if not n[kind] and kind in gone:              # not an empty folder: one not found (GUI exploration 4)
                count = _("folder not found")
            head = self.group_title(_(title) + "  ·  " + count)
            if self.drop_files is not None:                # files dropped on its row: added to this kind (the graph's)
                KindDrop(head, lambda paths, k=kind: self.drop_files(sid, k, paths))
            self.bv.addWidget(head)
            shared = s.shared_with(sid, kind) if kind != "lights" else []
            if shared:
                names = ", ".join(s.session(o).name for o in shared)
                self.bv.addWidget(IconText("link", _("shared with {names}: one master").format(names=names), "dim", "small"))
            for w in [w for w in warns if w["kind"] == kind]:      # issue #58: a file that may be a mistake
                self.bv.addWidget(IconText("warning", type_warning_text(w), "warning", "warn"))
        self.bv.addSpacing(8)
        if not self.tune:
            b = QPushButton(_("Open frames") if n["lights"] else _("Add lights"))
            b.setObjectName("primary")
            if n["lights"]:
                b.setToolTip(_("Opens its files in Inspect: add them there, kind by kind, and review its frames"))
                b.clicked.connect(self.openTune.emit)
            else:                                         # what it says: the file dialog (it opened Inspect, testers)
                b.setToolTip(_("Choose the light frames of this session; they can also be dropped on its Lights row"))
                b.clicked.connect(lambda _c=False, i=sid: self.pick_lights(i))
            self.bv.addWidget(b, 0, Qt.AlignLeft)
        self.bv.addStretch(1)

    def pick_lights(self, sid: int):
        """« Add lights »: the file dialog, then the files go the way a drop on the session's Lights row goes (its
        headers read, doubles left)."""
        from PySide6.QtWidgets import QFileDialog

        from . import prefs
        from .sources import frame_filter
        got, _f = QFileDialog.getOpenFileNames(self.window(), _("Add lights"), prefs.last_folder(), frame_filter())
        if not got:
            return
        prefs.remember_folder(got[0])
        if self.drop_files is not None:
            self.drop_files(sid, "lights", list(got))
            return
        notes: list = []
        n = self.s.add_session_entries(sid, "lights", list(got), notes, [], False, [])
        said = [plural(n, "{n} light added · Ctrl+Z", "{n} lights added · Ctrl+Z")] if n else []
        self.toast.emit(" · ".join(said + [_(t).format(name=nm) for t, nm in notes[:2]]) or _("Nothing added"))

    def all_nights(self):
        """A project made before issue #43: its nights are calibrated together. They can be calibrated each on its
        own (Calibration and what follows are computed again)."""
        s = self.s
        self.hv.addWidget(label(_("All nights"), "h1"))
        self.hv.addWidget(label(_("Calibrated together: one master dark and one master flat for every night."),
                                "small", wrap=True))
        self.bv.addWidget(self.group_title(_("Sessions")))
        for ses in s.sessions:
            self.bv.addWidget(kv([(html.escape(ses["night"]), _("{lights} lights · {flats} flats · darks: {darks}").format(
                lights=ses["lights"], flats=ses["flats"], darks=ses["darks"] or _("none")))], pad=10))
        self.bv.addSpacing(8)
        b = QPushButton(_("Calibrate per night"))
        b.setObjectName("primary")
        b.setToolTip(_("Each night with its own calibration frames, then all stacked together. Calibration and "
                       "what follows are computed again."))
        b.clicked.connect(self._separate)
        self.bv.addWidget(b, 0, Qt.AlignLeft)
        a = QPushButton(_("Add session…"))
        a.clicked.connect(self.addSession.emit)
        self.bv.addWidget(a, 0, Qt.AlignLeft)
        self.bv.addStretch(1)

    def _separate(self):
        self.s.set_stack_mode("per_session")
        self.changed.emit()
        self.toast.emit(_("Per night · to recompute · Ctrl+Z"))

    def image_panel(self, node):
        """The Image block of a workflow that starts from an image (issue #43)."""
        s = self.s
        p = node.paths[0]
        src = p.source or {}
        self.hv.addWidget(label(_("Image"), "h1"))
        acts = QHBoxLayout()                             # as every block: its Delete under its name
        x = QPushButton(_("Delete"))
        x.setToolTip(_("Take this block out, with the blocks after it (Del)"))
        x.clicked.connect(self.removeTool.emit)
        acts.addWidget(x)
        acts.addStretch(1)
        self.hv.addLayout(acts)
        path = str(src.get("path") or "")
        stretched = bool(src.get("stretched"))
        if path:
            f = Path(path)
            self.bv.addWidget(kv([(_("File"), html.escape(f.name)), (_("Folder"), html.escape(f.parent.as_posix()))],
                                 pad=10))
            from ..stages.image import image_problem
            why = image_problem(path)                     # moved, or its disk unplugged (GUI exploration 7.3)
            if why:
                self.bv.addWidget(label(_(why).format(name=f.name), "warn", wrap=True))
        else:
            self.bv.addWidget(label(_("No file yet: choose the image this block reads."), "warn", wrap=True))
        self.bv.addSpacing(6)
        row = QHBoxLayout()
        b = QPushButton(_("Change image…") if path else _("Choose image…"))
        b.setObjectName("primary" if not path else "")
        b.clicked.connect(lambda: self._choose_image(p))
        row.addWidget(b)
        row.addStretch(1)
        self.bv.addLayout(row)
        # its kind decides what can follow it: while nothing follows, either; then the one the blocks need
        st = s.image_state(p) if path else {"warning": "", "estimate_off": "", "estimated": False, "exact": False, "lines": ""}
        undone = bool(path) and not stretched and bool(st.get("exact") or st.get("estimated"))
        alone = not s.graph(p)
        self.bv.addWidget(self.group_title(_("Kind")))
        row = QHBoxLayout()
        # "Kind" says how the file is read: a file whose stretch is undone is read as linear, and says it
        lin = ((_("Linear (undone)"), _("Its stretch is undone: the blocks after it read it as a linear stack"))
               if undone else
               (_("Linear"), _("Straight out of a stack: the blocks after it read it as a stack")))
        for value, text, tip in ((False, lin[0], lin[1]),
                                 (True, _("Stretched"), _("Already stretched: it goes to Post as it is"))):
            k = QPushButton(text)
            k.setCheckable(True)
            k.setObjectName("face")
            k.setChecked(value == stretched)
            k.setEnabled(alone or value == stretched)
            k.setToolTip(tip if alone else _("Fixed by the blocks that follow it"))
            k.clicked.connect(lambda _c=False, v=value: s.set_image_file(p, stretched=v))
            row.addWidget(k)
        row.addStretch(1)
        self.bv.addLayout(row)
        self.bv.addSpacing(6)
        if st["warning"]:                                   # issue #174: said, never refused
            self.bv.addWidget(label(st["warning"], "warn", wrap=True))
        self._image_colours_line(p)
        if path and not stretched and st.get("exact"):       # issue #174: the fact, stated (no choice to make)
            self.bv.addWidget(self.group_title(_("Undo stretch")))
            done = label(_("Stretch undone (exact, from the header)"), "small", wrap=True)
            done.setToolTip(_("The header lists the stretch exactly: it was undone from these lines:") + "\n" + st["lines"])
            self.bv.addWidget(done)
            self.bv.addSpacing(6)
        elif path and not stretched:
            self.bv.addWidget(self.group_title(_("Undo stretch")))
            row = QHBoxLayout()
            for value, text, tip in (("", _("None"), _("Read the image as it is")),
                                     ("estimated", _("Estimated"),
                                      _("Bring the stretch back to linear by an estimated inverse: the levels come back "
                                        "linear up to an offset and a scale"))):
                k = QPushButton(text)
                k.setCheckable(True)
                k.setObjectName("face")
                k.setChecked(bool(value) == st["estimated"])
                off = bool(value) and bool(st["estimate_off"])
                k.setEnabled(not off)
                k.setToolTip(st["estimate_off"] if off else tip)
                k.clicked.connect(lambda _c=False, v=value: s.set_image_file(p, unstretch=v))
                row.addWidget(k)
            row.addStretch(1)
            self.bv.addLayout(row)
            self.bv.addSpacing(6)
        if not stretched:
            self.bv.addWidget(label(_("The blocks after it read it as a stack. Denoise takes it as a single image: "
                                      "Pretrained only, its noise measured on the image."), "small", wrap=True))
        self.bv.addStretch(1)

    def _image_colours_line(self, p):
        """One line when the file's header says its colours were calibrated (#174): the Output keeps them."""
        said = self.s.image_colours(p)
        if said:
            w = label(_("Colours calibrated (from the header)"), "small", wrap=True)
            w.setToolTip(said)
            self.bv.addWidget(w)

    def _choose_image(self, p):
        from . import prefs as _prefs
        from .gallery import image_filter
        f, _x = QFileDialog.getOpenFileName(self, _("Image"), _prefs.last_folder(), image_filter())
        if f:
            _prefs.remember_folder(f)
            self.set_image(p, f)

    def set_image(self, p, f: str) -> bool:
        """An Image block's file, refused with its reason when it is not an image read here (GUI exploration 7.3)."""
        from ..stages.image import image_problem
        why = image_problem(f)
        if why:
            self.toast.emit(_(why).format(name=Path(f).name))
            return False
        self.s.set_image_file(p, f)
        return True

    def fusion_panel(self, node):
        """A combination block (issue #43; stages/combine.py): its workflow's name, its type, its named inputs (the
        workflow each reads, its Output or its starless image, its weight), then its settings as any block's; its
        output is a layer of Post."""
        from .graphnode import combine_kind, combine_spec, combine_title
        from .graphview.palette import recipe_tip
        from ..core.workflow import combine_stage
        s = self.s
        p = node.paths[0]
        f = (p.source or {}).get("fusion") or {}
        kind = combine_kind(p)
        spec = combine_spec(p)
        top = QHBoxLayout()
        shown = p.name                                   # the block's name as the graph shows it (one name everywhere)
        try:
            from ..graphcore import rules
            shown = rules.title(s._g, s._combine_block(p), tr=_)
        except Exception:  # noqa: BLE001 - no graph here: the workflow's name
            pass
        ed = QLineEdit(shown)
        ed.setStyleSheet("QLineEdit { font-size: 13pt; font-weight: 600; background: transparent; border: none; "
                         "border-bottom: 1px dashed #3a4150; border-radius: 0; } "
                         f"QLineEdit:focus {{ border-bottom: 1px solid {ACCENT}; }}")
        ed.editingFinished.connect(lambda: self.name_edited(ed, shown, pid=p.pid))
        top.addWidget(ed, 1)
        st = self.graph_state(node)
        top.addWidget(self.state_chip(node, st))
        self.hv.addLayout(top)
        self.earlier_row(node, st)
        if hasattr(s, "set_combination_type"):          # its recipe, changed here (the card placed the one chosen)
            from ..graphcore import combos
            row = QHBoxLayout()
            row.addWidget(label(_("Recipe"), "dim"))
            cb = QComboBox()
            cb.setObjectName("recipe")
            for t in combos.offered():
                cb.addItem(combine_title(t), t)
                cb.setItemData(cb.count() - 1, recipe_tip(combos.recipe(t)), Qt.ToolTipRole)
            if cb.findData(kind) < 0:                    # a recipe the application no longer offers: shown as it is
                cb.addItem(combine_title(kind, p), kind)
            shown = self.draft_combine("type", kind)      # the block's draft, as every setting of it
            cb.setCurrentIndex(max(0, cb.findData(shown)))
            cb.setToolTip(recipe_tip(spec) + "\n" + _("Another recipe keeps the wires of the inputs it also has; "
                                                      "the others go (Ctrl+Z brings them back)"))
            cb.activated.connect(lambda k, b=cb, old=kind: self.propose_recipe_type(p, b.itemData(k), old))
            row.addWidget(cb, 1)
            self.hv.addLayout(row)
        else:
            kind_label = label(combine_title(kind, p), "small")
            kind_label.setToolTip(recipe_tip(spec))      # its recipe's whole name, what it does, its inputs
            self.hv.addWidget(kind_label)
        acts = QHBoxLayout()                             # as the Image block: its Delete under its name (#34)
        x = QPushButton(_("Delete"))
        x.setToolTip(_("Take this block out, with the blocks after it (Del)"))
        x.clicked.connect(self.removeTool.emit)
        acts.addWidget(x)
        st_recipe = s.recipe_status(p) if hasattr(s, "recipe_status") else {}
        if st_recipe.get("newer"):                       # the application's recipe is newer: said, applied on a click
            up = QPushButton(_("Update recipe"))
            up.setToolTip(_("The application has version {new} of this recipe; this project keeps version {old} until "
                            "you update it. The block will then be Outdated: run it to compute it with the new recipe."
                            ).format(
                new=st_recipe.get("folder"), old=st_recipe.get("project")))
            up.clicked.connect(lambda: self._recipe_change(lambda: s.update_recipe(p)))
            acts.addWidget(up)
        acts.addStretch(1)
        self.hv.addLayout(acts)
        if node.broken:                                  # why Run is refused, as the graph's red circle says (round 3)
            why = label(_("Run refused: {why}").format(why=node.broken.rstrip(".")), "warn", wrap=True)
            self.hv.addWidget(why)
        if node.waits:                                   # an input to wire, or inputs not on one grid: the block waits
            self.hv.addWidget(label(_("Waiting: {why}").format(why=node.waits.rstrip(".")), "warn", wrap=True))
        stage = combine_stage(s.p.workflow(p.pid))
        stored = (s.p.workflow(p.pid).params.get(stage) or {}) if stage else {}
        if stage and hasattr(s, "combine_stored"):       # a master layer's hues and intensities: the layer's own
            stored = s.combine_stored(p.pid)
        if stage and spec is not None:
            self.combination_summary(p, stage, spec, stored)
        self.bv.addWidget(self.group_title(_("Inputs")))
        words = {"L": _("grey"), "R": _("red"), "G": _("green"), "B": _("blue"),
                 "GB": _("green + blue")}
        by_role = {i["role"]: i for i in f.get("inputs") or []}
        types = {"mono": _("A monochrome image (a filter's stack)"), "colour": _("A colour image"),
                 "any": _("A monochrome or colour image")}
        ins = s.recipe_inputs(p) if hasattr(s, "recipe_inputs") else (spec or {}).get("inputs", [])
        drafted = self.draft_combine("type", kind)
        if drafted != kind:                              # another recipe in the draft: its inputs shown (S II of an
            from ..graphcore import combos as _combos    # H-O made S-H-O), each wired one as it is
            ins = [{"role": i["role"], "label": i.get("label") or i["role"], "type": i.get("type", "any"),
                    "channel": i.get("channel", "L")} for i in (_combos.recipe(drafted) or {}).get("inputs") or []]
        for spec_in in ins:                              # the recipe's inputs (role, label, type), in its order
            role = spec_in["role"]
            i = by_role.get(role, {"pid": None, "role": role, "channel": spec_in.get("channel", "L")})
            q = s.view(i["pid"]) if i["pid"] is not None else None
            row = QHBoxLayout()
            row.setSpacing(10)                             # the input's name apart from its text (#27)
            name = label(f"<b>{html.escape(_(spec_in.get('label') or role))}</b>", None)
            name.setToolTip(types.get(spec_in.get("type"), ""))
            name.setMinimumWidth(36)
            row.addWidget(name, 0)
            row.addWidget(self.wired_text(
                i["pid"] if q is not None else None,
                _("The workflow this input reads: its Output, or its starless image or its stars alone."),
                i.get("image", "output")), 1)
            colour = q is not None and (not s.is_mono(q) if hasattr(s, "is_mono") else True)
            if q is not None and (colour or i.get("channel", "L") != "L"):
                # the channel of a colour image this input reads (a dual-band image's red, its green + blue): a
                # setting; a monochrome stack has one, said by nothing
                ch = QComboBox()
                tips = {"L": _("The image's luminance: a filter's stack, or a colour image read as grey"),
                        "R": _("Its red: the H-alpha of a dual-band filter on a colour camera"),
                        "G": _("Its green"), "B": _("Its blue"),
                        "GB": _("The mean of its green and blue: the O III of a dual-band filter on a colour camera")}
                for c, word in words.items():
                    ch.addItem(word, c)
                    ch.setItemData(ch.count() - 1, tips[c], Qt.ToolTipRole)
                ch.setCurrentIndex(max(0, ch.findData(i.get("channel", "L"))))
                ch.setToolTip(_("The channel of the image this input reads: grey for a stack of a filter, red or "
                                "green + blue for a dual-band colour image"))
                ch.activated.connect(lambda k, r=role, b=ch: s.set_fusion_channel(p, r, b.itemData(k)))
                row.addWidget(ch)
            self.bv.addLayout(row)
        self.bv.addSpacing(6)
        # the hues, the balance, the stars, the colours and each filter's curve are set in the combination's editor
        # (combineedit.py: the summary above says them); the recipe's other parameters stay here
        from .combineedit import hue_params
        hues = set(hue_params(spec or {}).values())
        self.recipe_settings(p, skip=hues, off=self._measured_only(p, stage, spec, stored))
        hidden = {"values", "stars", "balance", "colours", "stretches"} | hues
        self.settings(p, "fusion", groups=[(g, [r for r in rs if r.get("name") not in hidden])
                                           for g, rs in self._groups(p, "fusion")])
        self.bv.addSpacing(6)
        self.bv.addWidget(label(_("Each input is any workflow's image, wired on the graph or in the Table view. They "
                                  "must be on one grid: an Align on block after the Stacking of the others brings them "
                                  "there. Its output is a layer of Post."), "small", wrap=True))
        self.bv.addStretch(1)

    def _recipe_change(self, do):
        """A change of a combination's recipe (a parameter, its newer version): made at once, one Undo step; refused,
        the reason in the toast; what it did (another recipe: its inputs, each wire that went) in the toast too."""
        try:
            said = do()
        except ValueError as e:
            self.toast.emit(_(str(e)))
        else:
            if isinstance(said, str) and said:
                self.toast.emit(said + " · Ctrl+Z")
        self.changed.emit()

    def combination_summary(self, p, stage, spec, stored):
        """What the combination's editor sets, in one look: the palette (or each filter's hue as a swatch), the
        balance, and Adjust, which opens the editor in Inspect (as the Gradient block's panel opens its samples)."""
        from .combineedit import (
            BALANCE_NAME, COLOURS_NAME, COLOURS_TIP, STARS_NAME, applied_values, colours_applied, fitting_palettes,
            has_balance, hue_colour, hue_params, palette_of, stage_class, stars_only)
        from .graphnode import port_name
        wired = ((p.source or {}).get("fusion") or {}).get("inputs") or []
        vals = applied_values(stage_class(stage), spec, stored)
        self.bv.addWidget(self.group_title(_("Settings")))     # (the family's one summary: Combine layers' too)
        hues = hue_params(spec)
        if spec.get("narrowband") and stars_only(wired) and "stars" in vals:
            self.bv.addWidget(label(_("Stars: {how}").format(how=_(STARS_NAME.get(vals["stars"], vals["stars"]))),
                                    None))
        elif hues:
            pal = palette_of(spec, vals)
            row = QHBoxLayout()
            row.setSpacing(4)
            if pal:
                row.addWidget(label(_(dict(fitting_palettes(spec))[pal]), None))
                row.addSpacing(6)
            for role, name in hues.items():
                sw = QLabel()
                sw.setObjectName("swatch")
                sw.setFixedSize(12, 12)
                sw.setStyleSheet(f"background: {hue_colour(vals[name]).name()}; border: 1px solid #202020; "
                                 "border-radius: 2px;")
                sw.setToolTip(_("{filter} hue {deg}°").format(filter=port_name(role), deg=f"{vals[name]:.0f}"))
                row.addWidget(sw)
                w = float((vals.get("weights") or {}).get(role, 1.0))
                row.addWidget(label(port_name(role) + (f" ×{number(w, 2)}" if abs(w - 1) > 1e-6 else ""), "small"))
                row.addSpacing(4)
            row.addStretch(1)
            self.bv.addLayout(row)
        if "colours" in vals:                             # the colours the Output really shows, as the editor lights
            mode, why = colours_applied(self.s, p, spec, vals)
            c = label(_("Colours: {how}").format(how=_(COLOURS_NAME[mode])), "small")
            c.setToolTip(why or _(COLOURS_TIP[mode]))
            self.bv.addWidget(c)
        if has_balance(spec, wired) and "balance" in vals:
            self.bv.addWidget(label(_("Balance: {how}").format(how=_(BALANCE_NAME.get(vals["balance"],
                                                                                     vals["balance"]))), "small"))
        if not self.tune:
            b = QPushButton(_("Adjust"))
            b.setObjectName("adjust")
            b.setToolTip(_("Opens the combination in Inspect: the palette, each filter's hue and intensity, the "
                           "balance, tried as a draft on the image"))
            if not wired:                                 # nothing wired into it yet: greyed, the reason on hover
                b.setEnabled(False)
                b.setToolTip(_(ADJUST_UNWIRED))
            b.clicked.connect(self.openTune.emit)
            self.bv.addWidget(b, 0, Qt.AlignLeft)
        self.bv.addSpacing(6)

    def _measured_only(self, p, stage, spec, stored) -> dict[str, str]:
        """{recipe parameter: why it is greyed} of the parameters of the measured colours alone (the H-beta share) when
        the combination's colours are per filter, there each filter takes the colour of its wavelength."""
        share = ((spec or {}).get("output") or {}).get("hbeta_share")
        if not (stage and isinstance(share, str) and share.startswith("$")):
            return {}
        from .combineedit import applied_values, colours_applied, stage_class
        try:
            mode, _why = colours_applied(self.s, p, spec, applied_values(stage_class(stage), spec, stored))
        except Exception:  # noqa: BLE001 - the colours not known now: the share left editable
            return {}
        return {share[1:]: _(HBETA_PER_FILTER)} if mode == "per_filter" else {}

    def recipe_settings(self, p, skip=(), off=None):
        """The parameters of a recipe other than the four types' frozen ones (theirs are their stage's settings, shown
        as any block's): one row each, its name, its value, its help in the tooltip. A change goes the way of every
        block's (``propose_recipe``): a draft on a block with results up to date. ``skip``: the ones the combination's
        editor sets (its hues); ``off``: {name: why} the ones that act on nothing now, greyed with the reason on
        hover."""
        off = off or {}
        s = self.s
        params = s.recipe_parameters(p) if hasattr(s, "recipe_parameters") else {}
        params = {n: q for n, q in params.items() if n not in skip}
        if not params:
            return
        self.bv.addWidget(self.group_title(_("Recipe")))
        for name, q in params.items():
            row = QHBoxLayout()
            text = _(q.get("label") or name)
            lab = label(text, None)
            tip = _(q["help"]) if q.get("help") else ""
            if q.get("note"):
                tip = tip + "\n" + q["note"] if tip else q["note"]
            lab.setToolTip(tip)
            row.addWidget(lab, 1)
            shown = self.draft_recipe(name, q["value"])      # the block's draft, at once
            at_default = q.get("at_default", True)
            for c in self._draft_entries():
                if c["kind"] == "recipe" and c["name"] == name:
                    at_default = c["value"] is None
            if shown is None:                                # a draft back to the default
                shown = q["default"]
            if "choices" in q:
                w = QComboBox()
                for c in q["choices"]:
                    w.addItem(_(c), c)
                w.setCurrentIndex(max(0, w.findData(shown)))
                w.activated.connect(lambda k, n=name, b=w, v=q["value"], lb=text: self.propose_recipe(
                    n, b.itemData(k), v, lb, _(str(v)), b.itemText(k)))
            else:
                w = DoubleSpinBox()
                w.setRange(float(q.get("min", -1e6)), float(q.get("max", 1e6)))
                w.setDecimals(decimals_shown(shown, 3))
                w.setSingleStep(float(q.get("step") or 1.0))
                w.setValue(float(shown))
                on_edited(w, lambda n=name, b=w, v=float(q["value"]), sh=float(shown), lb=text:
                          b.value() != sh and self.propose_recipe(n, b.value(), v, lb, number(v, 3), number(b.value(), 3)))
            w.setToolTip(off.get(name) or tip)
            if name in off:                                  # acts on nothing now: greyed, its reason on hover
                w.setEnabled(False)
                lab.setEnabled(False)
                lab.setToolTip(off[name])
            row.addWidget(w)
            if "choices" not in q:                           # the ↺ of the other numeric settings (_back)
                rb = icon_only(QPushButton(), "reset", _("Back to the suggested value: {v}").format(
                    v=number(float(q["default"]), 3)), 16, box=BACK_W)
                rb.clicked.connect(lambda _c=False, n=name, v=float(q["value"]), d=float(q["default"]), lb=text,
                                   ok=q.get("at_default", True): self.propose_recipe(
                                       n, None, None if ok else v, lb, number(v, 3), number(d, 3)))
                row.addWidget(retain(rb, not at_default and name not in off))
            self.bv.addLayout(row)

    def propose_recipe(self, name, value, applied, text, old, new):
        """A parameter of a combination's recipe changed: a draft of the block, as any block's setting."""
        self._propose(dict(kind="recipe", name=name, value=value),
                      _("{label}: {old} → {new}").format(label=text, old=old, new=new), f"{text.lower()} {new}",
                      same=value == applied)

    def propose_recipe_type(self, p, t, applied):
        """Another recipe for the combination: a change of the block's draft as every setting of it (the reviewer's
        test: the recipe applied at once while the hues waited for Apply), its words saying which wires it takes."""
        from ..graphcore import combos
        from .graphnode import combine_title, port_name
        if t is None:
            return
        new_roles = {i["role"] for i in (combos.recipe(t) or {}).get("inputs") or []}
        wired = [i["role"] for i in ((p.source or {}).get("fusion") or {}).get("inputs") or []]
        gone = [port_name(r) for r in wired if r not in new_roles]
        what = _("Recipe: {old} → {new}").format(old=combine_title(applied), new=combine_title(t))
        if gone:
            what += " · " + _("unwires {names}").format(names=", ".join(gone))
        self._propose(dict(kind="combine_type", type=t), what, combine_title(t), same=t == applied, always=True)

    def propose_weight(self, p, role, value, applied):
        """A filter's intensity: a change of the block's draft as every setting of it."""
        from .graphnode import port_name
        value = round(float(value), 3)
        if value == round(float(self.draft_combine(("weight", role), applied)), 3):
            return
        self._typing = False                             # taken: the panel shows what it made (its draft's bar)
        what = owned(_("{filter} intensity").format(filter=port_name(role)), self.shown_name(p),
                     f"{number(applied, 2)} → {number(value, 2)}")
        self._propose(dict(kind="combine", values={"weights": {role: value}}), what,
                      _("{filter} intensity {new}").format(filter=port_name(role), new=number(value, 2)),
                      same=abs(value - applied) < 1e-6, always=True, owned=True)

    def draft_combine(self, what, default):
        """The combination's recipe (``what`` "type") or a filter's weight (("weight", role)) as the block's draft has
        it."""
        for c in self._draft_entries():
            if what == "type" and c["kind"] == "combine_type":
                return c["type"]
            if isinstance(what, tuple) and c["kind"] == "combine" and what[1] in (c["values"].get("weights") or {}):
                return c["values"]["weights"][what[1]]
        return default

    def draft_recipe(self, name, default):
        """A parameter of the recipe as the block's draft has it."""
        for c in self._draft_entries():
            if c["kind"] == "recipe" and c["name"] == name:
                return c["value"]
        return default

    def survey_row(self, p):
        """The H-alpha survey the Gradient block keeps its samples away from, when the field's is not on this computer:
        Get survey fetches it (an action of the user, never a run: core/online.py), its progress shown here, and moves
        nothing. Then the row says the result was made without it and Use survey (one step of Undo) sends that result
        and the ones after it to the trash, to be computed again at the next run, with the survey."""
        from .. import api
        from .services.survey import job, where
        j = job()
        try:
            st = api.survey_state(self.s.p, p.pid)
        except Exception:  # noqa: BLE001 - a result that cannot be read: nothing to say
            st = None
        if not (st and st.get("missing")) and not j.running(p.pid, self.s.p):
            return
        if st and st.get("available") and not j.running(p.pid, self.s.p):
            self._use_survey_row(p)
            return
        box = QVBoxLayout()
        box.setSpacing(4)
        text = label(_("H-alpha survey: not on this computer"), "warn", wrap=True)
        bar = QProgressBar()
        bar.setRange(0, 1000)
        bar.setTextVisible(False)
        bar.setFixedHeight(6)
        get = QPushButton(_("Get survey"))
        set_icon(get, "catalogue", 16)
        tip = _("Fetches the professional H-alpha survey of this field once, kept on this computer, so that the "
                "Gradient block keeps its samples off the faint nebulosity. Nothing is downloaded during a run, and no "
                "result changes: Use survey then computes the blocks after it again.")
        box.addWidget(text)
        box.addWidget(get, 0, Qt.AlignLeft)
        box.addWidget(bar)
        self.hv.addLayout(box)

        def show(f=None, msg=None):
            try:
                on = j.running(p.pid, self.s.p)
                f, msg = (j.last if f is None else (f, msg))
                bar.setVisible(on)
                bar.setValue(int(1000 * max(0.0, min(1.0, f))))
                get.setEnabled(not j.running())
                get.setToolTip(_("Another survey is being fetched: Get survey comes back when it ends.")
                               if j.running() and not on else tip)
                text.setText(_("H-alpha survey: fetching… {pct} %").format(pct=int(100 * f)) if on else
                             _("H-alpha survey: not on this computer"))
            except RuntimeError:                         # the panel was built again meanwhile
                pass

        def ended(root, pid, why):
            try:
                if pid != p.pid or root != where(self.s.p):
                    show()                               # another fetch ended: Get survey is free again
                    return
                if why:
                    text.setText(_("H-alpha survey: {why}").format(why=_(why)))
                    get.setEnabled(True)
                    bar.setVisible(False)
                else:
                    self.s.results_changed()             # its Surveys and the blocks after it: to compute again
            except RuntimeError:
                pass
        get.clicked.connect(lambda: j.start(self.s.p, p.pid) and show())
        j.progress.connect(show, Qt.QueuedConnection)
        j.finished.connect(ended, Qt.QueuedConnection)

        def drop(*_a):                                   # the panel built again: these widgets are gone
            for sig, slot in ((j.progress, show), (j.finished, ended)):
                try:
                    sig.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass
        get.destroyed.connect(drop)
        show()

    def _use_survey_row(self, p):
        """The survey is on this computer, the result was made without it: Use survey (Undo brings the results back)."""
        from .. import api
        from .services.run import stage_title
        try:
            names = ", ".join(stage_title(self.s, x) for x in api.survey_stale(self.s.p, p.pid))
        except Exception:  # noqa: BLE001 - the chain cannot be read: no names
            names = ""
        box = QVBoxLayout()
        box.setSpacing(4)
        box.addWidget(label(_("H-alpha survey: on this computer, this result was made without it"), "warn", wrap=True))
        use = QPushButton(_("Use survey"))
        set_icon(use, "catalogue", 16)
        tip = _("The results made without the survey are computed again at the next run, with it: {names}. "
                "They go to the trash, not deleted; Undo (Ctrl+Z) puts them back.").format(names=names)
        box.addWidget(use, 0, Qt.AlignLeft)
        self.hv.addLayout(box)

        def busy() -> bool:
            return bool(getattr(self.s, "run_active", False))

        def show(*_a):                                   # a run reads the results it would move: greyed meanwhile
            try:
                use.setEnabled(not busy())
                use.setToolTip(_("A run is in progress: it reads these results. Use survey comes back when it ends.")
                               if busy() else tip)
            except RuntimeError:                         # the panel was built again meanwhile
                pass

        def go():
            if not busy():
                self.s.use_survey(p.pid)
        use.clicked.connect(go)
        run = getattr(self.window(), "run", None)
        sig = getattr(run, "runningChanged", None)
        if sig is not None:
            sig.connect(show)

            def drop(*_a):
                try:
                    sig.disconnect(show)
                except (RuntimeError, TypeError):
                    pass
            use.destroyed.connect(drop)
        show()

    def cut_panel(self, node):
        """A block the user cut, or greyed by a cut: what it means, and the way back."""
        s = self.s
        p = s.path if s.path in node.paths else node.paths[0]
        top = QHBoxLayout()
        top.addWidget(label(block_title(p, node.key), "h1", wrap=True), 1)
        self.hv.addLayout(top)
        self.hv.addWidget(label(p.name if len(node.paths) == 1 else all_workflows(len(node.paths)), "small"))
        if node.cut:
            self.bv.addWidget(label(_("Switched off: this block does not change the data, which passes through to "
                                      "the next block. Its settings are kept."), None, wrap=True))
            b = QPushButton(_("Switch on") + "  (D)")
            b.setObjectName("primary")
            b.clicked.connect(self.cutToggled.emit)
            self.bv.addSpacing(6)
            self.bv.addWidget(b, 0, Qt.AlignLeft)
        else:
            self.bv.addWidget(label(_("Blocked: {why} · image passes through").format(
                why=node.grey), "warn", wrap=True))
            cause = {_("needs Astrometry"): "astrometrie", _("needs Denoise"): "debruitage"}.get(node.grey)
            if cause and cause in s.display_keys(p):
                self.bv.addSpacing(6)
                if s.is_cut(p, cause):
                    r = QPushButton(_("Switch on {block}").format(block=block_title(None, cause)))
                    r.setObjectName("primary")
                    r.clicked.connect(lambda: self.restoreBlock.emit(cause))
                    self.bv.addWidget(r, 0, Qt.AlignLeft)
                b = QPushButton(_("Go to {block}").format(block=block_title(None, cause)))
                b.clicked.connect(lambda: self.selectBlock.emit(cause))
                self.bv.addWidget(b, 0, Qt.AlignLeft)
        self.bv.addStretch(1)

    def crop_zone(self, p):
        """The Crop block's setting, its zone: where it is (in pixels of the image, or of the stack's reference
        frame), and where it is drawn (the image in Inspect)."""
        from .cropedit import image_source
        image = bool(image_source(self.s.p, p.pid))
        zone = self.s.param_value(p, "image" if image else "stack", "zone")
        whole = _("whole image") if image else _("whole field")
        text = whole if not zone else _("x {x0}–{x1}, y {y0}–{y1} ({w} × {h} px)").format(
            x0=zone[0], x1=zone[2], y0=zone[1], y1=zone[3], w=zone[2] - zone[0], h=zone[3] - zone[1])
        self.bv.addWidget(self.group_title(_("Zone")))
        self.bv.addWidget(kv([(_("Kept zone"), text)], pad=10))
        if not self.tune:
            b = QPushButton(_("Draw zone…"))
            b.setToolTip(_("Opens the block in Inspect: draw the zone to keep on the image"))
            b.clicked.connect(self.openTune.emit)
            self.bv.addWidget(b, 0, Qt.AlignLeft)
        else:
            self.bv.addWidget(label(_("Draw the zone on the image at the left."), "dim", wrap=True))
        self.bv.addSpacing(6)

    def block(self, node):
        s = self.s
        p = s.path if s.path in node.paths else node.paths[0]
        k = node.key
        top = QHBoxLayout()
        if k == "post":
            ed = QLineEdit(p.name)
            ed.setStyleSheet("QLineEdit { font-size: 13pt; font-weight: 600; background: transparent; border: none; "
                             "border-bottom: 1px dashed #3a4150; border-radius: 0; } "
                             f"QLineEdit:focus {{ border-bottom: 1px solid {ACCENT}; }}")
            ed.setToolTip(_("Workflow name"))
            ed.editingFinished.connect(lambda: self.name_edited(ed, p.name, pid=p.pid))
            top.addWidget(ed, 1)
        else:
            from .graphnode import node_title
            title = node_title(s, node) if node.paths else block_title(p, k)   # a block placed twice: its number
            if node.sid is not None:
                title += " · " + shown_name(s.session(node.sid).name)
            top.addWidget(label(title, "h1", wrap=True), 1)     # a long name (#36) wraps, never cut
        st = self.graph_state(node)
        top.addWidget(self.state_chip(node, st))
        kb = k.partition("~")[0]
        graph_block = kb not in ("sources", "final", "session", "composition", "fusion", "image", "post") and \
            (node.sid is None or kb == "calibration") and not self.tune      # a session's Calibration too (expl. 2)
        acts = QHBoxLayout()                             # the block's actions, under its name (issue #47)
        acts.setSpacing(6)
        if graph_block:                                  # any block can go when what follows allows it
            x = QPushButton(_("Delete"))
            x.setToolTip(_("Take this block out of the workflow (Del)") if node.sid is None else
                         _("Take the Calibration out of every session of the workflow (Del)"))
            x.clicked.connect(self.removeTool.emit)
            acts.addWidget(x)
        if graph_block:                                   # question 7: greyed with its reason, as in the menu
            why_off = "" if node.cut else s.can_switch_off(p, k)
            cut = QPushButton(_("Switch on") if node.cut else _("Switch off"))
            cut.setToolTip(_("Cannot be switched off: {why}").format(why=why_off) if why_off else
                           _("Switch this block off (D): the data passes through it; its settings are kept"))
            cut.setEnabled(not why_off)
            cut.clicked.connect(self.cutToggled.emit)
            acts.addWidget(cut)
        self.hv.addLayout(top)
        if acts.count():
            acts.addStretch(1)
            self.hv.addLayout(acts)
        self.earlier_row(node, st)
        self._bar_at = self.hv.count()                  # the draft bar's place: under the header, above Apply to
        if kbase(k) == "align_on":                        # issue #165: its reference, then its settings
            self.reference_row(node)
        # which workflows a change goes to (the Stars block has no setting: nothing to apply)
        if node.shared and k != "etoiles":
            self.hv.addWidget(label(_("Apply to:"), "dim"))
            box = QVBoxLayout()
            box.setSpacing(2)
            allp = [q.pid for q in node.paths]
            cur = s.scope if s.scope and set(s.scope) <= set(allp) else allp
            choices = [(all_workflows(len(node.paths)), allp)] + \
                      [(_('"{name}" only').format(name=q.name), [q.pid]) for q in node.paths]
            if len(choices) > 4:                       # many workflows: a list instead of a column of buttons
                cb = QComboBox()
                for text, pids in choices:
                    cb.addItem(text, pids)
                cb.setCurrentIndex(next((i for i, (_t, ps) in enumerate(choices) if sorted(ps) == sorted(cur)), 0))
                cb.currentIndexChanged.connect(lambda i: self._scope(cb.itemData(i)))
                box.addWidget(cb)
                choices = []
            for text, pids in choices:
                b = QPushButton(text)
                b.setObjectName("scope")
                b.setCheckable(True)
                b.setChecked(sorted(cur) == sorted(pids))
                b.setStyleSheet("QPushButton#scope { text-align: left; padding: 4px 10px; }"
                                f"QPushButton#scope:checked {{ background: #2b3446; border-color: {ACCENT}; "
                                "color: #ffffff; font-weight: 600; }")
                b.clicked.connect(lambda _x=False, ps=pids: self._scope(ps))
                box.addWidget(b)
            self.hv.addLayout(box)
        elif k != "post":
            self.hv.addWidget(label(p.name, "small"))
        # measurements, in Inspect
        if self.tune and self.steps is not None and st != "pending":
            facts = self.steps.facts(p, k)
            if facts:
                self.bv.addWidget(self.group_title(_("Measurements")))
                self.bv.addWidget(kv(facts, pad=10))
                self.bv.addSpacing(6)
        if k == "calibration":              # a Calibration placed in parallel: its own frames
            from .ownframes import own_frames
            own_frames(self, node, p)
        if k == "etoiles":                  # what the block gives first: its two images, and where they go
            self.outputs(node)
        if k.partition("~")[0] == "fond":
            self.survey_row(p)
        draft = self._gradient_draft(p)                  # Inspect's Gradient: tuned as a draft (gradientedit.py)
        if draft is not None:
            self.bv.addWidget(self.group_title(_("Method")))
            self.bv.addWidget(draft.controls(p))
        elif k.partition("~")[0] in ("fond", "debruitage", "etoiles", "deconv", "synth"):     # Gradient 2 too (round 3)
            self.methods(p, k)
        if k == "fond" and not self.tune:            # issue #15: the samples are edited on the image, in Inspect
            b = QPushButton(_("Edit samples…"))
            b.setToolTip(_("Opens the block in Inspect: place, move or remove the samples and the excluded areas on "
                           "the image"))
            b.clicked.connect(self.openTune.emit)
            self.bv.addWidget(b, 0, Qt.AlignLeft)
            self.bv.addSpacing(6)
        if k == "crop":
            self.crop_zone(p)
        sk = node.ref                                  # a session's block: that session's settings (issue #43)
        groups = draft.groups(p) if draft is not None else self._groups(p, sk)   # the draft's method's settings
        units = [r.get("unit") for _t, rs in groups for r in rs]          # hidden rows too: the column stays put
        if k == "selection":
            units += [_("% of the best"), "px", _("× median")]
        self._unit_w = unit_column(units)
        extra = 0
        if k == "selection":
            groups, extra = self.selection_rule(p, groups)
            self.selection(p)
        if k == "empilement":
            self.stack_methods(p)
        if k == "post" and p.end:
            self.bv.addWidget(kv([(_("Output of"), block_title(p, p.end))]))
        if k == "etoiles":
            self.bv.addWidget(label(_("No setting here: the network is applied as it was trained. Its two images are "
                                      "adjusted in a Combine layers block, or each as a layer of Post."),
                                    "small", wrap=True))
        else:
            from .graphnode import block_per_filter
            off = _(COLOR_PER_FILTER) if k == "couleur" and block_per_filter(self.s, p, k) else ""
            self.settings(p, sk, groups, extra, off)
        self.bv.addStretch(1)

    # ------------------------------------------------------------ the block's draft (blockdraft.py)
    def _draft(self, node=None):
        """The model's draft of the block shown (or of ``node``), None without one."""
        d = getattr(self.s, "pending_change", None)
        node = self.node if node is None else node
        if not d or node is None or d.step != node.key or not node.paths:
            return None
        return d if set(d.pids) <= {q.pid for q in node.paths} else None

    @staticmethod
    def draft_change(d) -> dict | None:
        """The draft as one change of the panel's kind (a setting ``param``, settings ``params``, a method ``opt``;
        several: ``many``), with its words (``what``, ``short``; ``whats``, ``shorts`` for several)."""
        if not d:
            return None
        ents = list(d.vals.values())
        if len(ents) == 1:
            e = ents[0]
            return dict(e["ch"], what=e["what"], short=e["short"], owned=bool(e.get("owned")))
        whats, shorts = [e["what"] for e in ents], [e["short"] for e in ents]
        return dict(kind="many", changes=[dict(e["ch"]) for e in ents], what="; ".join(whats),
                    short=" · ".join(shorts), whats=whats, shorts=shorts, owned=all(e.get("owned") for e in ents))

    def _draft_paths(self, d) -> list:
        return [q for q in self.s.paths if q.pid in d.pids]

    def _draft_cost(self, d) -> str:
        """What Apply computes again and how long (the model's cost of the draft, read again when it changed)."""
        sig = repr(sorted((repr(k), repr(v)) for k, v in d.vals.items())) + repr(d.pids)
        if getattr(d, "cost_sig", None) != sig:
            d.cost_sig = sig
            try:
                d.cost = self.s.change_cost(self.draft_change(d), self._draft_paths(d)) \
                    if hasattr(self.s, "change_cost") else None
            except Exception:  # noqa: BLE001 - the cost is a hint: Apply works without it
                d.cost = None
        c = d.cost
        if c is None:
            return ""
        return c.text() if c.stages else _("Nothing up to date is computed again")

    def draft_bar(self, node, p):
        """The block's draft, pinned at the panel's top under its header: what changed (old → new), what Apply computes again and how
        long, and Apply, Try variant, Reset."""
        from .blockdraft import DraftBar
        d = self._draft(node)
        if d is None:
            return
        bar = DraftBar()
        ch = self.draft_change(d)
        bar.show_draft(ch.get("whats") or [ch["what"]], self._draft_cost(d))
        q = p if p.pid in d.pids else (self._draft_paths(d) or [p])[0]
        why = self.variant_why()
        if why:                                          # never an error: greyed, its reason on hover
            bar.b_variant.setEnabled(False)
            bar.b_variant.setToolTip(_("No variant: {why}").format(why=why))
        bar.apply.connect(self.draft_apply)
        bar.variant.connect(lambda: self.draft_variant(q))
        bar.reset.connect(self.draft_reset)
        self.bar = bar
        # pinned at the top, under the block's header, outside the scroll area: always seen while the settings scroll
        at = self._bar_at if self._bar_at is not None else self.hv.count()
        self.hv.insertWidget(at, bar)

    def draft_pending(self):
        """(block, its changes, what Apply computes again) of the model's draft, None without one (the question asked
        before its block is left)."""
        d = getattr(self.s, "pending_change", None)
        if not d:
            return None
        ch = self.draft_change(d)
        return d.title, ch.get("whats") or [ch["what"]], self._draft_cost(d)

    def draft_apply(self) -> bool:
        """Apply: the draft becomes the block's settings in its workflows, one step of the window's Undo."""
        d = self.s.pending_change
        if not d:
            return True
        ch, paths = self.draft_change(d), self._draft_paths(d)
        self.s.pending_change = None
        n = self.s.steps_count() if hasattr(self.s, "steps_count") else None
        try:
            notes = self.s.apply_change(paths, ch)
        except (ValueError, wfl.OptionRefused) as e:
            self.s.pending_change = d                     # refused: the draft stays, its reason said
            self.toast.emit(_(str(e)))
            self.changed.emit()
            return False
        names = ", ".join(q.name for q in paths)
        if ch.get("owned") and len(paths) == 1:          # its words name their owner (blockdraft.owned)
            self.s.log("{what}", what=ch["what"])
            said = ch["what"]
            if n is not None:                            # the step's words, whatever the graph's own said first
                self.s.name_steps_since(n, said)
        else:
            self.s.log("{what} · applied in {names}", what=ch["what"], names=names)
            said = _("{what} · applied in {names}").format(what=ch["what"], names=names)
        self.toast.emit(" · ".join([said] + [_(n) for n in notes] + ["Ctrl+Z"]))
        self.changed.emit()
        self.draftChanged.emit()
        return True

    def variant_why(self) -> str:
        """Why the draft has no Try variant ("" when it has one): the bar greys it, the leave question leaves it out."""
        d = getattr(self.s, "pending_change", None)
        if not d:
            return ""
        paths = self._draft_paths(d)
        if not paths or not hasattr(self.s, "variant_refusal"):
            return ""
        return self.s.variant_refusal(paths[0], self.draft_change(d))

    def draft_variant(self, p=None) -> bool:
        """Try variant: the draft on a variant of the workflow, what is computed stays as it is (a combination's graph
        settings go with the variant's copy of its block)."""
        d = self.s.pending_change
        if not d:
            return True
        paths = self._draft_paths(d)
        if p is None or p.pid not in d.pids:
            p = paths[0] if paths else None
        ch = self.draft_change(d)
        if p is None:
            return False
        self.s.pending_change = None
        try:
            q = self.s.add_variant(p, ch, f"{p.name} · {ch['short']}")
        except (ValueError, wfl.OptionRefused, NotImplementedError) as e:
            self.s.pending_change = d
            self.toast.emit(_("No variant: {why}").format(why=_(str(e))))
            self.changed.emit()
            return False
        self.s.log('Variant "{name}" created', name=q.name)
        self.variantMade.emit(q.pid, p.pid)
        self.draftChanged.emit()
        return True

    def draft_reset(self) -> bool:
        """Reset: the draft goes, the block shows its applied settings; nothing in the project changed."""
        self.s.pending_change = None
        self.changed.emit()
        self.draftChanged.emit()
        return True

    def propose(self, stage, name, value, suggested, what, short, same=False):
        """A change of setting: on a block with results computed and up to date, a draft of the block (shown at once,
        nothing outdated); else made at once. ``same``: the value is the applied one (it leaves the draft)."""
        self._propose(dict(kind="param", stage=stage, name=name, value=value, suggested=suggested), what, short, same)

    def propose_opt(self, key, value, what, short, same=False):
        """A change of option, such as a method."""
        self._propose(dict(kind="opt", key=key, value=value), what, short, same)

    @staticmethod
    def _change_id(c):
        if c["kind"] == "param":
            return "param", c["stage"], c["name"]
        if c["kind"] == "recipe":
            return "recipe", c["name"]
        if c["kind"] == "combine_type":
            return ("combine_type",)
        if c["kind"] == "combine":
            return ("combine",) + tuple(sorted((k, tuple(sorted(v)) if isinstance(v, dict) else None)
                                               for k, v in c["values"].items()))
        if c["kind"] == "method":
            return "method", c["key"]
        if c["kind"] == "params":
            return ("params",) + tuple((st, nm) for st, nm, _v in c["items"])
        return "opt", c.get("key")

    def _change_paths(self) -> list:
        """The workflows a change of the block shown goes to: the scope chosen, within the block's own workflows. The
        model's scope can still be another block's (Inspect showed a variant's block, then the same block of the graph
        was clicked again): the block shown wins, never another workflow's."""
        paths = self.s.scope_paths()
        node = self.node
        if node is None or not node.paths:
            return paths
        return [q for q in paths if q in node.paths] or list(node.paths)

    def layer_owner(self, p, lay) -> str:
        """The name of a Combine layers' layer of Post as its row shows it (the owner its steps name), the one Post
        would give it when it has none yet."""
        from .model import POST_PART_NAMES
        from .names import neutral
        from .post3 import layer_name, retitle
        d = dict(lay) if lay else {"kind": "workflow", "pid": p.pid,
                                   "name": neutral(p.name) + " · " + POST_PART_NAMES["combined"]}
        retitle(self.s, d)
        return layer_name(d)

    def _propose(self, ch, what, short, same=False, always=False, owned=False):
        """``always``: a draft whatever the block's results (the combination's settings, all of them the same way as
        its editor's, combineedit.py); else only on a block with results computed and up to date. ``owned``: ``what``
        names the setting's owner (blockdraft.owned), the way every block of the combination family names a step: said
        as it is, without the workflow it was applied in."""
        from .blockdraft import Draft
        from .graphnode import node_title
        s = self.s
        entry = {self._change_id(ch): dict(ch=ch, what=what, short=short, owned=owned)}
        d = self._draft()
        if d is not None:                                # the block holds a draft: the edit goes to it
            if d.put(entry, same=lambda _k, _v: bool(same)):
                self.changed.emit()
                self.draftChanged.emit()
            return
        if same and always:
            return
        paths = self._change_paths()
        try:
            cost = s.change_cost(ch, paths) if confirm_on() and hasattr(s, "change_cost") else None
            # ``always`` (a combination's settings): a draft whenever the block has a result to show, computed or
            # Outdated, as the Gradient block's (gradientedit.drafting); never computed, made at once as any block's
            has = always and any(s.state(q, st) in ("done", "stale") for q in paths
                                 for st in (s.all_stages(q)[:1] if hasattr(s, "all_stages") else []))
            if (has and confirm_on()) or (cost is not None and cost.lost):     # a draft, nothing outdated
                d = Draft(self.node.key, [q.pid for q in paths])
                d.title = node_title(s, self.node) if self.node.paths else block_title(paths[0], self.node.key)
                d.put(entry)
                s.pending_change = d
                self.draftChanged.emit()
            else:
                s.pending_change = None
                n = s.steps_count() if hasattr(s, "steps_count") else None
                notes = s.apply_change(paths, ch)
                if owned and len(paths) == 1:
                    s.log("{what}", what=what)
                    if n is not None:
                        s.name_steps_since(n, what)
                else:
                    s.log("{what} · {names}", what=what, names=", ".join(q.name for q in paths))
                if notes:
                    self.toast.emit(" · ".join(_(n) for n in notes))
        except NotInEngine:
            self.toast.emit("◇ " + _("Not in the engine yet."))
        except (ValueError, wfl.OptionRefused) as e:
            self.toast.emit(_(str(e)))
        self.changed.emit()

    def _draft_entries(self):
        d = self._draft()
        return [e["ch"] for e in d.vals.values()] if d is not None else []

    def pending_value(self, r):
        """The row of a setting as the block's draft has it (``applied``: its value in the workflow)."""
        r = dict(r, applied=r.get("value"), applied_changed=r.get("changed"))
        for c in self._draft_entries():
            if c["kind"] == "param" and c["stage"] == r.get("stage") and c["name"] == r.get("name"):
                return dict(r, value=r.get("suggested") if c["value"] is None else c["value"],
                            changed=c["value"] is not None)
            if c["kind"] == "params":
                for st, nm, v in c["items"]:
                    if st == r.get("stage") and nm == r.get("name"):
                        return dict(r, value=v)
        return r

    def draft_opt(self, key, default):
        """An option (a method) as the block's draft has it."""
        for c in self._draft_entries():
            if c["kind"] == "opt" and c.get("key") == key:
                return c["value"]
        return default

    def draft_param(self, stage, name, default):
        """A setting as the block's draft has it."""
        for c in self._draft_entries():
            if c["kind"] == "param" and c["stage"] == stage and c["name"] == name:
                return default if c["value"] is None else c["value"]
            if c["kind"] == "params":
                for st, nm, v in c["items"]:
                    if st == stage and nm == name:
                        return v
        return default

    # ------------------------------------------------------------ the method of a block
    def _draft_method(self, k) -> str | None:
        """The method (the views' key) the draft of block ``k`` holds, None when it holds none."""
        from .model import METHOD_OPT
        base = k.partition("~")[0]
        if base not in METHOD_OPT:
            return None
        if "~" in k or base == "synth":                 # a block of the graph only: its node's method
            want = next((c["method"] for c in self._draft_entries() if c["kind"] == "method" and c["key"] == k), None)
            return next((m["key"] for m in methods_of(base) if want is not None and m["engine_key"] == want), None)
        want = self.draft_opt(METHOD_OPT[base], None)
        return next((m["key"] for m in methods_of(base)
                     if want is not None and method_value(base, m["key"]) == want), None)

    def methods(self, p, k):
        """The ways of computing this block, as cards: what it does, where it runs, how long on this machine."""
        s = self.s
        from .model import METHOD_OPT
        cur = method_of(p, k)                           # a block placed twice ("fond~2"): its own node's (round 3)
        node_key = k
        again, k = "~" in k or k == "synth", k.partition("~")[0]          # Synthetic stars: a block of the graph only
        self.bv.addWidget(self.group_title(_("Method")))
        opt = METHOD_OPT[k]
        applied = cur
        cur = self._draft_method(node_key) or cur       # the block's draft: its method checked at once
        spec = prefs.spec()
        for m in methods_of(k):
            if m["new"] and not spec:
                continue
            on = m["key"] == cur
            ok = (s.gpu or m["runs"] != "gpu") and not m["new"]
            times = s.method_times(p, k, m["key"])          # read by the worker: None until it has
            why = ""
            if m["new"]:
                why = "◇ " + _("Not in the engine yet.")
            elif not ok:
                t = hm(times["cpu"][0]) if times and "cpu" in times else "…"
                why = _("Needs a GPU (≈ {t} on the CPU).").format(t=t)
                if on:
                    why = _("Computed earlier on a GPU; running it again here takes ≈ {t}.").format(t=t)
            if k == "debruitage" and m["key"] == "affine" and self._single_image(p):
                # issue #174: a single image has no half-stacks to adapt on: greyed, the reason on hover
                from ..stages.denoise import WHY_NO_ADAPTED
                ok, why = False, _(WHY_NO_ADAPTED)
            if k == "synth" and m["key"] == "instrument" and not on and hasattr(s, "state_info") and \
                    s.state_info(p, "astrometry") is None:      # the night test pass: chosen, it failed in 1 s
                ok, why = False, _("Needs the image's scale: place the Astrometry block in this workflow.")
            card = MethodCard(m, on, ok, times, "gpu" if s.gpu else "cpu", why)
            if not on and ok and again:
                card.clicked.connect(lambda ek=m["engine_key"], nm=m["name"], sh=m["short"], mk=m["key"]: self._propose(
                    dict(kind="method", key=node_key, method=ek), self._method_words(k, applied, nm), _(sh),
                    same=mk == applied))
            elif not on and ok:
                card.clicked.connect(lambda mk=m["key"], nm=m["name"], sh=m["short"]: self.propose_opt(
                    opt, method_value(k, mk), self._method_words(k, applied, nm), _(sh), same=mk == applied))
            self.bv.addWidget(card)

    def _single_image(self, p) -> bool:
        """Whether the workflow starts from an image file read as linear: its stack has no half-stacks."""
        from ..core.project2 import is_image, is_stretched
        w = self.s.p.workflow(p.pid)
        return is_image(w) and not is_stretched(w)

    @staticmethod
    def _method_words(k, applied, name) -> str:
        """"Method: Pretrained network → Adapted network": the applied method, then the one chosen."""
        old = next((_(m["name"]) for m in methods_of(k) if m["key"] == applied), None)
        if old is None:
            return _("Method: {name}").format(name=_(name))
        return _("Method: {old} → {new}").format(old=old, new=_(name))

    def stack_methods(self, p):
        """The stacking methods the engine offers, as cards; the method the engine chose is marked "Automatic" (with its
        reason under an "i"). Below, only the settings of the method shown."""
        from .settings import STACK_METHOD, colour_frames, method_advice, method_text, stack_methods
        keys = stack_methods(self.s, p)
        if colour_frames(self.s, p):                       # issue #57: said, not silently left out
            self.bv.addWidget(self.group_title(_("Method")))
            why = label(_("Classic stack: Bayer drizzle does not apply to frames already in colour (no mosaic of raw "
                          "colour samples to drop)."), "small", wrap=True)
            why.setObjectName("colour_no_drizzle")
            self.bv.addWidget(why)
            return
        if len(keys) < 2:
            return
        info = self.s.param_info(p, *STACK_METHOD)
        advice = method_advice(self.s, p)
        self.bv.addWidget(self.group_title(_("Method")))
        shown = self.draft_param(STACK_METHOD[0], STACK_METHOD[1], info.value)     # the block's draft, at once
        for key in keys:
            rec = advice is not None and advice[0] == key
            card = StackMethodCard(key, key == shown, rec, advice[1] if rec else "", not info.locked)
            if card.ok:
                name = method_text(key)[0]
                words = _("Stacking method: {old} → {new}").format(old=method_text(info.value)[0], new=name) \
                    if info.value in keys else _("Stacking method: {name}").format(name=name)
                card.clicked.connect(lambda k_=key, nm=name, w=words: self.propose(
                    STACK_METHOD[0], STACK_METHOD[1], k_, None, w, nm.lower(), same=k_ == info.value))
            self.bv.addWidget(card)
        if advice is None and self.s.state(p, "register") != "done":
            # the advice reads the registration (star size, coverage of the frames kept): none without it
            why = label(_("The automatic method shows once the registration is computed."), "small", wrap=True)
            why.setObjectName("advice_pending")
            self.bv.addWidget(why)

    def outputs(self, node):
        """The Stars block's two images, in the colours of its ports, and where each goes (its Stars and background
        blocks, Post as it is), or how to send it."""
        from .graphnode import STAR_OUTPUTS
        from .graphview.style import IMAGE_COL as COLOURS
        IMAGE_COL = {"starless": COLOURS["starless"], "stars": COLOURS["stars_only"]}
        pids = {q.pid for q in node.paths}
        layers = [x for x in self.s.post_layers() if x.get("kind") == "workflow" and x.get("pid") in pids]
        mine = [x for x in layers if x.get("part") == "combined"]          # its Combine layers blocks (their layers)
        self.bv.addWidget(self.group_title(_("Outputs")))
        names = {"starless": _("Starless image"), "stars": _("Stars alone")}
        wired = self._wired_outputs(node)
        via = self._wired_outputs(node, combiners=True) or {"starless": [], "stars": []}
        for what, _word in STAR_OUTPUTS:
            if wired is not None:                        # the graph's wires: the one truth of where each image goes
                to = list(wired[what])
            else:
                to = [block_title(None, "composition") + (f" ({self.s.view(x['pid']).name})" if len(node.paths) > 1
                                                          and self.s.view(x["pid"]) is not None else "") for x in mine]
                if any(x.get("part") == what for x in layers):
                    to.append(_("Post layer"))
            to = to or [_("unused: drag to Post or Composition")]
            lb = QLabel(f"<span style='color:{IMAGE_COL[what]}'>●</span> <b>{html.escape(names[what])}</b>"
                        + "".join(f"<br>&nbsp;&nbsp;&nbsp;→ {html.escape(t)}" for t in to))
            lb.setTextFormat(Qt.RichText)
            lb.setWordWrap(True)
            if len(node.paths) == 1:            # issue #8: sent to Post from here too, not only by dragging its dot
                row = QHBoxLayout()
                row.addWidget(lb, 1)
                p = node.paths[0]
                sent = any(x.get("pid") == p.pid and x.get("part") == what for x in self.s.post_layers())
                if sent:                                     # issue #29: a link to Post can be taken back
                    b = QPushButton(_("Out of Post"))
                    b.setToolTip(_("Take this image out of Post (its layers and their filters)"))
                    b.clicked.connect(lambda _c=False, w=what, pp=p: self._part_out_of_post(pp, w))
                elif via[what]:                              # already in Post through a combination: never added twice
                    b = QPushButton(_("To Post"))
                    b.setEnabled(False)
                    b.setToolTip(_("Already in Post through {name}").format(name=", ".join(via[what])))
                else:
                    b = QPushButton(_("To Post"))
                    b.setToolTip(_("This image as a layer of Post, as it is (no Combine layers "
                                   "block)"))
                    b.clicked.connect(lambda _c=False, w=what, pp=p: self._part_to_post(pp, w))
                b.setObjectName("part_to_post_" + what)
                fm = b.fontMetrics()                         # one width for both states: no jump when one is clicked
                b.setFixedWidth(max(fm.horizontalAdvance(_("To Post")), fm.horizontalAdvance(_("Out of Post"))) + 28)
                row.addWidget(b, 0, Qt.AlignTop)
                self.bv.addLayout(row)
            else:
                self.bv.addWidget(lb)
        if len(node.paths) == 1:
            nb = set_icon(QPushButton(_("Combine layers").replace("&", "&&")), "add", 16)
            nb.setToolTip(_("A layer of Post that puts the stars back on the starless image; each of the two keeps "
                            "its own settings"))
            nb.clicked.connect(lambda _c=False, pp=node.paths[0]: self._new_composition(pp))
            self.bv.addWidget(nb, 0, Qt.AlignLeft)
        self.bv.addSpacing(6)

    def _wired_outputs(self, node, combiners: bool = False) -> dict | None:
        """Where the graph's wires take a Stars/background block's two images: {"starless": [...], "stars": [...]},
        each the block it goes to by its graph title (a combination's input, a Combine layers, Synthetic stars) or
        "Post layer"; None when the graph is not at hand. The panel said "unused" for an image wired into a
        combination, reading only Post's layers (a beta tester's OIII starless image, wired into the S-H-O)."""
        s = self.s
        g, bm = getattr(s, "stored", None), getattr(s, "block_map", None)
        if g is None or bm is None:
            return None
        try:
            b = bm.block_of(node)
            if b is None:                                # a node of an earlier map: the block of the same workflows
                pids = {q.pid for q in node.paths}
                b = next((x for x, blk in g.blocks.items() if blk.kind == "stars" and bm.node(x) is not None
                          and bm.node(x).key == node.key and {q.pid for q in bm.node(x).paths} == pids), None)
        except Exception:  # noqa: BLE001 - a node the map does not know: as before
            return None
        if b is None or b not in g.blocks:
            return None
        from ..graphcore.rules import title
        out = {"starless": [], "stars": []}
        for w in g.wires:
            part = {"Starless": "starless", "Stars only": "stars"}.get(str(w.src[1]))
            if w.src[0] != b or part is None or not w.active or w.dst[0] not in g.blocks:
                continue
            dst = g.blocks[w.dst[0]]
            if combiners and dst.kind != "combine_layers":   # only the Combine layers blocks the image already feeds
                continue
            t = _("Post layer") if dst.kind == "post" else \
                s.layers_title(bm.node(w.dst[0])) if dst.kind == "combine_layers" and hasattr(s, "layers_title") \
                else title(g, w.dst[0], tr=_)
            if t not in out[part]:
                out[part].append(t)
        return out

    def _part_to_post(self, p, part):
        """One of the Stars block's images sent to Post as a layer of its own (as dragging its dot onto Post)."""
        from .graphnode import STAR_OUTPUTS
        self.s.add_post_layer(p.pid, part, self)
        self.s.log('{image} of "{name}" sent to Post', image=dict(STAR_OUTPUTS)[part], name=p.name)
        self.s.select(index=self.s.paths.index(p), step="etoiles")
        self.toast.emit(_('{image} · "{name}" to Post').format(image=_(dict(STAR_OUTPUTS)[part]), name=p.name)
                        + " · Ctrl+Z")                    # said, as the graph's menu (decision 11)

    def _part_out_of_post(self, p, part):
        """One of the Stars/background block's images sent as it is, taken out of Post (#29)."""
        from .graphnode import STAR_OUTPUTS
        if self.s.remove_post_part(p.pid, part, self):
            self.s.log('{image} of "{name}" taken out of Post', image=dict(STAR_OUTPUTS)[part], name=p.name)
            self.toast.emit(_('{image} of "{name}" taken out of Post').format(
                image=_(dict(STAR_OUTPUTS)[part]), name=p.name) + " · Ctrl+Z")
        self.s.select(index=self.s.paths.index(p), step="etoiles")

    def _new_composition(self, p):
        """A Stars and background block for this workflow's Stars block (as dragging a dot onto Composition)."""
        from .post3 import tr_name
        lid = self.s.add_post_layer(p.pid, "combined", self)
        self.s.log('Combine layers for "{name}"', name=p.name)
        self.s.sel_layer = lid
        self.s.select(index=self.s.paths.index(p), step="composition")
        self.s.scope = [p.pid]
        lay = self.s.post_layer(lid) or {}
        self.toast.emit(_('Layer "{name}" ({block}) to Post').format(
            name=tr_name(str(lay.get("name") or p.name)), block=block_title(None, "composition")) + " · Ctrl+Z")

    def _one_step(self, change):
        """A change of a Combine layers block whose layer is made real by it: one undo step (decision 7)."""
        with self.s.batch():
            change()

    def layers_summary(self, p, lay: dict):
        """What the Combine layers' editor sets (the block's graph settings, ``lay``: blend, stretch, sliders), in one
        look (as a combination's ``combination_summary``): how the stars go back, the stretch, the settings moved from
        their default; and Adjust, which opens the block in Inspect (greyed until its inputs are wired, the reason on
        hover)."""
        from ..render.sliders import BY_KEY as SLIDERS
        from .post3 import BLENDS, offset_text, slider_name
        from .postengine import STRETCH_NAMES, layer_stretch
        self.bv.addWidget(self.group_title(_("Settings")))
        self.bv.addWidget(label(_("Star blend mode: {how}").format(how=_(lay.get("blend") or BLENDS[0])), "small"))
        self.bv.addWidget(label(_("Stretch: {how}").format(how=_(STRETCH_NAMES[layer_stretch(lay)])), "small"))
        moved = [f"{slider_name(k, SLIDERS[k].name)} {offset_text(v)}" for k, v in (lay.get("sliders") or {}).items()
                 if k in SLIDERS and abs(float(v) - 2.0) >= 0.02]
        self.bv.addWidget(label(_("Moved: {what}").format(what=", ".join(moved)) if moved else
                                _("Every setting at its default"), "small", wrap=True))
        if not self.tune:
            b = QPushButton(_("Adjust"))
            b.setObjectName("adjust")
            if p is None:                                 # nothing wired into it yet: greyed, as a combination's
                b.setEnabled(False)
                b.setToolTip(_(ADJUST_UNWIRED))
            else:
                b.setToolTip(_("Opens Combine layers in Inspect: how the stars go back, the stretch and each setting, "
                               "tried as a draft on the image"))
            b.clicked.connect(self.openTune.emit)
            self.bv.addWidget(b, 0, Qt.AlignLeft)
        self.bv.addSpacing(6)

    def composition(self, node):
        """A Stars and background block: its layer of Post, recombining the Stars block's two images. How the stars go
        back and the sliders, the same as in Post; Open in Post. A workflow whose Post was never opened gets its layer
        here (the one Post would give it)."""
        from .model import is_fusion_view
        s = self.s
        p = node.paths[0] if node.paths else None         # None: placed on its own, its inputs to wire
        def lid():                                        # the layer is made at the first change, not by showing the
            if node.lid is None:                          # block (GUI exploration 3.6: a click made a layer)
                node.lid = s.add_post_layer(p.pid, "combined", self, keep_default=False)   # it is the default one
            s.sel_layer = node.lid
            return node.lid
        if node.lid is not None:
            s.sel_layer = node.lid
        lay = (s.post_layer(node.lid) if node.lid is not None else None) or {}
        top = QHBoxLayout()
        from .graphnode import node_title
        top.addWidget(label(node_title(s, node), "h1", wrap=True), 1)        # "Combine layers 2": as the graph names it
        st = self.graph_state(node)                  # the graph's state of the block (BlockMap), as everywhere
        top.addWidget(self.state_chip(node, st))
        x = QPushButton(_("Delete"))
        x.setToolTip(_("Take this block out of Post (the Stars/background block's images stay computed)"))
        x.clicked.connect(self.removeTool.emit)
        top.addWidget(x)
        self.hv.addLayout(top)
        if p is not None:
            self.hv.addWidget(label(self.shown_name(p), "small"))
        from .graphnode import BY_KEY
        self.bv.addWidget(label(_(BY_KEY["composition"]["what"]), "small", wrap=True))
        if p is None:                                     # as a combination placed on its own: what it waits for, its
            if node.waits:                                # inputs not wired, its settings and Adjust (greyed, why)
                self.bv.addWidget(label(_("Waiting: {why}").format(why=node.waits.rstrip(".")), "warn", wrap=True))
            self.layers_summary(None, {})                 # the summary first, then the inputs (a combination's order)
            self.bv.addWidget(self.group_title(_("Inputs")))
            self.bv.addLayout(self.wired_row(_("Starless image"), None, _("The workflow whose starless image (or whose "
                                                                          "Output, for a combination) this block "
                                                                          "combines")))
            self.bv.addLayout(self.wired_row(_("Stars"), None, _("The workflow whose stars this block puts back")))
            self.bv.addStretch(1)
            return
        if st != "done":
            self.bv.addWidget(label(_("To compute: Stars/background"),
                                    "warn", wrap=True))
        if node.waits:                                    # a side to wire: the block waits (issue #165)
            self.bv.addWidget(label(_("Waiting: {why}").format(why=node.waits.rstrip(".")), "warn", wrap=True))
        # the summary first (the block's graph settings, what its editor sets), then the inputs (a combination's order)
        try:
            graph = s.layers_graph(s.block_map.block_of(node)) if hasattr(s, "layers_graph") else lay
        except Exception:  # noqa: BLE001 - no map of the blocks now: its layer's
            graph = lay
        self.layers_summary(p, graph)
        self.bv.addWidget(self.group_title(_("Inputs")))
        stars_pid = lay.get("stars_pid", p.pid) if lay else p.pid
        back_pid = lay.get("pid", p.pid) if lay else p.pid
        # its two sides, as their wires on the graph choose them (the owner's rule: chosen with the wires)
        self.bv.addLayout(self.wired_row(
            _("Starless image"), back_pid,
            _("The workflow whose starless image (or whose Output, for a combination) this block combines"),
            None if is_fusion_view(s.view(back_pid)) else "starless"))
        self.bv.addLayout(self.wired_row(
            _("Stars"), stars_pid,
            _("The workflow whose stars this block puts back (its Stars/background block's stars alone, or the Output "
              "of a combination of stars)"),
            None if stars_pid is None or is_fusion_view(s.view(stars_pid)) else "stars"))
        self.bv.addSpacing(8)
        b = QPushButton(_("Open Post"))
        b.setObjectName("primary")
        b.setToolTip(_("Post, with this block's layer selected: the image, the same settings, masks and filters"))
        b.clicked.connect(lambda: self.openLayer.emit(node.lid if node.lid is not None else
                                                      s.default_post_layer(p.pid)))     # never an undo step (decision 7)
        self.bv.addWidget(b, 0, Qt.AlignLeft)
        self.bv.addStretch(1)

    def show_wire(self, name: str, note: str, actions: list):
        """A wire to Post selected (control round: the panel went empty): the layer it makes, its name, what it is,
        and its actions ((text, function, tooltip))."""
        clear(self.hv)
        clear(self.bv)
        self.folds.reset()
        self.details.hide()
        self.node = None                                  # no block: nothing of a block's to build again
        self._later.stop()                                # (the block chosen before, asked to build again)
        self.hv.addWidget(label(name, "h1", wrap=True))
        self.bv.addWidget(label(note, "dim", wrap=True))
        self.bv.addSpacing(8)
        row = QHBoxLayout()
        for text, fn, tip in actions:
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(lambda _c=False, f=fn: f())
            row.addWidget(b)
        row.addStretch(1)
        self.bv.addLayout(row)
        self.bv.addStretch(1)
        self._finish_sections()

    def state_chip(self, node, st=None) -> QLabel:
        """The state line of the block: the graph's word (``graph_state``); an Outdated block says why on hover (the
        setting changed, or the block upstream where the change was made)."""
        if self._draft(node) is not None:               # the block's draft: said where its state is read
            chip = QLabel(_("Draft"))
            chip.setObjectName("draft_state")
            chip.setStyleSheet(f"color: {WARN}; font-size: 9pt; font-weight: 600;")
            chip.setToolTip(_("Settings changed, not applied yet"))
            return chip
        st = st or self.graph_state(node)
        word = _(STATE_WORD[st])
        if st in ("running", "interrupted"):             # how far it runs, what the next run does after a stop
            try:
                g = self.s.block_map
                same = self._same_node(node)
                word, then = g.word(same, st) or word, g.detail(same, st)
            except (KeyError, ValueError, AttributeError, IndexError, TypeError):
                then = ""
        chip = QLabel(word)
        chip.setStyleSheet(f"color: {STATE_COLOR[st]}; font-size: 9pt;")
        if st == "done" and self._earlier_found(node):   # one truth: a result of an earlier version is not up to date
            from .graphnode import RECOMPUTE
            chip.setText(_("Earlier version"))
            chip.setStyleSheet(f"color: {WARN}; font-size: 9pt;")
            chip.setToolTip(_("Computed with an earlier version of its method: {action} to bring it up to date")
                            .format(action=_(RECOMPUTE)))
        elif st == "stale":
            try:
                why = self.s.block_map.why(self._same_node(node))
            except (KeyError, ValueError, AttributeError, IndexError):
                why = ""
            chip.setToolTip(_("Outdated: {why}").format(why=why) if why else "")
        elif st == "interrupted":
            chip.setToolTip(then)
        return chip

    def _earlier_found(self, node) -> list:
        """The (from, to) versions of the stages of this block computed with an earlier version of their method."""
        from .graphnode import node_earlier
        if self.tune:
            return []
        try:
            return node_earlier(self.s, node)
        except (KeyError, ValueError, AttributeError, IndexError, TypeError):
            return []

    def earlier_row(self, node, st) -> None:
        """A block whose result was computed with an earlier version of its method: one line saying so and the command
        that recomputes it with the current one (nothing is recomputed unless the user asks). Nothing for any other
        block, nor for one that is not up to date (a run computes it anyway)."""
        from .graphnode import RECOMPUTE, RECOMPUTE_TIP, earlier_words
        if st != "done":
            return
        found = self._earlier_found(node)
        if not found:
            return
        self.hv.addWidget(label(earlier_words(found), "small", wrap=True))
        b = QPushButton(_(RECOMPUTE))
        b.setObjectName("recompute")
        b.setToolTip(_(RECOMPUTE_TIP))
        b.clicked.connect(self.recompute.emit)
        self.hv.addWidget(b, 0, Qt.AlignLeft)

    def _same_node(self, node):
        g = self.s.block_map
        return (g.node_of(node.paths[0], node.ref) if node.paths else None) or node

    def output_word(self, q) -> str:
        """The state of the workflow's image for Post in a word ("Running · 40 %" while its last block runs)."""
        st = self.output_state(q)
        if st != "running":
            return _(STATE_WORD[st])
        g = self.s.block_map
        node = g._last_nodes().get(q.pid)
        return g.word(node, st) if node is not None else _(STATE_WORD[st])

    def output_state(self, q) -> str:
        """The state of the workflow's image for Post: the graph's state of the block that holds its Output."""
        g = self.s.block_map
        node = g._last_nodes().get(q.pid)
        return g.state(node) if node is not None else ("done" if q.rendered and q.computed else "pending")

    def graph_state(self, node):
        """The block's state as the graph shows it (round 3: a session's Calibration said "Up to date" never computed,
        the last block "Up to date" where the graph said "Outdated" for the Output it holds)."""
        from .graphnode import STATE_ORDER
        try:
            g = self.s.block_map
            same = g.node_of(node.paths[0], node.ref) if node.paths else None
            if same is not None:
                return g.state(same)
        except (KeyError, ValueError, AttributeError, IndexError):
            pass
        states = {block_state(self.s, q, node.key) for q in node.paths}
        return next((w for w in STATE_ORDER if w in states), "pending")

    def _scope(self, pids):
        d = self._draft()
        if d is not None:                                # the draft goes to the workflows chosen now
            d.pids = list(pids)
        self.s.scope = list(pids)
        if self.s.path is None or self.s.path.pid not in pids:
            self.s.current = self.s.index_of(pids[0])
        self.changed.emit()

    def group_title(self, text):
        return self.folds.title(text)                    # its look is the section title's own (layout.SectionTitle)

    # ------------------------------------------------------------ sections (issue #44)
    def _finish_sections(self):
        self.folds.finish((self.node.key.partition("~")[0] if self.node is not None else "") or "wire")
        self.sectionsChanged.emit()

    def resizeEvent(self, e):                                         # noqa: N802 - Qt's name
        super().resizeEvent(e)
        if self.corner is not None:
            from .layout import place_corner
            place_corner(self.corner, self)

    def selection_rule(self, p, groups):
        """The Selection block's top: the rule that decides which frames are left out, in plain words, and its setting
        rows. Returns the other groups, and how many Advanced rows were drawn here (for the Advanced settings count)."""
        title = _("Rule")
        rule = next((rs for t, rs in groups if t == title), [])
        rest = [(t, rs) for t, rs in groups if t != title]
        if not rule and settings_loading(self.s, p, "selection"):
            return groups, 0
        self.bv.addWidget(self.group_title(title))
        self.bv.addWidget(label(selection_rule_text(self.s, p), "small", wrap=True))
        for r in rule:
            if r["level"] == "normal" or (self.expert and r["level"] == "expert"):
                self.add_row(r)
        return rest, sum(r["level"] != "normal" for r in rule)

    def selection(self, p):
        s = self.s
        t, f = self.thresholds_shown()
        px = s.thresholds_unit() == "px"
        live = s.thresholds_active(p)
        self.bv.addWidget(self.group_title(_("Thresholds")))
        if not live:
            why = label(_("These thresholds act only when the frame selection is “{rule}”.").format(
                rule=texts.choice_label("thresholds", language())), "small", wrap=True)
            why.setObjectName("thresholds_reason")
            self.bv.addWidget(why)
        for name, val, unit, lo, hi, step, which in (
                (_("Minimum transparency"), t, _("% of the best"), 0, 100, 1, "t"),
                (_("Maximum FWHM") if px else _("Maximum star size"), f, "px" if px else _("× median"),
                 1 if px else 1, 20 if px else 5, 0.1, "f")):
            row = QHBoxLayout()                        # the columns of a setting row (CompactRow)
            row.setContentsMargins(4, 2, 2, 2)
            row.setSpacing(6)
            row.addWidget(name_label(name), 1)
            e = DoubleSpinBox()
            e.setLocale(QLocale())                     # a decimal comma in French
            e.setDecimals(decimals_shown(val, 0 if which == "t" else 1))
            e.setRange(lo, hi)
            e.setSingleStep(step)
            e.setValue(val)
            e.setFixedWidth(EDITOR_W)
            e.setEnabled(live)
            on_edited(e, lambda ed=e, wh=which: self._sel(ed.value(), wh))
            row.addWidget(e)
            row.addWidget(unit_label(unit, self._unit_w))
            room = QWidget()                               # where the ↺ of a setting row is
            room.setFixedSize(BACK_W, BACK_W)
            row.addWidget(room)
            self.bv.addLayout(row)
        s.request_selection()
        if s.state(p, "register") == "done":
            self.bv.addWidget(label(_("{kept} of {n} frames kept").format(kept=s.kept_frames(),
                                                                         n=s.selection_total()), "small"))
        else:
            self.bv.addWidget(label(_("The count appears once registration is computed."), "small", wrap=True))

    def thresholds_shown(self) -> tuple[float, float]:
        """The Selection's thresholds as the block's draft has them (else the settings')."""
        s = self.s
        t, f = s.thresholds_now()
        dt = self.draft_param("stack", "min_transparency", None)
        df = self.draft_param("stack", "max_fwhm_ratio", None)
        if dt is not None:
            t = 100 * float(dt)
        if df is not None:
            f = float(df) * (s.fwhm_median() or 1.0)
        return t, f

    def _sel(self, value, which):
        t, f = self.thresholds_shown()
        if which == "t" and abs(value - t) > 1e-9:
            self.propose_selection(value, f)
        elif which == "f" and abs(value - f) > 1e-9:
            self.propose_selection(t, value)

    def propose_selection(self, tmin, fmax):
        m = self.s.fwhm_median()
        ratio = round(fmax / m if m else fmax, 4)
        ch = dict(kind="params", items=[("stack", "min_transparency", round(tmin / 100, 4)),
                                        ("stack", "max_fwhm_ratio", ratio)])
        unit = "px" if m else "× median"
        t0, f0 = self.s.thresholds_now()
        same = abs(t0 - tmin) < 1e-6 and abs(f0 - fmax) < 1e-6
        self._propose(ch, _("Selection: transparency ≥ {t} %, FWHM ≤ {f} {unit}").format(
            t=f"{tmin:.0f}", f=number(fmax), unit=unit),
            _("selection {t} % / {f} {unit}").format(t=f"{tmin:.0f}", f=number(fmax), unit=unit), same=same)

    def _groups(self, p, k) -> list:
        """[(group title, [resolved settings])] of the block, with the half-stacks where they belong."""
        s = self.s
        drafted = f"{k.partition('~')[0]}:{self._draft_method(k)}"
        if drafted in CATALOG and drafted != catalog_key(p, k):      # a method chosen as a draft: its own settings
            groups = [(_(title), rs) for title, items in CATALOG[drafted]
                      if (rs := [r for r in (resolve(s, p, k, it) for it in items
                                             if it["kind"] == "engine" or prefs.spec()) if r is not None])]
            return groups
        groups = list(step_settings(s, p, k))
        if k == "empilement" and p.opts["debruitage"]:
            groups += [(_("Half-stacks") if g == _("Half-stacks") else _("Half-stacks") + f" · {g}", rs)
                       for g, rs in step_settings(s, p, "demi_piles")]
        return groups

    def settings(self, p, k, groups=None, extra_hidden=0, off_why=""):
        """The block's settings in their groups; ``off_why``: why none of them acts on its result now (each row greyed,
        the reason on hover)."""
        s = self.s
        groups = self._groups(p, k) if groups is None else groups
        if off_why:
            groups = [(g, [{**r, "off_why": off_why} for r in rs]) for g, rs in groups]
        if settings_loading(s, p, k) and not groups:
            err = next((s.params_error(p, st) for st in needed_stages(s, p, k) if s.params_error(p, st)), "")
            self.bv.addWidget(label(_("Settings unreadable: {why}").format(why=err) if err else
                                    _("Loading settings…"), "dim", wrap=True))
            return
        hidden = extra_hidden
        system = []
        for title, rs in groups:
            shown = [r for r in rs if r["level"] == "normal" or (self.expert and r["level"] == "expert")]
            hidden += sum(r["level"] != "normal" for r in rs)
            system += [r for r in rs if r["level"] == "system"]
            if not shown:
                continue
            self.bv.addWidget(self.group_title(title))
            for r in shown:
                self.add_row(r)
        if self.expert and system:
            self.bv.addWidget(self.group_title(_("Speed · memory")))
            for r in system:
                self.add_row(r)
        if hidden:
            self.bv.addSpacing(8)
            # a disclosure, as the reference photo editor's panels have: the chevron shows the advanced rows in their groups, or hides them
            ex = QPushButton(_("Advanced settings ({n})").format(n=hidden))
            set_icon(ex, "chevron_down" if self.expert else "chevron_right", 16, "dim")
            ex.setObjectName("disclosure")
            ex.setFlat(True)
            ex.setCursor(Qt.PointingHandCursor)
            ex.setStyleSheet("QPushButton#disclosure { text-align: left; border: none; padding: 2px 0; color: #b9c2cf; }"
                             f"QPushButton#disclosure:hover {{ color: {ACCENT}; }}")
            ex.setToolTip(_("Hide the advanced settings") if self.expert else _("Show the advanced settings"))
            ex.clicked.connect(lambda: self._expert(not self.expert))
            self.bv.addWidget(ex, 0, Qt.AlignLeft)

    def _gradient_draft(self, p):
        """Inspect's Gradient block with a result on screen: its editor, which keeps its changes as a draft."""
        ed = getattr(self, "grad_editor", None)
        if not self.tune or ed is None or self.node is None or self.node.key != "fond":
            return None
        return ed if ed.drafting(p) else None

    def add_row(self, r):
        p = self.s.path if self.node is not None and self.s.path in self.node.paths else None
        draft = self._gradient_draft(p) if p is not None and r.get("stage") == "gradient" else None
        if draft is not None:                      # Inspect's Gradient: the row shows and edits its draft
            row = CompactRow(draft.draft_row(r), self._unit_w)
            row.changed.connect(draft.draft_setting)
            row.focused.connect(self._focus)
            self.bv.addWidget(row)
            return
        row = CompactRow(self.pending_value(r), self._unit_w)    # a change waiting for its answer: shown typed
        row.changed.connect(self.set_setting)
        row.focused.connect(self._focus)
        self.bv.addWidget(row)
        if r["key"] == self.focus_key:
            self.details.show_setting(r)

    def _focus(self, r):
        self.focus_key = r["key"]
        self.details.show_setting(r)

    def _expert(self, on):
        self.expert = on
        self.refresh(self.node)

    def set_setting(self, r, value):
        """A setting was edited (value None: back to the suggestion)."""
        if r["kind"] == "new":
            return
        self.focus_key = r["key"]
        self._typing = False                             # its value is given (Enter): the panel shows what it made
        applied = r.get("applied", r["value"])           # the workflow's value (the row shows the draft's)
        same = (not r.get("applied_changed", r.get("changed"))) if value is None else value == applied
        old = fmt(applied, r["type"], r.get("choices"))
        new = fmt(r["suggested"] if value is None else value, r["type"], r.get("choices"))
        self.propose(r["stage"], r["name"], value, r["suggested"],
                     _("{label}: {old} → {new}").format(label=r["label"], old=old, new=new),
                     f"{r['label'].lower()} {new}", same=same)
