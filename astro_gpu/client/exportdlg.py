"""Export: the final image (and, if wanted, each layer and the masks), in a chosen format.

The image is the whole composition of Post at full resolution (each layer rendered by the engine on the whole grid),
composed in the render worker. Files go into the folder of the File line and nowhere else (the layers and the masks
into its subfolders ``layers`` and ``masks``); a folder inside the project's results is refused. The FITS file has
the astrometric solution (WCS) and the processing history in its header. What the engine does not have yet (XISF,
other colour profiles, the linear outputs) is shown in Spec mode only, disabled, marked ◇. The dialog is ``ExportDialog``.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QStandardItemModel
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)

from . import prefs
from .i18n import _, log_detail, plain_error, plural
from .icons import icon_only
from .imageview import slug
from .postengine import snapshot
from .services.render import ExportJob
from .widgets import WARN, cap_dialog, label, single_choice

#: display name -> the engine's format key (None: not in the engine yet)
FORMATS = {"TIFF 16-bit": "tiff16", "TIFF 32-bit float": "tiff32f", "FITS 32-bit float": "fits32f",
           "XISF 32-bit float": None, "PNG 16-bit": "png16", "JPEG": "jpeg"}
PROFILES = {"sRGB": True, "Adobe RGB (1998)": False, "Display P3": False, "Linear sRGB": False}
SIZES = {"Full resolution": 0, "Web (2048 px)": 2048, "Web (4096 px)": 4096}
#: the file each format gives (render/layers.export_rgb): name + suffix
SUFFIX = {"tiff16": "_16bit.tif", "tiff32f": "_32bit_float.tif", "png16": ".png", "jpeg": ".jpg", "fits32f": ".fits"}
KNOWN_EXTENSIONS = (".tif", ".tiff", ".jpg", ".jpeg", ".png", ".fits", ".fit")
#: the endings a name loses when the format changes: each format's own, and the plain extensions a name typed ends
#: with ("M82_FLOAT.tif" in JPEG gave "M82_FLOAT.tif.jpg")
KNOWN_ENDINGS = tuple(sorted(list(SUFFIX.values()) + [".tif", ".tiff", ".jpeg", ".fit"], key=len, reverse=True))


def split_file(text: str) -> tuple[str, str]:
    """The File line as (folder, base name): the name loses the ending the format adds."""
    p = Path(text.strip())
    name = p.name
    for end in KNOWN_ENDINGS:
        if name.lower().endswith(end):
            name = name[:-len(end)]
            break
    return (p.parent.as_posix() if text.strip() else ""), name


def inside(folder: Path, other: Path) -> bool:
    try:
        folder.resolve().relative_to(other.resolve())
        return True
    except (ValueError, OSError):
        return False


class ExportDialog(QDialog):
    def __init__(self, view, parent=None):
        super().__init__(parent)
        self.view = view
        self.worker = view.worker
        s = view.s
        self.pname = getattr(s, "name", "") or "image"
        version = s.post_version_label() if hasattr(s, "post_version_label") else ""
        self.file_base = " ".join(x for x in (self.pname, version) if x)      # the file carries the version (issue #82)
        root = getattr(s, "root", None)
        self.root = Path(root) if root else None
        self.files: list[str] = []
        self.error = ""
        self.running = False
        spec = prefs.spec()
        self.setWindowTitle(_("Export"))
        self.setMinimumWidth(640)
        cap_dialog(self)
        v = QVBoxLayout(self)
        v.addWidget(label(_("Export"), "h1"))

        def row(text, w, extra=None):
            h = QHBoxLayout()
            lb = QLabel(text)
            lb.setFixedWidth(150)
            h.addWidget(lb)
            h.addWidget(w, 1)
            if extra is not None:
                h.addWidget(extra)
            v.addLayout(h)
            return w

        self.fmt = QComboBox()
        self.fmt.setModel(QStandardItemModel(self.fmt))
        for name, key in FORMATS.items():
            if key is None and not spec:
                continue
            self.fmt.addItem(_(name) + ("  ◇" if key is None else ""), key)
            if key is None:
                self._disable(self.fmt, self.fmt.count() - 1)
        # every format shown at once: the list opens under the box, whole, never scrolled with JPEG out of sight
        self.fmt.setMaxVisibleItems(max(10, self.fmt.count()))
        self.fmt.setStyleSheet("QComboBox { combobox-popup: 0; }")
        row(_("Format"), self.fmt)
        self.prof = QComboBox()
        self.prof.setModel(QStandardItemModel(self.prof))
        for name, ok in PROFILES.items():
            if not ok and not spec:
                continue
            self.prof.addItem(_(name) + ("" if ok else "  ◇"), name)
            if not ok:
                self._disable(self.prof, self.prof.count() - 1)
        single_choice(self.prof)                         # sRGB alone: its text (D5)
        row(_("Color profile"), self.prof)
        self.size_cb = QComboBox()
        for name, px in SIZES.items():
            self.size_cb.addItem(_(name), px)
        row(_("Size"), self.size_cb)
        self.dest = QLineEdit(self.default_file("tiff16"))
        self.browse = icon_only(QPushButton(), "open", _("Choose the file"), 16)
        self.browse.setFixedWidth(max(30, self.browse.sizeHint().width()))
        self.browse.setToolTip(_("Choose the folder and the name of the file"))
        row(_("File"), self.dest, self.browse)
        self.warn = label("", "warn")
        self.warn.setWordWrap(True)
        v.addWidget(self.warn)
        # GUI exploration 4, Q3: layers whose image is a preview (an earlier result) are said, without blocking
        n = self.preview_layers()
        self.previews = label(plural(n, "{n} layer is a preview: an outdated result",
                                     "{n} layers are previews: outdated results"), "warn")
        self.previews.setWordWrap(True)
        self.previews.setVisible(n > 0)
        v.addWidget(self.previews)
        v.addWidget(label(_("Include"), "h2"))
        self.c_wcs = self._check(v, _("Astrometry (WCS) in header"), True)
        self.c_hist = self._check(v, _("Processing history (a file next to the image; in the header too for FITS)"),
                                  True)
        self.c_layers = self._check(v, _("Each layer as a separate file"), False)
        self.c_masks = self._check(v, _("The masks"), False)
        self.c_card = self._check(v, _("Attach the night card (a PNG beside the image)"), False)
        self.card = getattr(view, "card_source", None)
        if self.card is not None:
            self.card.loaded.connect(self._card_state)
            if not self.card.card_ready():
                self.card.refresh()                  # the read starts: its state is said below, "being read"
        self._card_state()
        # the annotations of Post's view, drawn into the picture (PNG, JPEG, TIFF): handy to show what the image is
        show = dict(getattr(view, "ann_show", None) or {})
        ah = QHBoxLayout()
        ah.addWidget(QLabel(_("Include annotations:")))
        self.c_grid = QCheckBox(_("Sky grid"))
        self.c_grid.setChecked(bool(show.get("grid")))
        self.c_names = QCheckBox(_("Object names"))
        self.c_names.setChecked(bool(show.get("objects")))
        ah.addWidget(self.c_grid)
        ah.addWidget(self.c_names)
        ah.addStretch(1)
        v.addLayout(ah)
        self.spec_boxes = []
        if spec:
            for text in (_("Each workflow's output, linear (FITS)"),):
                c = self._check(v, text + "  ◇", False)
                c.setEnabled(False)
                c.setToolTip("◇ " + _("Not in the engine yet."))
                self.spec_boxes.append(c)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setRange(0, 100)
        self.bar.hide()
        v.addWidget(self.bar)
        self.status = label("", "small")
        self.status.setWordWrap(True)
        v.addWidget(self.status)
        bb = QHBoxLayout()
        bb.addStretch(1)
        self.cancel = QPushButton(_("Cancel"))
        self.cancel.clicked.connect(self.reject)
        self.go = QPushButton(_("Export"))
        self.go.setObjectName("primary")
        self.go.clicked.connect(self._export)
        bb.addWidget(self.cancel)
        bb.addWidget(self.go)
        v.addLayout(bb)
        self.fmt.currentIndexChanged.connect(self._format_changed)
        self.dest.textChanged.connect(self._check_dest)
        self.dest.textChanged.connect(self._ready)
        self.dest.textChanged.connect(self.dest.setToolTip)
        self.browse.clicked.connect(self._browse)
        self.worker.progress.connect(self._progress)
        self.worker.exported.connect(self._done)
        self._recall()
        self._format_changed()

    # ------------------------------------------------------------ the fields
    @staticmethod
    def _disable(combo: QComboBox, i: int):
        it = combo.model().item(i)
        if it is not None:
            it.setFlags(it.flags() & ~Qt.ItemIsEnabled & ~Qt.ItemIsSelectable)

    def _card_state(self):
        """The night card can be attached once the registration is read; greyed, it says why."""
        ok = self.card is not None and self.card.card_ready()
        reading = not ok and self.card is not None and getattr(self.card, "card_loading", lambda: False)()
        self.c_card.setEnabled(ok)
        # while it is read (a second or so) its line says so: greyed that long, a reason on hover was never seen (B8)
        self.c_card.setText(_("Attach the night card (a PNG beside the image)") +
                            (" · " + _("reading the registration…") if reading else ""))
        # being read: the reason is not "no result", it is that it is not there yet
        self.c_card.setToolTip("" if ok else _("Reading the registration result...") if reading
                               else _("No registration result yet"))

    @staticmethod
    def _check(layout, text, on) -> QCheckBox:
        c = QCheckBox(text)
        c.setChecked(on)
        layout.addWidget(c)
        return c

    def preview_layers(self) -> int:
        """The shown workflow layers whose image is a preview (PostView.is_preview)."""
        view = self.view
        if not hasattr(view, "is_preview"):
            return 0
        return sum(1 for lay in getattr(view, "layers", []) or []
                   if lay.get("kind") == "workflow" and lay.get("visible", True) and view.is_preview(lay.get("pid")))

    # ------------------------------------------------------------ the last export of this project
    def _memory_key(self) -> str:
        return (self.root.as_posix() if self.root is not None else "") or self.pname

    def _recall(self):
        """What this project's last export chose (format, size, content) is proposed again, and the folder of the last
        export made in the application, of any project (setting ``export_folder``: the project's own folder only
        while there is none); a first export keeps the defaults."""
        last = (prefs.get("export_last") or {}).get(self._memory_key())
        if not isinstance(last, dict):
            last = {}
        for combo, key in ((self.fmt, "format"), (self.size_cb, "size"), (self.prof, "profile")):
            i = combo.findData(last.get(key))
            if i >= 0:
                combo.setCurrentIndex(i)
        for box, key in ((self.c_wcs, "wcs"), (self.c_hist, "history"), (self.c_layers, "layers"),
                         (self.c_masks, "masks"), (self.c_card, "card"), (self.c_grid, "grid"),
                         (self.c_names, "names")):
            if key in last:
                box.setChecked(bool(last[key]))
        folder = self.last_export_folder() or last.get("folder")
        if folder and not (self.problem_of(folder)):
            key = self.format_key()
            # the name chosen last time, when the user chose one (the default name follows the version shown)
            name = last.get("name") or slug(self.file_base)
            self.dest.setText(f"{folder}/{name}{SUFFIX[key]}")

    @staticmethod
    def last_export_folder() -> str:
        """The folder of the last export made in the application, '' when none or it is gone."""
        folder = prefs.get("export_folder")
        return str(folder) if folder and Path(str(folder)).is_dir() else ""

    def problem_of(self, folder: str) -> str:
        return "inside" if self.root is not None and inside(Path(folder), self.root / "store") else ""

    def _remember(self):
        """Called when an export starts: its choices become the next proposal for this project."""
        folder, name = split_file(self.dest.text())
        job = self.job()
        last = dict(format=job.format, size=job.size, profile=self.prof.currentData(), folder=folder,
                    name=name if name != slug(self.file_base) else None,
                    history=job.history, layers=job.each_layer, masks=job.masks, card=self.c_card.isChecked())
        for key, box in (("wcs", self.c_wcs), ("grid", self.c_grid), ("names", self.c_names)):
            if box.isEnabled():                          # a format that cannot take it keeps the earlier wish
                last[key] = box.isChecked()
        memory = dict(prefs.get("export_last") or {})
        last = {**(memory.get(self._memory_key()) or {}), **last}
        memory[self._memory_key()] = last
        prefs.set("export_last", memory)
        if folder:
            prefs.set("export_folder", folder)

    def default_file(self, fmt: str) -> str:
        base = self.root if self.root is not None else Path(prefs.last_folder()) / slug(self.pname)
        name = slug(self.file_base)
        return (base / "export" / name / (name + SUFFIX[fmt])).as_posix()

    def format_key(self) -> str:
        return self.fmt.currentData() or "tiff16"

    def _ready(self, *_a):
        """After an export, a change of the format or of the file starts the next one: the button says Export again
        (_export would otherwise just close the window), Cancel works, and the line about the previous file goes."""
        if self.running or self.go.text() != _("Close"):
            return
        self.go.setText(_("Export"))
        self.cancel.setEnabled(True)
        self.bar.hide()
        self.status.setStyleSheet("")
        self.status.setText("")

    def _format_changed(self, *_a):
        self._ready()
        key = self.format_key()
        folder, name = split_file(self.dest.text())
        self.dest.setText(f"{folder}/{name}{SUFFIX[key]}" if folder else name + SUFFIX[key])
        # an option the format does not take shows unticked (greyed), and comes back as the user left it
        fits = key == "fits32f"
        for c, on in ((self.c_wcs, fits), (self.c_grid, not fits), (self.c_names, not fits)):
            if c.isEnabled() and not on:
                c.setProperty("wish", c.isChecked())
            if on and not c.isEnabled():
                c.setChecked(bool(c.property("wish")) if c.property("wish") is not None else c.isChecked())
            elif not on:
                c.setChecked(False)
            c.setEnabled(on)
        self.c_wcs.setToolTip("" if fits else _("Only the FITS file has a header."))
        why = self.view.ann_problem() if fits and hasattr(self.view, "ann_problem") else ""
        if fits and why:                                  # no plate solution to write: greyed, unticked, the reason
            self.c_wcs.setChecked(False)
            self.c_wcs.setEnabled(False)
            self.c_wcs.setToolTip(why)
        why = self.view.ann_problem() if hasattr(self.view, "ann_problem") else ""
        for c in (self.c_grid, self.c_names):
            c.setToolTip(_("A FITS file stays clean: its header holds the astrometric solution.") if key == "fits32f"
                         else why or _("Drawn into the picture, as Post shows them."))
            if why and not fits:                          # nothing to draw (the night test pass: ticked, drew nothing)
                c.setChecked(False)
                c.setEnabled(False)
        self._check_dest()

    def _browse(self):
        """A Save dialog for the file: its folder and its name, with the format's ending (a name typed in a folder
        picker made a folder)."""
        folder, name = split_file(self.dest.text())
        key = self.format_key()
        ext = SUFFIX[key]
        start = f"{folder or prefs.last_folder()}/{name or slug(self.file_base)}{ext}"
        path, _f = QFileDialog.getSaveFileName(self, _("Choose the file"), start,
                                               f"{self.fmt.currentText().strip(' ◇')} (*{ext[ext.rfind('.'):]})")
        if path:
            p = Path(path)
            stem = p.name[:-len(ext)] if p.name.lower().endswith(ext.lower()) else p.stem if p.suffix.lower() in                 KNOWN_EXTENSIONS else p.name
            prefs.remember_folder(p.parent.as_posix())
            self.dest.setText(f"{p.parent.as_posix()}/{stem or slug(self.file_base)}{ext}")

    def problem(self) -> str:
        """Why the export cannot start (shown under the File line), or ''."""
        folder, name = split_file(self.dest.text())
        if not folder or not name:
            return _("Choose a folder and a name.")
        if self.root is not None and inside(Path(folder), self.root / "store"):
            return _("This folder is inside the project's results: choose another.")
        return ""

    def _check_dest(self, *_a):
        why = self.problem()
        folder, name = split_file(self.dest.text())
        replaces = (not why and folder and (Path(folder) / (name + SUFFIX[self.format_key()])).exists())
        self.warn.setText(why or (_("A file of this name exists: it will be replaced.") if replaces else ""))
        self.warn.setStyleSheet(f"color: {WARN};")
        if not self.running:
            self.go.setEnabled(not why)

    # ------------------------------------------------------------ the job
    def job(self) -> ExportJob:
        folder, name = split_file(self.dest.text())
        return ExportJob(layers=snapshot(self.view.layers), crop=getattr(self.view, "crop", None), folder=folder, name=name, format=self.format_key(),
                         size=int(self.size_cb.currentData() or 0), wcs=self.c_wcs.isEnabled() and self.c_wcs.isChecked(),
                         history=self.c_hist.isChecked(), each_layer=self.c_layers.isChecked(),
                         masks=self.c_masks.isChecked(), project_name=self.pname,
                         facts=self.view.s.export_facts(self._image_pids())
                         if hasattr(getattr(self.view, "s", None), "export_facts") else None,
                         annotations={"grid": self.c_grid.isEnabled() and self.c_grid.isChecked(),
                                      "objects": self.c_names.isEnabled() and self.c_names.isChecked()})

    def _card_facts(self):
        """What the picture is made of (the FITS export's facts), for the card to say."""
        s = getattr(self.view, "s", None)
        return s.export_facts(self._image_pids()) if hasattr(s, "export_facts") else None

    def _image_pids(self) -> list:
        """The workflows the exported picture is made of: those of its visible layers, a Combine layers layer through
        both its sides (its stars' workflow too)."""
        out: list = []
        for lay in getattr(self.view, "layers", []):
            if lay.get("kind") != "workflow" or not lay.get("visible", True):
                continue
            for pid in (lay.get("pid"), lay.get("stars_pid") if lay.get("part") == "combined" else None):
                if pid is not None and pid not in out:
                    out.append(pid)
        return out

    def _export(self):
        if self.go.text() == _("Close"):
            self.accept()
            return
        self.start()

    def start(self):
        """Hand the export to the render worker (the images are composed there, not here)."""
        why = self.problem()
        if why:
            self._check_dest()
            return
        self._remember()
        self.running = True
        self.error, self.files = "", []
        # the whole image is composed before any fraction is known (minutes on a processor alone): the bar says it is
        # busy, and the line what it does (the tutorials' film: a bar at 0 and nothing said for 2 to 4 minutes)
        self.status.setStyleSheet("")
        self.status.setText(_("Composing the image…"))
        self.bar.setRange(0, 0)
        self.bar.show()
        self.go.setEnabled(False)
        self.dest.setEnabled(False)
        self.worker.export(self.job())

    def _progress(self, f, _msg):
        if self.running and f > 0:
            self.bar.setRange(0, 100)
            self.bar.setValue(int(100 * f))

    def _done(self, files, error):
        if not self.running:
            return
        self.running = False
        self.bar.setRange(0, 100)
        self.cancel.setEnabled(True)
        self.dest.setEnabled(True)
        self.go.setEnabled(True)
        if error:
            self.error = error
            self.bar.hide()
            self.status.setText(_("Export stopped.") if error == "stopped"
                                else _("The export failed: {why}").format(why=plain_error(error)))
            if error != "stopped":
                log_detail(getattr(self.view, "s", None), error.splitlines()[-1])     # the program's error: in the Log only
            self.status.setStyleSheet(f"color: {WARN};")
            return
        folder, name = split_file(self.dest.text())
        if self.c_card.isChecked() and self.c_card.isEnabled():
            files = list(files) + self.card.save_cards(folder, Path(name).stem, self._card_facts())
        self.files = files
        self.bar.setValue(100)
        self.status.setText(plural(len(files), "{n} file written to {folder}", "{n} files written to {folder}",
                                   folder=folder))
        self.status.setStyleSheet("")
        self.go.setText(_("Close"))
        self.cancel.setEnabled(False)

    def reject(self):
        if self.running:
            # the engine stops at the end of the step it is in (a minute on a processor alone): said at once
            self.worker.cancel_export()
            self.status.setText(_("Stopping…"))
            self.cancel.setEnabled(False)
            return
        self._disconnect()
        super().reject()

    def accept(self):
        self._disconnect()
        super().accept()

    def _disconnect(self):
        for sig, slot in ((self.worker.progress, self._progress), (self.worker.exported, self._done)):
            try:
                sig.disconnect(slot)
            except (RuntimeError, TypeError):
                pass
