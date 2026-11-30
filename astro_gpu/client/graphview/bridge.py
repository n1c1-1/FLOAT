"""The only place where the page's widgets touch the document: it keeps the current document, caches the Drawing
between two changes (a repaint never lays out again) and turns the Result of an operation into signals (a toast, a
selection, a block to show).

Nothing is computed here: the drawing, the drop places, the texts and the legality all come from the core through
``Doc``. If the core changes a signature, only ``document.Doc`` and this file follow.
"""
from __future__ import annotations

import logging

from PySide6.QtCore import QObject, Signal

from ...graphcore import combos
from ...graphcore.shapes import Result
from ..i18n import _
from ..names import shown
from .document import FAILED, Doc, MemoryDocument

log = logging.getLogger(__name__)

#: the selection id of the Project block
PROJECT = "project"
#: the selection id of a row's Align on (its badge clicked: its settings in the panel): "align:<row id>"
ALIGN = "align:"


def align_row(ident):
    """The row whose Align on a selection id names, or None."""
    return ident[len(ALIGN):] if isinstance(ident, str) and ident.startswith(ALIGN) else None


class Bridge(QObject):
    changed = Signal()            # the graph (or its view state) changed: everything is drawn again
    states_changed = Signal()     # only the run states changed
    toast = Signal(str)           # a sentence for the toast (and the window's status line)
    selection = Signal(object)    # the selected id (block, row) or None
    replaced = Signal()           # another document was installed
    rich_toast = Signal(object, object)       # (text or function, links or function): a toast with links (file drops)
    toast_close = Signal()                    # an Undo or a Redo was made: the toast that offered the Undo goes
    rich_toast_refresh = Signal()             # the text of a function toast changed (a background listing moved on)
    files_chosen = Signal()                   # a FILE cell of the table was selected: the panel shows what it holds
    appeared = Signal(object)     # the block a gesture made (the one of the kind dropped): shown on screen
    acted = Signal(str, object)   # an operation the bridge applied was accepted: (its name, its Result)

    def __init__(self, document=None, parent=None):
        super().__init__(parent)                          # the page's: it goes with the page (no cycle kept by Qt)
        self.doc = Doc(document if document is not None else MemoryDocument())
        self._drawing = None
        self._drawn_for = None        # (graph object, revision) the cached Drawing was laid out for
        self._drops = None
        self.file_cell = None         # (owner, kind) of the selected file cell of the table
        self.go_common = None         # set by the table host: selects the Common cell of a kind
        self.last_shown = ()          # ids the last accepted gesture made (kept for the checks of the window fuzz)
        self.to_show = ()             # ids the last accepted gesture made (focus, created): the canvas shows them
        self.open_entries = {}        # (owner, kind) -> entries unfolded in the files panel (kept over a redraw)

    @property
    def drops(self):
        """The files dropped on Session targets (graph_drops.py), made when first needed."""
        if self._drops is None:
            from .graph_drops import GraphDrops
            self._drops = GraphDrops(self)
        return self._drops

    # ------------------------------------------------------------------ the document
    @property
    def document(self):
        return self.doc.document

    def install(self, document):
        guard = self.doc.guard                           # the page's question before a gesture stays with it
        self.doc = Doc(document)
        self.doc.guard = guard
        self.file_cell = None
        self._drawing = None
        if self._drops is not None:                      # another project: none of the listings is its own
            self._drops.reader.forget()
        self.replaced.emit()
        self.changed.emit()
        self.selection.emit(self.selected)

    @property
    def graph(self):
        return self.doc.graph

    @property
    def view(self):
        return self.doc.view

    # ------------------------------------------------------------------ reading
    def _key(self):
        return id(self.doc.graph), getattr(self.doc.document, "revision", None)

    def stale(self) -> bool:
        """The document changed outside the page (the project model's other views: Post, the panel, the sources): the
        cached Drawing is not the graph's."""
        return self._drawing is None or self._drawn_for != self._key()

    def drawing(self):
        if self._drawing is not None and self._drawn_for != self._key():
            self._invalidate()                # changed outside the page: laid out again, a selection gone dropped
        if self._drawing is None:
            self._drawing = self.doc.layout()
            self._drawn_for = self._key()
        return self._drawing

    def places(self, kind=None, block=None):
        return self.doc.places(kind=kind, block=block)

    @property
    def selected(self):
        return self.doc.view.get("selected")

    def block(self, b):
        return self.doc.graph.blocks.get(b)

    def row_of(self, b):
        """The row (Row object) a block belongs to, or None (Post, unknown)."""
        for r in self.doc.graph.rows:
            if b in r.blocks or any(b in n for n in r.nights):
                return r
        return None

    def row(self, row_id):
        for r in self.doc.graph.rows:
            if r.id == row_id:
                return r
        return None

    def say(self, message) -> str:
        return self.doc.say(message)

    # ------------------------------------------------------------------ writing
    def _invalidate(self):
        self._drawing = None
        fc = self.file_cell
        if fc is not None and fc[0] != "common" and fc[0] not in self.doc.graph.blocks:
            self.file_cell = None             # the session of the selected file cell is gone (undo, delete)
        sel = self.doc.view.get("selected")   # what was selected may be gone (undo, delete): nothing is selected
        if sel and sel != PROJECT and sel not in self.doc.graph.blocks and self.row(sel) is None and \
                self.row(align_row(sel)) is None:
            self.doc.view["selected"] = None

    def act(self, name, /, quiet=False, undo=False, **kw):
        """One operation, then the signals. quiet: True = no toast at all; "refusal" = no toast for a refusal.
        undo: its toast carries an Undo link (a copy made by a key: the table's has one).
        The operation's name is positional only: an operation's own ``name=`` (rename_row, rename_night) goes into
        ``kw``. -> the Result."""
        before = self.doc.graph
        res = self.after(self.doc.apply(name, **kw), quiet, kw.get("kind"), before=before, undo=undo)
        if res.ok:
            self.acted.emit(name, res)
        return res

    def act_many(self, steps, quiet=False):
        """Several operations as one undo step, then the signals. -> the Result."""
        before = self.doc.graph
        res = self.doc.apply_many(steps)
        return self.after(res, quiet, before=before)

    #: the recipe a Combination card places (the palette's list of the application's recipes: graphcore.combos)
    combo_type = combos.DEFAULT

    def _kw(self, name, kw) -> dict:
        """The arguments of a place's or a card's operation; a Combination of the recipe chosen in the palette's list,
        placed as that recipe and named by it in one step (never an "S-H-O 2" made an HOO after)."""
        kw = dict(kw or {})
        if kw.get("kind") == "combine" and name == "add_block" and self.combo_type != combos.DEFAULT:
            kw["type"] = self.combo_type
        return kw

    def drop(self, place):
        """Drop on a Place: its operation (a refused place gives its reason)."""
        if not place.lit:
            res = Result(False, reason=place.reason)
            self.after(res, False)
            return res
        name, kw = place.op
        held = self._held_once(kw) if place.kind == "insert" else None   # a branch is another chain
        if held is not None:               # a second Color in a chain: said, the one there selected (drag and click)
            from .style import kind_title
            self.doc.view["selected"] = held
            self.selection.emit(held)
            res = Result(False, reason=_("{block}: already in this chain").format(block=kind_title(kw["kind"])))
            self.after(res, False)
            return res
        before = self.doc.graph
        kw = self._kw(name, kw)
        res = self.doc.apply(name, **kw)
        return self.after(res, False, kw.get("kind"), before=before)

    #: the blocks a chain holds once although the model allows several (the colour is calibrated once)
    ONCE_PER_CHAIN = ("color",)

    def _held_once(self, kw):
        """The block of the chain a drop or a click would repeat (a second Color in its chain), or None."""
        kind = kw.get("kind")
        if kind not in self.ONCE_PER_CHAIN:
            return None
        row = self.row((kw.get("at") or {}).get("row"))
        return next((b for b in (row.blocks if row is not None else []) if self.block(b) is not None
                     and self.block(b).kind == kind), None)

    def add_combination(self, **kw):
        """The Combination card double-clicked: placed at its natural place, of the recipe chosen in its list."""
        return self.act("add_block", **self._kw("add_block", {"kind": "combine", **kw}))

    def _drawable(self, back=None) -> bool:
        """The graph a change gave can be drawn; when its drawing raises, the error is logged and ``back()`` takes the
        change back (an undo, or the redo of an undo): nothing of it reaches Qt."""
        self._invalidate()
        try:
            self.drawing()
            return True
        except Exception:  # noqa: BLE001 - the page never lets the core's error reach Qt
            log.exception("graph page: the graph a gesture gave cannot be drawn")
            self._drawing = None
            if back is not None:
                back()
            self._invalidate()
            return False

    def after(self, res, quiet=False, kind=None, before=None, undo=False):
        if res.ok and not self._drawable(self.doc.undo if before is not None and self.doc.graph is not before else None):
            res = Result(False, reason=FAILED)
            quiet = False
        if res.ok:
            made = res.created or {}
            new = next((b for b in made.get("blocks", []) if kind and self.block(b) is not None
                        and self.block(b).kind == kind), made.get("block"))
            if res.focus is not None and (res.focus in self.doc.graph.blocks or self.row(res.focus) is not None):
                self.doc.view["selected"] = res.focus         # a wire id is not a selection of the panel
            self.to_show = tuple(x for x in (res.focus, new) if x is not None and (
                x in self.doc.graph.blocks or self.row(x) is not None))
            self.last_shown = self.to_show
            self.changed.emit()
            self.selection.emit(self.selected)
            if new is not None:
                self.appeared.emit(new)
            if res.toast and quiet is not True:
                note = self.take_stale()
                coming = self._stale_coming()
                said = self.say(res.toast)
                r = self.row_of(new) if new is not None and kind else None
                from ...graphcore.model import JOIN_KINDS
                if r is not None and self.block(new) is not None and self.block(new).kind in JOIN_KINDS:
                    said = _("{block} added").format(block=self.doc.title(new))     # its one name (a row of its own)
                elif r is not None and self.block(new) is not None and self.block(new).kind == "image"                         and not (self.block(new).source or {}).get("path"):
                    from .style import kind_title      # no file yet: its workflow's name is a placeholder, never said
                    said = _("{block} added").format(block=kind_title("image"))
                elif r is not None and self.block(new) is not None:  # what was done, never the place's bubble
                    from .style import kind_title
                    said = _("{block} added to “{workflow}”").format(block=kind_title(self.block(new).kind),
                                                                      workflow=shown(r.name))
                if note or coming is not None:    # computed results made stale, or work added: said, with Undo
                    if note:
                        self.rich_toast.emit(said + " · " + note, [(_("Undo"), "undo")])
                    else:                         # the action at once, what it computes again once the states are read
                        self._toast_completed(said, coming)
                elif undo:
                    self.rich_toast.emit(said, [(_("Undo"), "undo")])
                else:
                    self.toast.emit(said + " · Ctrl+Z")
        elif res.reason and not quiet:
            self.toast.emit(self.say(res.reason))
        return res

    def _stale_coming(self):
        """The revision whose stale results the project model says once its worker has read the states, or None."""
        m = getattr(self.doc.document, "model", None)
        rev = getattr(m, "stale_coming", None) if m is not None else None
        if rev is not None:
            m.stale_coming = None
        return rev

    def _toast_completed(self, said, rev):
        """The gesture's toast said at once ("Gradient switched off · Full", with Undo), completed in place with what
        it computes again and the time when the project model has read the states (a later edit: left as it is)."""
        m = self.doc.document.model
        note = [""]
        self.rich_toast.emit(lambda: said + (" · " + note[0] if note[0] else ""), [(_("Undo"), "undo")])

        def done():
            if m.revision != rev:
                return
            note[0] = self.take_stale()
            if note[0]:
                self.rich_toast_refresh.emit()
        m.after_states(done)

    def take_stale(self) -> str:
        """What the gesture just applied made stale ("Computes again: Denoise, Color · ≤ 1 min") or added ("To compute: …"),
        once; "" when nothing (the project model's ``last_stale``)."""
        m = getattr(self.doc.document, "model", None)
        c = getattr(m, "last_stale", None) if m is not None else None
        if c is None:
            return ""
        m.last_stale = None
        return c.text()

    #: the window's Undo and Redo, (undo, redo): its one entry point, so that Ctrl+Z, Edit > Undo and a notice's Undo
    #: link do the same thing on every page; None (a page alone): the graph's own history
    history = None

    def undo(self):
        self.toast_close.emit()
        if self.history is not None:
            return self.history[0]()
        return self.undo_graph()

    def redo(self):
        self.toast_close.emit()
        if self.history is not None:
            return self.history[1]()
        return self.redo_graph()

    def undo_graph(self):
        """The graph's last step undone (the window's Undo calls it on the graph's page)."""
        was = self.selected
        return self._after_history(self.doc.undo(), "undo", was)

    def redo_graph(self):
        was = self.selected
        return self._after_history(self.doc.redo(), "redo", was)

    def _after_history(self, res, what="undo", was=None):
        if res.ok and not self._drawable(self.doc.redo if what == "undo" else self.doc.undo):
            res = Result(False, reason=FAILED)
        if res.ok:
            self._invalidate()
            self.changed.emit()
            self.selection.emit(self.selected)
            if res.toast:
                self.toast.emit(self.say(res.toast))
        elif res.reason:
            self.toast.emit(self.say(res.reason))
        return res

    def choose_files(self, owner, kind):
        """A file cell of the table: the right panel shows its list (no block is selected)."""
        self.file_cell = (owner, kind)
        self.doc.view["selected"] = None
        self.selection.emit(None)
        self.files_chosen.emit()

    #: f(ident) -> True when the selection must stay (a change of the panel waits for its answer: asked first)
    hold = None

    def choose(self, ident):
        """Select an id (view state, never undone)."""
        if self.hold is not None and ident != self.doc.view.get("selected") and self.hold(ident):
            return
        if self.file_cell is not None:
            self.file_cell = None
            self.doc.view["selected"] = ident
            self.selection.emit(ident)
            return
        if self.doc.view.get("selected") != ident:
            self.doc.view["selected"] = ident
            self.selection.emit(ident)

    def view_changed(self):
        """The view dict was changed by a view-only operation (fold, mode): draw again."""
        self._invalidate()
        self.changed.emit()

    def check_wire(self, src, src_port, dst, dst_port) -> str:
        """"" if a wire src.src_port -> dst.dst_port would be accepted, else the reason (nothing changes)."""
        return self.doc.wire_check(src, src_port, dst, dst_port) or ""

    def run_states_changed(self):
        self.states_changed.emit()

    def tr(self, s: str) -> str:
        return _(s)
