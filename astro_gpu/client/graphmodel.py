"""GraphEditing: the project model's editing of the workflows, with the stored graph (graphcore) as the truth.

Built beside ``ProjectModel`` (INTEGRATION §1, §12 step 4), mixed in ahead of it: ``class M(GraphEditing,
ProjectModel)``. The definition the engine runs (``self.p``, a ``Project2``) is compiled from the graph after every
change, into the SAME object (``id(model.p)`` never changes: the engine's per-project context is kept); the readers of
the model (states, keys, costs, Post, the views' ``graph(p)``...) keep reading it.

* ``apply(steps)``: graph core operations as ONE undo step (``operations.apply_many``), compiled into ``self.p``; the
  wires to Post a gesture removes take the image out of every version of Post (engine review 3, ``graphcore.post``).
* ``document``: what the new graph page edits (graphview/document.py): its ``graph``, ``view``, ``apply``, ``undo``...
  A separate object, because the page's names (``graph``, ``view``, ``state``, ``cost``, ``can_undo``) are names the
  model already serves with other meanings, which Post and the panel call.
* Every facade the panel, Post, Inspect, Sources, the calibration panel, the run and the services call keeps today's
  signature; a writer is re-expressed on core operations (or, where the core has no operation for it, on a copy of
  the stored graph edited in place, checked, then committed the same way). A writer not ported yet raises
  ``NotImplementedError`` with its name.
* What the kept parts of the model still write straight into the definition (the frames excluded by hand, a
  calibration frame left out, files of a session) is taken into the graph before the next step ("absorbed"). Any other
  change found in the definition that the graph did not make rebuilds the graph from the definition (INTEGRATION §7:
  "changed outside FLOAT"), counted in ``graph_rebuilds``.

Undo (§9): the snapshot keeps today's 9-tuple; index 0 is the graph's JSON (the frames excluded by hand and the view
left out: an exclusion is never a step), index 3 None, index 4 Post's JSON.
"""
from __future__ import annotations

import copy
import json
import os
from contextlib import contextmanager
from pathlib import Path

from ..graphcore import combos
from ..graphcore import model as gm
from ..graphcore.compile import compile_into
from ..graphcore.convert import convert
from ..graphcore.msg import M, say
from ..graphcore.operations import apply_many, new_view, normalise, owned_stages
from ..graphcore.shapes import Result
from . import journal
from .graphnode import BlockMap
from .i18n import _, number, quoted

#: the model's own name of a graph block kind that is not a node of its own engine name
_VIEW_OF_NAME = {"combine": "fusion", "session": "session", "calibration": "calibration", "image": "image",
                 "combine_layers": "composition"}
#: the Selection settings of the stack stage (owned by the Selection block, operations.SELECTION_KEYS)
_SELECTION = ("min_transparency", "max_fwhm_ratio", "selection", "selection_transparency")
#: the stages a stack holds for all its nights (calibrated together), its Output's, its Align on's
_ROW_STAGES = ("inventory", "calibrate", "render_simple", "align_on")
_PORT_OF_IMAGE = {"starless": "Starless", "stars": "Stars only"}


#: Save writes the project file as the stored graph (format 3); until then, the definition as today (format 2)
WRITE_GRAPH = True
#: every setting of a block is written (at its default when nobody changed it): the file says everything
EXPLICIT_DEFAULTS = True


def _file_format_is(f, fmt) -> bool:
    """Whether the project file ``f`` is of format ``fmt`` (a file that cannot be read is not)."""
    try:
        return json.loads(f.read_text(encoding="utf-8")).get("format") == fmt
    except (OSError, ValueError, AttributeError):
        return False


def _mm():
    """The client's model module (imported when first needed: model.py will import this module at the swap)."""
    from . import model
    return model


class NotPorted(NotImplementedError):
    """A facade of the model not re-expressed on the graph yet."""


def _not_ported(name):
    raise NotPorted(f"GraphEditing.{name} is not ported to the graph yet")


def _step_words(g, steps) -> str:
    """What a step of a method or a setting did, in the interface's words, for Undo / Redo ("Denoise: adapted network",
    "Stacking method: Classic"), never the engine's raw names; "" for any other step (its toast names it)."""
    from .. import texts
    from ..graphcore.rules import LABEL, setting_spec
    from ..core import workflow as wfl
    from .i18n import language
    from .settings import fmt
    steps = [s for s in steps if isinstance(s, (tuple, list)) and len(s) == 2 and isinstance(s[1], dict)]
    same = {(op, kw.get("stage"), kw.get("name"), repr(kw.get("value")), kw.get("method")) for op, kw in steps}
    if not steps or len(same) != 1:                   # one setting, given to one workflow or to several
        return ""
    op, kw = steps[0]
    try:
        if op in ("set_method", "set_node_method"):
            blk = g.blocks.get(kw.get("block"))
            if blk is None:
                return ""
            m, engine, spec = kw.get("method"), wfl.METHODS.get(blk.kind, ()), setting_spec(blk.kind, "Method")
            word = spec[3][engine.index(m)] if spec and m in engine and len(spec[3]) == len(engine) else \
                texts.choice_label(str(m), "en")
            return _("{setting}: {value}").format(setting=_(LABEL.get(blk.kind, blk.kind)), value=_(word))
        if op in ("set_flow_param", "set_param", "set_trunk_param") and isinstance(kw.get("name"), str):
            return _param_words(str(kw.get("stage") or ""), kw["name"], kw.get("value"))
    except (KeyError, ValueError, TypeError, IndexError, AttributeError):
        return ""
    return ""


def _param_words(stage, name, v) -> str:
    """A setting and its value in the interface's words ("Hot pixel threshold: 0.7"), never the engine's names."""
    from .. import texts
    from .i18n import language
    from .settings import fmt
    label = texts.param_label(stage.partition("@")[0].partition("~")[0], name, language()) or name
    value = _("suggested value") if v is None else (texts.choice_label(v, language()) if isinstance(v, str)
                                                     else fmt(v))
    return _("{setting}: {value}").format(setting=label, value=value)


def _came_from(old, g, b):
    """The block a variant's block ``b`` (of graph ``old``, gone from ``g``) was copied from, when it is in ``g``: a
    variant of a whole stack copies its stack's blocks in order, and the night Calibrations of its nights; a variant
    forked from its original's row copies the blocks after the fork; else None."""
    try:
        ix = gm.Index(old)
        r = ix.row.get(ix.row_of.get(b))
        if r is None or r.trial is None:
            return None
        o = next((x for x in g.rows if x.wid == r.trial), None)
        if o is None:
            return None
        if b in r.blocks:
            i = r.blocks.index(b)
            if r.fork and r.fork[0] == o.id:
                i += o.blocks.index(r.fork[1]) + 1
            cand = o.blocks[i] if i < len(o.blocks) else None
        else:
            i = next((k for k, (_s, c) in enumerate(r.nights) if c == b), None)
            cand = o.nights[i][1] if i is not None and i < len(o.nights) else None
    except (KeyError, IndexError, AttributeError):
        return None
    return cand if cand in g.blocks and g.blocks[cand].kind == old.blocks[b].kind else None


class GraphRefused(ValueError):
    """A gesture the graph core refused: its reason, translated."""


# ---------------------------------------------------------------------------------------------- confirming a change
def confirm_on() -> bool:
    """The preference "Confirm changes" (on by default)."""
    from . import prefs
    return bool(prefs.get("confirm_changes"))


class CostText(str):
    """A change's cost as said (``ChangeCost.text``), which a narrow place shortens: ``shortened(fits)`` names fewer
    blocks and counts the others until the text fits; the time always stays. The whole text is its hover."""

    def __new__(cls, text: str, cost=None):
        o = super().__new__(cls, text)
        o.cost = cost
        return o

    def shortened(self, fits) -> str:
        if self.cost is None or fits(self):
            return str(self)
        n = len(self.cost.blocks)
        return next((t for t in (self.cost.text(keep=k) for k in range(n - 1, 0, -1)) if fits(t)),
                    self.cost.text(keep=1))


class ChangeCost:
    """What a change computes: ``blocks`` (the names of the blocks the user sees, in the order of the chain),
    ``stages`` [(workflow id, stage)], ``seconds`` (what it adds to the run) and ``measured`` (False: an estimate).
    ``again`` True: results computed and up to date it makes stale ("Computes again"); False: work it only adds
    ("To compute"). ``lost``: something computed and up to date is made stale (the panel then asks first). The
    nodes the compile adds by itself (a workflow's automatic Output) are never counted nor named."""

    def __init__(self, blocks=(), stages=(), seconds=0.0, measured=True, again=True):
        self.blocks, self.stages = list(blocks), list(stages)
        self.seconds, self.measured, self.again = max(0.0, float(seconds)), bool(measured), bool(again)

    @property
    def lost(self) -> bool:
        return self.again and bool(self.stages)

    def text(self, keep: int | None = None) -> str:
        """"Computes again: Gradient, Denoise, Color · about 12 min", or "To compute: Gradient · ≤ 1 min". ``keep``:
        the first blocks named, the others counted ("Gradient, Denoise + 1 other · about 12 min"). The whole text
        is a ``CostText``: a narrow place shortens its list of blocks, never its time."""
        from .i18n import hm
        t = hm(self.seconds)
        when = t if t.startswith("≤") else _("about {t}").format(t=t)
        words = _("Computes again: {blocks} · {time}") if self.again else _("To compute: {blocks} · {time}")
        if keep is not None and 0 < keep < len(self.blocks):
            n = len(self.blocks) - keep
            named = ", ".join(self.blocks[:keep])
            blocks = (_("{blocks} + 1 other") if n == 1 else _("{blocks} + {n} others")).format(blocks=named, n=n)
            return words.format(blocks=blocks, time=when)
        return CostText(words.format(blocks=", ".join(self.blocks), time=when), self)

    def __repr__(self):
        return f"ChangeCost({'again' if self.again else 'to compute'} {self.blocks}, {self.seconds:.0f} s)"


# ---------------------------------------------------------------------------------------------- the page's document
class GraphDocument:
    """The document interface of the graph page (graphview/document.py) on a project model with ``GraphEditing``."""

    def __init__(self, model):
        import weakref
        self._model = weakref.ref(model)  # weakly: a page's widgets outliving it never keep a closed project alive

    @property
    def model(self):
        return self._model()

    @property
    def graph(self):
        return self.model._shown              # read on every paint: what the model absorbed at its last step

    @property
    def view(self):
        return self.model.graph_view

    @property
    def tr(self):
        return _

    @property
    def revision(self):
        return self.model.revision

    def apply(self, steps) -> Result:
        """The gesture applies at once (the gesture is the validation); what it made stale, or the work it added, is
        kept for the page's toast (``last_stale``)."""
        m = self.model
        before = m.stale_watch()
        res = m.apply(steps)
        m.stale_coming = None
        if res.ok and before is not None and m.states_pending():
            # the states of the edit being read by the worker: what it makes stale is said once they are read (never
            # from the states before it); ``stale_coming`` is the revision it is for
            rev = m.revision
            m.stale_coming = rev
            m.after_states(lambda: m.stale_said(before) if m.revision == rev else None)
        elif res.ok:
            m.stale_said(before)
        return res

    def undo(self) -> Result:
        m = self.model
        done = m.done_count()
        if not m.undo(graph=True):
            return Result(False, reason=m.refused or "Nothing to undo")
        said = M("Undone: {label}", label=m.restored or _("a change"))
        if m.states_pending():                    # the states being read: said again once they are (``late_said``)
            def later(m=m, said=said, done=done):
                if m.done_count() > done:
                    m.late_said = M("{m0} · {m1}", m0=said, m1=M("results up to date again"))
            m.after_states(later)
        elif m.done_count() > done:               # a Replace taken back: its results are in the store, up to date again
            said = M("{m0} · {m1}", m0=said, m1=M("results up to date again"))
        return Result(True, toast=said)

    def redo(self) -> Result:
        if not self.model.redo(graph=True):
            return Result(False, reason=self.model.refused or "Nothing to redo")
        return Result(True, toast=M("Redone: {label}", label=self.model.restored or _("a change")))

    @property
    def can_undo(self) -> bool:
        return self.model.can_undo(graph=True)

    @property
    def can_redo(self) -> bool:
        return self.model.can_redo(graph=True)

    def state(self, block) -> str:
        m = self.model
        n = m.block_map.node(block)
        return m.block_map.state(n) if n is not None else "pending"

    def review(self, block):
        m = self.model
        n = m.block_map.node(block)
        if n is None or not n.paths:
            return None
        got = {m.review_state(q, n.ref) for q in n.paths}
        return next((x for x in ("paused", "pending", "reviewed") if x in got), None)

    def mark_reviewed(self, block):
        m = self.model
        n = m.block_map.node(block)
        pause = m.pause_point(only=n.paths[0], upto=n.ref) if n is not None and n.paths else None
        if pause is not None:
            m.mark_reviewed(pause)

    def cost(self) -> float:
        try:
            return float(self.model.cost().seconds)
        except Exception:  # noqa: BLE001 - a project that cannot be planned yet costs nothing to show
            return 0.0


# ---------------------------------------------------------------------------------------------- the mixin
class GraphEditing:
    """The graph as the truth of a project model (see the module's text). Mixed in ahead of ``ProjectModel``."""

    #: the client's block keys the converter reads when the project opens (False: the drawing's structure only)
    GRAPH_KEYS = True

    @property
    def _g(self):
        """The stored graph; read while the opening's graph is provisional, the conversion is finished first (only the
        page's drawing and the block map read the provisional one: ``_shown``)."""
        d = self.__dict__
        if d.get("_provisional") and "_graph" in d and not d.get("_drawing"):
            self._finish_open(files=False)
        return d.get("_graph")

    @_g.setter
    def _g(self, g):
        self.__dict__["_graph"] = g

    @property
    def _shown(self):
        """The graph as the page draws it now: the provisional one while the opening waits for the worker."""
        return self.__dict__.get("_graph")

    def __init__(self, project, *args, **kwargs):
        # the graph first, compiled into the definition before the worker reads it (no race with the warm job): the
        # one the file holds (format 3), else the definition converted (a project of the previous format). Nothing
        # here reads the disk nor loads the engine's stages (the old model's rule: the worker does, the window opens at
        # once): a project of the previous format opened before the engine's rules are loaded shows a provisional graph
        # (its nights only, the definition untouched) until the worker has warmed the API; the conversion is then
        # finished (``_finish_open``), at once if an edit comes first.
        g = self._stored_graph(project)
        self._provisional = g is None and not self._rules_loaded()
        if g is None:
            g = self._provisional_graph(project) if self._provisional else \
                self._with_defaults(self._convert(project), project)
        c = compile_into(g, self._scratch(project) if self._provisional else project)
        self._opening = True                       # the folder entries are listed once the worker has warmed the API
        super().__init__(project, *args, **kwargs)
        self._g = g
        self.compiled = c
        self.graph_view = new_view()
        self.revision = 0
        self.graph_rebuilds = 0                    # the times the definition was changed outside the graph
        self._bm = None
        self._absorbing = False
        if not self._provisional:
            self._follow_post()
        self._sig = self._def_sig()

    @staticmethod
    def _rules_loaded() -> bool:
        """Whether the engine's chains and key rules are loaded (they import every stage: seconds, the first time)."""
        from ..core import store
        from ..core import workflow as wfl
        return bool(wfl._CHAINS) and bool(store._RULES)

    @staticmethod
    def _provisional_graph(p) -> gm.Project:
        """What a project shows while its conversion waits for the engine's rules: its nights, no stack."""
        g = gm.Project(name=p.name, target=getattr(p.target, "name", "") or "")
        g.blocks = {}
        gm.new_block(g, "post")
        g.nights = [{"sid": s.id, "name": s.name, "filter": s.filter,
                     "files": {k: list(getattr(s, k)) for k in gm.FILE_KINDS}, "left_out": copy.deepcopy(s.left_out)}
                    for s in p.sessions]
        g.excluded = [[int(a), str(b)] for a, b in p.excluded]
        g.calibrate_together = p.stack_mode == "together"
        g.next_wid = p.next_workflow_id
        return g

    @staticmethod
    def _scratch(p):
        """A copy of the definition a provisional graph is compiled into (the definition itself stays as it was read)."""
        from ..core.project2 import Project2
        return Project2.from_dict(copy.deepcopy(p.to_dict()), p.root)

    def _finish_open(self, files: bool = True):
        """The conversion finished (a provisional graph replaced by the definition converted), then the folder entries
        become the files the engine reads there (``files_only``): after the worker warmed the API, so the frames are
        listed already and the stages loaded; at once when the graph is read, an edit or a save comes first (``files``
        False: the conversion only)."""
        if getattr(self, "_provisional", False):
            self._provisional = False
            g = self._with_defaults(self._convert(self.p), self.p)
            self._g = g
            self.compiled = compile_into(g, self.p)
            self._rebuild_views()
            self._follow_post()
            self._sig = self._def_sig()
            self.revision += 1
        if files and getattr(self, "_opening", False):
            self._opening = False
            from ..graphcore.convert import files_only
            if files_only(self.p):                 # files only: a folder entry becomes the files the engine reads there
                self._absorb()                     # (taken into the graph; saved with the next edit)

    def _worker_done(self, channel: str, n: int, result):
        if channel == f"model.warm:{id(self)}" and (self._provisional or self._opening):
            self._finish_open()
        super()._worker_done(channel, n, result)

    # ------------------------------------------------------------------ the graph
    @staticmethod
    def _stored_graph(p):
        """The graph a format-3 file held (core/project2.py read it and compiled the definition from it), or None."""
        d = getattr(p, "graph", None)
        if d is None:
            return None
        try:
            g = gm.from_dict(copy.deepcopy(d))
            gm.check(g)
            return g
        except Exception:  # noqa: BLE001 - a graph that cannot be read: the definition compiled from it is converted
            return None

    # ------------------------------------------------------------------ the project file (format 3)
    def flush(self, force: bool = False) -> bool:
        """Save: the project file holds the stored graph (format 3) when ``WRITE_GRAPH``; a file of the previous format
        is kept once beside it as ``project.astroproj.v2.bak`` before it is first written so. A graph the engine wrote as
        the definition instead (it did not compile, or to another definition: core/project2.save) is never silent: the
        Log says why and ``save_note`` holds the notice the window shows for that save ("" otherwise)."""
        self.save_note = ""
        graph = WRITE_GRAPH and self._dirty and not self.readonly and self.root is not None
        if graph:
            self._absorb()
            self.p.graph = gm.to_dict(self._g)
            self.p.graph_dropped = ""
            self._keep_format_2()
        ok = super().flush(force)
        if ok and not self.readonly:                      # what is saved, as an Undo / Redo snapshot says it
            self.__dict__["_saved_snap"] = tuple(self._snapshot())
            self.__dict__["_clean_len"] = len(self._undo)
        if graph and ok and self.p.graph_dropped:
            self.log("Saved in the previous format, without its graph: {why}", why=self.p.graph_dropped)
            self.save_note = _("Saved in the previous format: the graph and what the engine runs differ. The details "
                               "are in the Log.")
        return ok

    def template_file(self) -> dict:
        """The open project as the content of a template file (issue #167): its graph and settings in the project
        file's format, as they are now (edits not saved included), nothing is written. The caller blanks it."""
        from ..core import project2
        self._absorb()
        p = project2.Project2.from_dict(self.p.to_dict())
        p.graph = gm.to_dict(self._g)
        d = project2.file_dict(p)
        if d.get("format") != project2.GRAPH_FORMAT:
            raise ValueError(_("the graph and what the engine runs differ"))
        return d

    def copy_for(self, root):
        """The open project as it is written into another folder (Save as, the first naming): a copy of the definition
        compiled from the same graph (its blocks, wires and view as they are now, edits not saved included), whose
        entries written relative to the project are made absolute, unless they still find the same file from
        ``root``; nothing is written. The definition alone made absolute compiled to other sessions than the graph
        it carried, so the copy was written without its graph."""
        from ..core import project2
        self._absorb()
        old, root = self.p, Path(root)

        def moved(x):
            if not isinstance(x, str) or Path(x).is_absolute():
                return x
            a = old.abspath(x)
            there = root / x
            try:
                same = there.exists() and os.path.samefile(there, a)
            except OSError:
                same = False
            return x if same else a

        def all_moved(files):
            return {k: (v if k == "fork" or not isinstance(v, list) else [moved(x) for x in v])
                    for k, v in (files or {}).items()}

        g = gm.clone(self._g)
        for b in g.blocks.values():
            if b.files is not None:
                b.files = all_moved(b.files)
            if b.own:
                b.own = all_moved(b.own)
            if b.kind == "image" and isinstance(b.source, dict) and b.source.get("path"):
                b.source = {**b.source, "path": moved(b.source["path"])}
        g.common["files"] = all_moved(g.common["files"])
        for n in g.nights:
            n["files"] = all_moved(n.get("files"))
            if n.get("left_out"):
                n["left_out"] = all_moved(n["left_out"])
        p = project2.Project2.from_dict(old.to_dict())
        compile_into(g, p)
        p.graph = gm.to_dict(g)
        return p

    def template_card(self) -> dict:
        """What the gallery's card of this project's template draws: the blocks of its first workflow (the recipe that
        adds it to a project holding frames), nothing when it has none or is not a stack of frames."""
        p = self.paths[0] if self.paths else None
        if p is None or self.source_kind(p) not in ("frames", "image"):
            return {}
        return {"source": self.source_kind(p), "blocks": self.graph(p)}

    def _keep_format_2(self):
        from ..core.project2 import FILE, FORMAT
        f = Path(self.root) / FILE
        bak = f.with_name(f.name + ".v2.bak")
        if bak.exists() or not f.exists() or not _file_format_is(f, FORMAT):
            return
        bak.write_bytes(f.read_bytes())

    @staticmethod
    def _with_defaults(g, like=None):
        """The graph with every setting of its blocks written (graphdefaults.py), when ``EXPLICIT_DEFAULTS``."""
        if not EXPLICIT_DEFAULTS:
            return g
        from .graphdefaults import with_explicit_defaults
        try:
            from .. import api
            rules = api._ctx(like).rules() if like is not None else None
            return with_explicit_defaults(g, _, like, rules)[0]
        except Exception:  # noqa: BLE001 - settings that cannot be written now stay unwritten (the same keys)
            import logging
            logging.getLogger(__name__).exception("the defaults of the blocks could not be written")
            return g

    def _convert(self, p):
        if self.GRAPH_KEYS:
            try:
                return convert(p)
            except Exception:  # noqa: BLE001 - keys cannot be read: the drawing's structure alone decides
                pass
        return convert(p, block_keys=lambda wid: [])

    @property
    def stored(self):
        """The stored graph (graphcore.model.Project): a new object after every accepted change."""
        self._absorb()
        return self._g

    @property
    def document(self) -> GraphDocument:
        """What the graph page edits (graphview/document.py)."""
        return GraphDocument(self)

    @property
    def block_map(self) -> BlockMap:
        """The blocks of the graph as Inspect, the run and the panel know them (one Node per block id); made again when
        the graph or Post's layers changed (a Combine layers block's node carries its layer)."""
        post = getattr(self.p, "post", None) or {}
        # compared by value with a copy of Post's versions taken when the map was made (read on every paint: a
        # comparison, not a serialisation of every version each time)
        stamp = (self.revision, post.get("active"))
        versions = post.get("versions") or []
        bm = self._bm
        if bm is None or bm[0] != stamp or bm[2] != versions:
            self.__dict__["_drawing"] = True       # a provisional graph is drawn as it is (no conversion waited for)
            try:
                self._bm = (stamp, BlockMap(self.compiled, self, self._shown), copy.deepcopy(versions))
            finally:
                self.__dict__["_drawing"] = False
        return self._bm[1]

    def _def_sig(self) -> str:
        """The compiled sections of the definition the graph decides, but the sessions (absorbed one by one)."""
        from dataclasses import asdict
        p = self.p
        return json.dumps([[asdict(w) for w in p.workflows], p.stack_mode, p.next_workflow_id], sort_keys=True,
                          default=str)

    def _commit(self, g):
        """The graph ``g`` becomes the truth: compiled into the same definition, the views read again. Compiled first:
        a graph that does not compile is never left in place of the one the definition was compiled from."""
        c = compile_into(g, self.p)
        self._g, self.compiled = g, c
        self._rebuild_views()
        self._sig = self._def_sig()
        self.revision += 1

    def _absorb(self):
        """What the kept parts of the model wrote into the definition goes into the graph (the frames excluded by hand,
        the sessions' names, filters, files and frames left out, a session added); anything else the graph did not
        make rebuilds it from the definition."""
        if getattr(self, "_g", None) is None or self._absorbing:
            return
        if self._provisional or self._opening:     # an edit before the worker answered: the opening is finished now
            self._finish_open()
        self._absorbing = True
        try:
            if self._def_sig() != self._sig:
                self._rebuild_from_definition()
                return
            q = gm.clone(self._g)
            was = self._sessions_said(q)
            if not self._absorb_sessions(q):
                self._rebuild_from_definition()
                return
            q2 = self._with_post_wires(q)
            # (the sessions absorbed only write what differs, Post's wires give a new graph only when they changed:
            # compared so, not by serialising both graphs)
            if q2 is not q or self._sessions_said(q) != was:
                q = q2
                self._g = q
                self.compiled = compile_into(q, self.p)
                self._sig = self._def_sig()
                self.revision += 1
        finally:
            self._absorbing = False

    @staticmethod
    def _sessions_said(g) -> str:
        """What ``_absorb_sessions`` may write in a graph, as a text (the frames excluded, the nights, the sessions'
        names and files)."""
        return repr((g.excluded, g.nights, [(b.id, b.name, b.files) for b in g.blocks.values() if b.kind == "session"]))

    def _rebuild_from_definition(self):
        self.graph_rebuilds += 1
        self.log("Changed outside the graph: graph rebuilt from the definition")
        g = self._with_defaults(self._convert(self.p), self.p)
        self._g = g
        self.compiled = compile_into(g, self.p)
        self._rebuild_views()
        self._follow_post()
        self._sig = self._def_sig()
        self.revision += 1

    def _absorb_sessions(self, q) -> bool:
        """The sessions of the definition into the graph ``q`` (in place); False when a session went or the order changed
        (the graph is then rebuilt)."""
        p = self.p
        exc = [[int(a), str(b)] for a, b in p.excluded]
        if [list(x) for x in q.excluded] != exc:
            q.excluded = exc
        have = [n["sid"] for n in q.nights]
        ids = [s.id for s in p.sessions]
        if ids[:len(have)] != have:
            return False
        by = {s.id: s for s in p.sessions}
        for sid in ids[len(have):]:                       # a session added to the definition: a night no stack draws yet
            s = by[sid]
            q.nights.append({"sid": sid, "name": s.name, "filter": s.filter,
                             "files": {k: list(getattr(s, k)) for k in gm.FILE_KINDS},
                             "left_out": copy.deepcopy(s.left_out)})
        for n in q.nights:
            s = by[n["sid"]]
            if n.get("name") != s.name:
                n["name"] = s.name
            if n.get("filter", "") != s.filter:
                n["filter"] = s.filter
            if (n.get("left_out") or {}) != (s.left_out or {}):
                n["left_out"] = copy.deepcopy(s.left_out)
            blocks = [b for b in q.blocks.values() if b.kind == "session" and b.sid == s.id]
            for b in blocks:
                if b.name != s.name:
                    b.name = s.name
            for k in gm.FILE_KINDS:
                want = list(getattr(s, k))
                if blocks:
                    for b in blocks:
                        eff = b.files[k] if k in b.files else q.common["files"].get(k, [])
                        if list(eff) != want:
                            b.files[k] = list(want)
                elif list((n.get("files") or {}).get(k) or []) != want:
                    n.setdefault("files", {})[k] = want
        return True

    # ------------------------------------------------------------------ Post's wires (INTEGRATION 4.7)
    def post_default_part(self, p):
        """ProjectModel's; a Synthetic stars sent to Post (a workflow of its own ending at the block) gives its image,
        a layer of its own, never a Combine layers of its own."""
        g = self.__dict__.get("_proj_g") or getattr(self, "_g", None)      # (the graph being projected first)
        if g is not None and any(t.wid == p.pid and t.block in g.blocks and g.blocks[t.block].kind == "synth"
                                 for t in g.taps):
            return None
        return super().post_default_part(p)

    def shared_post_images(self) -> set:
        """The images some version of Post shows, and those Post shows by default: (workflow id, part)."""
        from ..graphcore.post import shared_images
        try:
            defaults = {(q.pid, self.post_default_part(q)) for q in self.post_defaults() + self.post_waiting()}
        except Exception:  # noqa: BLE001 - views not built yet
            defaults = set()
        return shared_images(getattr(self.p, "post", None) or {}, defaults)

    def post_waiting(self) -> list:
        """The workflows whose image Post will show once their session has lights (today's page: their wire to Post
        drawn dashed, "lights first"; a Stars workflow's Combine layers block drawn greyed): no layer yet, not taken
        out, not a combination's channel, giving Post an image but for the lights."""
        layers = self.post_version().get("layers") or []
        have = {x.get("pid") for x in layers if x.get("kind") == "workflow"}
        out = self.post_removed() | self.version_removed()
        return [q for q in self.paths if q.pid not in have and (q.pid, self.post_default_part(q)) not in out
                and not self.feeds_fusion(q) and not self.gives_post(q) and self._lights_only_missing(q)]

    def _lights_only_missing(self, q) -> bool:
        """Whether a workflow would give Post an image if its sessions had lights."""
        from ..core import workflow as wfl
        try:
            w = self.p.workflow(q.pid)
        except KeyError:
            return False
        if w.source is not None or any(s.lights for s in self.p.sessions_of(w.id)):
            return False
        return w.blocks is None or any(n["block"] == "output" and not n["off"] for n in w.blocks) or             wfl.source_of(w) == "stretched"

    def _with_post_wires(self, g):
        """The graph whose wires to Post are those of the shared images (nothing else changes)."""
        from ..graphcore.post import with_layer_rows, with_post_wires
        self.__dict__["_proj_g"] = g
        try:
            q = with_post_wires(g, self.shared_post_images())
            q = with_layer_rows(q, *self._layer_rows_wanted(q))
            q = self._layer_ids_kept(g, q)
        except Exception:  # noqa: BLE001 - a graph the projection cannot read keeps its wires
            import logging
            logging.getLogger(__name__).exception("the wires to Post could not be made again from Post's layers")
            return g
        finally:
            self.__dict__.pop("_proj_g", None)
        if [(w.src, w.dst, w.wid) for w in q.wires] == [(w.src, w.dst, w.wid) for w in g.wires] and \
                [r.id for r in q.rows] == [r.id for r in g.rows]:
            return g
        return q

    @staticmethod
    def _layer_rows_taken(before, base) -> dict:
        """The Combine layers rows a gesture is made without (``_without_layer_rows``): {block its Background reads:
        [(its index in ``before``'s rows, row, its block, the wires into or out of it)]}, in the graph's order."""
        from ..graphcore.post import layer_rows
        kept = {r.id for r in base.rows}
        out = {}
        for src, rids in layer_rows(before).items():
            for rid in rids:
                if rid in kept:
                    continue
                i, r = next((i, r) for i, r in enumerate(before.rows) if r.id == rid)
                if len(r.blocks) != 1 or r.blocks[0] not in before.blocks:
                    continue
                b = r.blocks[0]
                out.setdefault(src, []).append((i, r, before.blocks[b],
                                                [w for w in before.wires if w.src[0] == b or w.dst[0] == b]))
        return out

    def _layer_ids_kept(self, g, q):
        """The Combine layers the projection draws again after a gesture keep the ids (row, block, wires), the name and
        the place they had before it: the projection takes them away for the gesture and draws them back, and a new id
        each time made a chosen Combine layers lose its choice at any gesture, and an Undo choose it as a block that
        came back. Only those the gesture took away (``_layer_pool``), on the same block, while their ids are free."""
        pool = getattr(self, "_layer_pool", None)
        if not pool:
            return q
        from ..graphcore.post import layer_rows
        had = {r.id for r in g.rows}
        fresh = {rid: src for src, rids in layer_rows(q).items() for rid in rids if rid not in had}
        if not fresh:
            return q
        q = gm.clone(q)
        olds = {src: list(v) for src, v in pool.items()}

        def stars(wires, b):
            return next((list(w.src) for w in wires if w.dst == [b, "Stars"] and w.active), None)
        # several over one block (two Combine layers of a combination, each its own stars): each drawn again takes the
        # ids of the one that read the same stars (taken in order, a block the user wired showed the other's stars
        # after the next gesture); the others in the graph's order
        took = {}
        for rid, src in fresh.items():
            r = next(x for x in q.rows if x.id == rid)
            cur = stars(q.wires, r.blocks[0]) if len(r.blocks) == 1 else None
            k = next((k for k, o in enumerate(olds.get(src) or []) if cur is not None and stars(o[3], o[2].id) == cur),
                     None)
            if k is not None:
                took[rid] = olds[src].pop(k)
        for rid, src in fresh.items():
            if rid not in took and not olds.get(src):
                continue
            i, old_row, old_blk, old_wires = took[rid] if rid in took else olds[src].pop(0)
            r = next(x for x in q.rows if x.id == rid)
            used = set(q.blocks) | {x.id for x in q.rows}
            if len(r.blocks) != 1 or old_row.id in used or old_blk.id in used:
                continue
            nb, ob = r.blocks[0], old_blk.id
            q.blocks.pop(nb, None)
            q.blocks[ob] = copy.deepcopy(old_blk)
            q.rows.remove(r)
            back = copy.deepcopy(old_row)
            took_name = next((x for x in q.rows if x.name == back.name), None)
            if took_name is not None and len(took_name.blocks) == 1 and \
                    getattr(q.blocks.get(took_name.blocks[0]), "kind", "") == "combine_layers":
                # its name taken meanwhile by a Combine layers the gesture made (made on the graph without this one):
                # the one already there keeps its name, the new one takes the next ("Combine layers 2"), as its block's
                # title numbers it
                took_name.name = r.name
            elif took_name is not None:                   # by another row: the free one the projection gave it
                back.name = r.name
            q.rows.insert(min(i, len(q.rows)), back)
            wids = {w.id for w in q.wires}
            by_ends = {(tuple(w.src), tuple(w.dst)): w.id for w in old_wires}
            for w in q.wires:
                if nb not in (w.src[0], w.dst[0]):
                    continue
                w.src = [ob if w.src[0] == nb else w.src[0], w.src[1]]
                w.dst = [ob if w.dst[0] == nb else w.dst[0], w.dst[1]]
                old = by_ends.get((tuple(w.src), tuple(w.dst)))
                if old is not None and old not in wids:
                    wids.discard(w.id)
                    w.id = old
                    wids.add(old)
        return q

    def _layer_rows_wanted(self, g) -> dict:
        """{Stars block: how many Combine layers its workflows have in the shown version of Post}: each Combine layers
        layer whose starless side is a Stars block's (not a combination's Output), and the one Post shows by default
        for a Stars workflow without a layer yet."""
        from ..graphcore.post import _flows, stars_side
        flows = _flows(g)
        n = {}
        for x in self.post_version().get("layers") or []:
            if x.get("kind") == "workflow" and x.get("part") == "combined" and \
                    (x.get("starless") or "starless") == "starless" and x.get("pid") is not None:
                n[int(x["pid"])] = n.get(int(x["pid"]), 0) + 1
        for q in self.post_defaults() + self.post_waiting():
            if self.post_default_part(q) == "combined":
                n[q.pid] = n.get(q.pid, 0) + 1
        want = {}
        for s in {b for b in g.blocks if g.blocks[b].kind == "stars"}:
            want[s] = 0
        for wid, k in n.items():
            s = stars_side(g, wid, flows)
            if s is not None:
                want[s] += k
        # a combination's Combine layers (issue #165): over its Output, its Stars side the "· Stars" twin's Output
        from ..graphcore.post import place_of
        sides = {}
        for b in g.blocks:
            if g.blocks[b].kind == "combine":
                want.setdefault(b, 0)
        for x in self.post_version().get("layers") or []:
            if x.get("kind") != "workflow" or x.get("part") != "combined" or x.get("pid") is None:
                continue
            if x.get("starless", "starless") != "output":
                # over a Stars/background's starless image: its Stars side reads that block's own stars, or the
                # stars of the workflow its layer names (another workflow's Stars/background, or a combination's Output)
                at = stars_side(g, int(x["pid"]), flows)
                sp = x.get("stars_pid", x["pid"])
                if at is None or sp is None:
                    continue
                part = None if x.get("stars_image") == "output" else "stars"
                st = place_of(g, int(sp), part, flows)
                sides.setdefault(at, []).append(list(st) if st is not None else None)
                continue
            at = place_of(g, int(x["pid"]), None, flows)
            if at is None:
                continue
            want[at[0]] = want.get(at[0], 0) + 1
            part = None if x.get("stars_image") == "output" else "stars"   # the twin's Output, else its stars alone
            st = place_of(g, int(x["stars_pid"]), part, flows) if x.get("stars_pid") is not None else None
            sides.setdefault(at[0], []).append(list(st) if st is not None else None)
        return want, sides

    def _post_follow(self, before, after, wired=False, moved=()):
        """A wire to Post removed in the graph takes its image out of every version; one added for an image Post does
        not show yet puts it in every version. An image whose block went is Post's own pruning's. A Combine layers
        block added in the graph adds its layer to Post; one removed takes its layer out (the last one of a workflow:
        its Combine layers out of every version)."""
        from ..graphcore.post import place_of, wired_images
        self._layers_follow(before, after, moved)
        a, b = wired_images(before), wired_images(after)
        alive = {q.pid for q in self.paths}
        shared = self.shared_post_images()
        # a wire taken away while its image still leaves the same block (not a block gone or replaced: the projection
        # draws that image's wire from its new place)
        acts = [("remove", wid, part) for wid, part in sorted(a - b, key=str)
                if wid in alive and place_of(after, wid, part) is not None
                and place_of(after, wid, part) == place_of(before, wid, part)]
        # an image wired to Post by the user's own wire (not the wire a new row's gesture draws by itself) reaches every
        # version when Post does not show it yet
        acts += [("add", wid, part) for wid, part in sorted(b - a, key=str)
                 if wired and wid in alive and (wid, part) not in shared]
        if not acts:
            return
        active = self.p.post["active"]
        try:
            for what, wid, part in acts:
                if what == "add":
                    self.add_post_layer(wid, part, None)
                    continue
                if part is None and self._plain_layers_combined(before, after, wid):
                    continue
                for v in list(self.p.post["versions"]):
                    self.set_post_version(v["id"])
                    self.remove_post_part(wid, part, None)
        finally:                                     # the version shown is given back, a removal that raised too
            self.set_post_version(active)

    def _plain_layers_combined(self, before, after, wid) -> bool:
        """A workflow given its first Stars/background while Post holds layers of its plain image: Post shows it by a
        Combine layers layer from then on, and each of those layers becomes one, in every version, instead of being
        taken out (its settings were lost: the new layer started from nothing). The layer keeps its id, so its filters
        stay above it and its mask is its own; its tone settings and base stretch are the starless image's (the same
        settings: Sky, Contrast, Faint tones, Saturation, Colours, H-alpha, Noise smoothing), the stars' own settings
        start at their defaults; its name follows when it was the workflow's. False when the gesture is not that one,
        or Post holds no layer of the image (it then shows the Combine layers by default)."""
        from ..graphcore.post import _flows, stars_side
        from .postengine import new_workflow_layer
        if stars_side(before, wid, _flows(before)) is not None or stars_side(after, wid, _flows(after)) is None:
            return False
        try:
            name = self.p.workflow(wid).name
        except KeyError:
            return False
        import re
        default = re.compile(re.escape(name) + r"( \d+)?")
        done = False
        for v in self.p.post["versions"]:
            out = []
            for x in v.get("layers") or []:
                if x.get("kind") == "workflow" and x.get("pid") == wid and x.get("part") is None:
                    m = default.fullmatch(str(x.get("name", "")))
                    new = new_workflow_layer(wid, x.get("name", ""), part="combined")
                    x = {**new, **x, "part": "combined"}
                    if m:
                        x["name"] = name + " · " + _mm().POST_PART_NAMES["combined"] + (m.group(1) or "")
                    done = True
                out.append(x)
            v["layers"] = out
        if done:
            self.postChanged.emit(None)                   # Post's page, when open, reads its layers again
        return done

    def _layers_follow(self, before, after, moved=()):
        """The Combine layers blocks a gesture added or removed, said to Post (``_post_follow``): a block added on a
        Stars block is a new Combine layers layer of its workflow (in every version); one removed takes out the layer
        it showed (the graph's order is Post's), the last one of a workflow its Combine layers from every version. A
        Stars block gone takes its layers by Post's own pruning. ``moved``: the rows whose Background the gesture wired
        from another image: their layer is kept and reads it (``_layer_star_sides``), none added, none taken out."""
        from ..graphcore.post import _flows, layer_rows, stars_side
        rb, ra = ({s: [r for r in rids if r not in moved] for s, rids in layer_rows(x).items()} for x in (before, after))
        rb, ra = ({s: rids for s, rids in x.items() if rids} for x in (rb, ra))
        if rb == ra:
            return
        fb, fa = _flows(before), _flows(after)
        done = set()
        for wid in sorted(q.pid for q in self.paths):    # by workflow: a Synthetic stars inserted after its Stars block
            sb, sa = stars_side(before, wid, fb), stars_side(after, wid, fa)    # takes its Combine layers as they are
            if sa is None or sa in done:
                continue
            done.add(sa)
            nb, na = rb.get(sb, []) if sb is not None else [], ra.get(sa, [])
            if len(nb) == len(na):
                continue
            if len(na) > len(nb):
                for _i in range(len(na) - len(nb)):
                    self.add_post_layer(wid, "combined", None)
                continue
            if not na:
                active = self.p.post["active"]
                try:
                    for v in list(self.p.post["versions"]):
                        self.set_post_version(v["id"])
                        self.remove_post_part(wid, "combined", None)
                finally:
                    self.set_post_version(active)
                continue
            mine = [x for x in self.post_version().get("layers") or [] if x.get("kind") == "workflow"
                    and x.get("pid") == wid and x.get("part") == "combined"
                    and (x.get("starless") or "starless") == "starless"]
            for i in sorted((i for i, r in enumerate(nb) if r not in na), reverse=True):
                if i < len(mine):
                    self.remove_post_layer(mine[i]["id"], None)

    # ------------------------------------------------------------------ applying
    def apply(self, steps, view=None) -> Result:
        """Graph core operations as ONE undo step: ``steps`` = [(operation, kwargs | f(results so far) -> kwargs)].
        Refused: nothing changes, the Result says why. A block's image sent to Post writes its layer at once, in the
        same step (as ``send_to_post``)."""
        steps = list(steps)
        files = self._session_files()
        if not any(s[0] == "send_to_post" for s in steps):
            res = self._change(steps, view=view)
        else:
            before = self._wids()
            with self._edit():
                res = self._change(steps, view=view)
                if res.ok:
                    for wid in sorted(self._wids() - before):
                        v = self._view_of_wid(wid)
                        if v is not None:
                            self._write_branch_layer(v)
        if res.ok and self._session_files() != files:     # files dropped, added or taken away on the graph: the
            self.reload_sources()                         # sessions are read again (counts, notes, checks of a run)
        return res

    def _session_files(self):
        return [(s.id, *(tuple(getattr(s, k)) for k in gm.FILE_KINDS)) for s in self.p.sessions]

    @staticmethod
    def _without_layer_rows(g, steps):
        """The graph a gesture is made on: without the Combine layers drawn for Post's layers (a projection of Post,
        drawn again after the gesture), unless the gesture names one of them (its block, a wire into or out of it).
        So they are never a block's dependants (a Stars/background or a Synthetic stars deleted or switched off, a
        combination's input changed: accepted as on today's page, Post's layers following by its pruning), and a copy
        of a block never copies their wires."""
        from ..graphcore.post import layer_rows
        rows = {rid for rids in layer_rows(g).values() for rid in rids}
        if not rows:
            return g
        heads = {r.blocks[0] for r in g.rows if r.id in rows}
        touch = heads | {w.id for w in g.wires if w.src[0] in heads or w.dst[0] in heads}

        def names(x):
            if isinstance(x, dict):
                return set().union(*[names(v) for v in x.values()]) if x else set()
            if isinstance(x, (list, tuple)):
                return set().union(*[names(v) for v in x]) if x else set()
            return {x} if isinstance(x, str) else set()
        said = set().union(*[names(st[1]) for st in steps if len(st) > 1 and not callable(st[1])]) if steps else set()
        if said & touch:
            return g
        q = gm.clone(g)
        gone = {b for r in q.rows if r.id in rows for b in r.blocks}
        q.rows = [r for r in q.rows if r.id not in rows]
        q.wires = [w for w in q.wires if w.src[0] not in gone and w.dst[0] not in gone]
        for b in gone:
            q.blocks.pop(b, None)
        return q

    @staticmethod
    def _tidy_layer_rows(before, g, steps=()):
        """The Combine layers drawn for Post's layers after a gesture: one whose Stars block went goes with it (its
        layers go by Post's pruning), and a copy of a block (a variant, a duplicate) never wires a second image into a
        Combine layers' side (the copy's own Combine layers are drawn for its own layers). A wire the gesture itself
        pulls into a side (``steps``) is no copy's: it stays."""
        from ..graphcore.post import layer_rows
        heads = {r.blocks[0] for r in g.rows if r.blocks and g.blocks[r.blocks[0]].kind == "combine_layers"}
        if not heads:
            return g
        old = {w.id for w in before.wires}
        had = {tuple(w.dst) for w in before.wires if w.dst[0] in heads}
        pulled = {(a.get("src"), a.get("src_port"), a.get("dst"), a.get("dst_port"))
                  for name, a in ((s[0], s[1]) for s in steps if len(s) > 1) if name == "wire" and isinstance(a, dict)}
        extra = [w.id for w in g.wires if w.dst[0] in heads and w.id not in old and tuple(w.dst) in had
                 and (*w.src, *w.dst) not in pulled]
        orphans = {rid for s, rids in layer_rows(before).items() if s not in g.blocks for rid in rids}
        orphans = {r.id for r in g.rows if r.id in orphans}
        if not extra and not orphans:
            return g
        q = gm.clone(g)
        gone = {b for r in q.rows if r.id in orphans for b in r.blocks}
        q.rows = [r for r in q.rows if r.id not in orphans]
        q.wires = [w for w in q.wires if w.id not in extra and w.src[0] not in gone and w.dst[0] not in gone]
        for b in gone:
            q.blocks.pop(b, None)
        return q

    def _lights_first(self, steps) -> str:
        """To Post on the last block of a workflow waiting for its lights: its image comes once it has lights (its wire
        is drawn waiting), "lights first", as today's page said."""
        g = self._g
        waiting = {q.pid for q in self.post_waiting()}
        for s in steps:
            if s[0] != "send_to_post" or not isinstance(s[1], dict) or not waiting:
                continue
            b = s[1].get("block")
            for wid in waiting:
                chain = self._chain(wid, g) or []
                if chain and chain[-1] == b:
                    return _("lights first")
        return ""

    def _variants_kept(self, steps):
        """A variant is preferred by deleting its original: Delete of a row a variant on trial was made from keeps the
        variant in its place (``keep_variant``: the blocks they share stay, with their results; the variant's own
        blocks and results stay), under the variant's own name, never the whole stack deleted with it."""
        g = self._g
        out = []
        for s in steps:
            r = next((x for x in g.rows if x.id == s[1].get("row")), None) \
                if s[0] == "delete_row" and isinstance(s[1], dict) else None
            v = next((x for x in g.rows if r is not None and r.wid is not None and x.trial == r.wid and x is not r),
                     None)
            if v is None:
                out.append(s)
                continue
            kept = r.id if v.fork and v.fork[0] == r.id else v.id      # the row that holds the variant afterwards
            out += [("keep_variant", {"row": v.id}), ("rename_row", {"row": kept, "name": v.name})]
        return out

    def _row_kept(self, steps) -> str:
        """Why a Delete workflow is refused (today's decision 3): a workflow a combination reads as a channel, or the
        reference of an Align on, is kept, said with the reason; "" when it may go."""
        g = self._g
        for s in steps:
            if s[0] != "delete_row" or not isinstance(s[1], dict):
                continue
            r = next((x for x in g.rows if x.id == s[1].get("row")), None)
            v = self._view_of_wid(r.wid) if r is not None and r.wid is not None else None
            why = self.channel_problem(v) if v is not None else ""
            if why:
                return _('Workflow "{name}" kept: {why}').format(name=v.name, why=why)
        return ""

    def _with_lone_sessions_gone(self, before, g, res):
        """A stack deleted takes the Sessions only it drew (no Session left that no stack reads, as today's page): out of
        the project with it, in the same step, said; their files stay on the disk."""
        def drawn(q):
            return {q.blocks[s].sid for r in q.rows for s, _c in r.nights if q.blocks[s].sid is not None}
        lone = drawn(before) - drawn(g)
        if not lone or not {n["sid"] for n in g.nights} - lone:      # the project keeps its last sessions
            return g, res
        q = gm.clone(g)
        names = [n.get("name") or "" for n in q.nights if n["sid"] in lone]
        q.nights = [n for n in q.nights if n["sid"] not in lone]
        q.excluded = [x for x in q.excluded if x[0] not in lone]
        said = ", ".join(quoted(n) for n in names)
        toast = M("{m0} · {m1}", m0=res.toast, m1=M("with {sessions} · files kept", sessions=said)) if res.toast \
            else M("with {sessions} · files kept", sessions=said)
        return q, Result(True, toast=toast, focus=res.focus, acted=res.acted, created=res.created,
                         dependants=res.dependants)

    def _with_bare_variants_gone(self, before, g, res, view):
        """A variant left with no block of its own by a deletion (its last own block deleted: it only copies its
        mother from where it forks) goes with it, in the same step, said ("with its branch"), as on today's page."""
        from ..graphcore.msg import M
        from ..graphcore.rules import mother_same
        ixb, ixa = gm.Index(before), gm.Index(g)
        gone = {b for b in before.blocks if b not in g.blocks}
        bare = [r for r in g.rows if r.fork and r.id in ixb.row and gone & set(ixb.row[r.id].blocks)
                and mother_same(g, ixa, r.id) and not mother_same(before, ixb, r.id)]
        if not bare:
            return g, res
        g2, r2 = apply_many(g, [("delete_row", {"row": r.id}) for r in bare],
                            self.graph_view if view is None else view, _)
        if not r2.ok:
            return g, res
        names = ", ".join(quoted(r.name) for r in bare)
        toast = M("{m0} · {m1}", m0=res.toast, m1=M("with its branch {names}", names=names)) if res.toast else \
            M("with its branch {names}", names=names)
        return g2, Result(True, toast=toast, focus=res.focus, acted=res.acted, created=res.created,
                          dependants=res.dependants)

    def wire_refusal(self, src, src_port, dst, dst_port) -> str:
        """Why the model refuses a wire the core accepts ("" when it takes it): the page asks it while a wire is
        pulled, so that a port it lights is one the gesture is accepted on (``_layer_star_sides``)."""
        return self._layer_star_sides([("wire", {"src": src, "src_port": src_port, "dst": dst,
                                                 "dst_port": dst_port})])[1]

    def _layer_star_sides(self, steps) -> tuple[list, str]:
        """The Stars side of a Combine layers drawn for a layer of Post (over a combination's Output), wired or unwired
        by the user's gesture: [(its layer, the workflow whose stars it reads or None, "stars" | "output")], written to
        Post in the same step, and why the gesture is refused ("" when it is not). Post is what the graph draws its
        Combine layers from again at the next gesture: a side not written there was dropped silently (a beta tester's
        RGB stars wired into the S-H-O's Combine layers, gone at the next edit and at the run)."""
        from ..graphcore.post import _flows, place_of
        g = self._g
        out = []
        try:
            bm = self.block_map
        except Exception:  # noqa: BLE001 - no map of the blocks yet: the gesture as it is
            return out, ""
        flows = None
        for st in steps:
            if len(st) < 2 or not isinstance(st[1], dict) or st[0] not in ("wire", "unwire"):
                continue
            a = st[1]
            if st[0] == "wire":
                dst, port, src, sport = a.get("dst"), a.get("dst_port"), a.get("src"), a.get("src_port")
            else:
                w = next((x for x in g.wires if x.id == a.get("wire")), None)
                if w is None:
                    continue
                (src, sport), (dst, port) = w.src, w.dst
            blk = g.blocks.get(dst)
            if blk is None or blk.kind != "combine_layers" or port not in ("Stars", "Background"):
                continue
            n = bm.node(dst)
            lay = self.post_layer(n.lid) if n is not None and n.lid is not None else None
            if lay is None:                                   # a Combine layers of the graph only (no Background yet)
                continue
            flows = flows if flows is not None else _flows(g)
            if port == "Background":
                # its Background wired from another image (the tutorials' film: a combination's Output, over the
                # Stars/background it was added on): the same layer of Post reads it, as the panel's choice writes it;
                # not said to Post, the block was drawn again without that wire and its layer went
                image = "starless" if sport == "Starless" else "output" if sport == "image" else ""
                pid = next((wid for wid in sorted(flows) if st[0] == "wire" and image
                            and place_of(g, wid, "starless" if image == "starless" else None, flows) == (src, sport)),
                           None)
                if pid is None:                               # unwired (its layer goes), or an image the core refuses
                    continue
                why = self.layer_side_problem("starless", pid, image)
                if why:
                    return [], why
                out.append((n.lid, pid, image, "starless", dst))
                continue
            over_starless = (lay.get("starless") or "starless") != "output"
            if st[0] == "unwire":
                # over a Stars/background's starless image: back to that block's own stars (drawn again), else none
                own = lay.get("pid") if over_starless else None
                if not over_starless or lay.get("stars_pid", own) != own:
                    out.append((n.lid, own, "stars", "stars", dst))
                continue
            image = "stars" if sport == "Stars only" else "output" if sport == "image" else ""
            part = "stars" if image == "stars" else None
            pid = next((wid for wid in sorted(flows) if image and place_of(g, wid, part, flows) == (src, sport)), None)
            if pid is None:
                return [], _("The stars come from a Stars/background or a combination's Output")
            why = self.layer_side_problem("stars", pid, image)
            if why:
                return [], why
            out.append((n.lid, pid, image, "stars", dst))
        return out, ""

    def _change(self, steps=(), raw=None, view=None, name=None) -> Result:
        """Operations, then ``raw(graph)`` (an edit the core has no operation for, on a copy), as one step."""
        self._absorb()
        before = self._g
        kept = self._row_kept(steps) or self._lights_first(steps)
        if kept:
            return Result(False, reason=kept)
        steps = self._variants_kept(steps)
        sides, refused = self._layer_star_sides(steps)
        if refused:
            return Result(False, reason=refused)
        base = self._without_layer_rows(before, steps)
        g, res = (apply_many(base, list(steps), self.graph_view if view is None else view, _) if steps
                  else (base, Result(True)))
        if not res.ok:
            return res
        if any(s[0] == "remove_block" for s in steps):
            g, res = self._with_bare_variants_gone(base, g, res, view)
        if any(s[0] == "delete_row" for s in steps):
            g, res = self._with_lone_sessions_gone(base, g, res)
        if base is not before:                            # the step's own graph is where Post follows from
            before = base
        if res.ok and g is not before:
            from ..graphcore.post import _with_stars_group     # a Synthetic stars put between Stars/background and its
            g = self._tidy_layer_rows(before, _with_stars_group(g), steps)    # Combine layers: the side reads both stars
        if raw is not None:
            q = gm.clone(g)
            out = raw(q)
            if out is False:
                return Result(False, reason="nothing changes")
            normalise(q)
            try:
                gm.check(q)
            except gm.Invalid as e:                       # an edit the stored model cannot hold: nothing changes
                return Result(False, reason=str(e))
            g = q if gm.model_json(q) != gm.model_json(g) else g
        if g is before:
            return res
        g = self._with_defaults(g, self.p)                # a block made by the gesture says its settings too
        # the Combine layers the gesture was made without are drawn back with their own ids (_layer_ids_kept)
        self._layer_pool = self._layer_rows_taken(self._g, base) if base is not self._g else None
        # absorbed when this change began, nothing written since: the step's snapshot does not absorb it again
        self.__dict__["_absorbed"] = (id(self._g), self.revision)
        try:
            with self._edit():
                self._commit(g)
                self._layers_follow_names(before, g)      # a workflow renamed (the graph's name field, the panel)
                ix = gm.Index(before)
                post = ix.post
                # the user's own wire to Post, or To Post on a workflow's last block (its image given back after its
                # wire was taken away): the image reaches every version
                self._post_follow(before, g, wired=any((s[0] == "wire" and isinstance(s[1], dict)
                                                        and s[1].get("dst") == post)
                                                       or s[0] == "send_to_post" for s in steps),
                                  moved={ix.row_of.get(x[4]) for x in sides if x[3] == "starless"})
                for lid, pid, image, side, _dst in sides:     # a side wired by hand: Post's layer says it
                    self.set_layer_side(lid, side, pid, image)
                self._follow_post()
        finally:
            self._layer_pool = None
            self.__dict__.pop("_absorbed", None)
        text = name or _step_words(before, steps) or (say(res.toast, _) if res.toast else "")
        if text:
            self.name_step(text)
        return res

    def _do(self, steps=(), raw=None, name=None) -> Result:
        """``_change``, a refusal raised as ValueError with its reason (translated): the facades' way."""
        res = self._change(steps, raw=raw, name=name)
        if not res.ok:
            raise GraphRefused(say(res.reason, _) or _("refused"))
        return res

    # ------------------------------------------------------------------ undo (INTEGRATION §9)
    def _graph_json(self) -> str:
        """The graph as a step keeps it: its blocks, rows and settings in their own order (an undo gives back the same
        graph, not one sorted otherwise)."""
        d = gm.to_dict(self._g)
        d.pop("excluded", None)
        return json.dumps(d, ensure_ascii=False, default=str)

    @contextmanager
    def _edit(self):
        """ProjectModel._edit; a step whose change raised half-way is marked: undoing it leaves nothing to redo (the
        broken state never comes back)."""
        top = self._depth == 0
        mark = self._undo[-1] if top and self._undo else None
        try:
            with super()._edit():
                yield
        except BaseException:
            if top and self._undo and self._undo[-1] is not mark:
                self._undo[-1].raised = True
            raise

    def undo(self, graph: bool = False) -> bool:
        raised = bool(self._undo) and getattr(self._undo[-1], "raised", False)
        done = super().undo(graph)
        if done and raised:                             # a step that raised is taken back for good
            self._redo.pop()
            if len(self._redo_what) > len(self._redo):
                self._redo_what.pop()
        return done

    def named(self, name: str):
        """The project was given its name at its first Save (Main.name_project; no step of Undo): the steps made before
        keep it, so that an Undo never gives a saved project back its "Untitled"."""
        for steps in (self._undo, self._redo):
            for st in steps:
                st.named = name

    def history_cost(self, how: str = "undo") -> ChangeCost:
        """What the window's next Undo (``how`` "undo") or Redo of the workflows would compute again among the results
        computed and up to date, nothing changed (``ChangeCost``; ``lost`` False: nothing to ask). Read as a gesture's
        cost is: the step's graph compiled into a copy of the definition, its keys against the ones of now."""
        from .. import api
        from ..core.project import Target
        steps = self._undo if how == "undo" else self._redo
        if not self.ready or not steps or getattr(steps[-1], "moved", None) is not None:
            return ChangeCost()
        if not any(self.state(v, st) == "done" for v in self.paths for st in self.all_stages(v)):
            return ChangeCost()
        try:
            snap = steps[-1]
            g = gm.from_dict(json.loads(snap[0]))
            g.excluded = [[int(a), str(b)] for a, b in self.p.excluded if any(n["sid"] == int(a) for n in g.nights)]
            p2 = self._what_if_project(g)
            p2.target = Target(**snap[5])
            there = {w.id for w in p2.workflows}
            lost = []
            for v in self.paths:
                if v.pid in there:
                    lost += self._lost(v, set(api.chain(p2, v.pid)), lambda st, w=v.pid: api.stage_key(p2, w, st))
            if lost:
                # the state after the step as the store holds it: a result of its keys computed before (the
                # threshold set back to 6, computed at 6 an hour ago) is up to date again, never announced as computed
                # again (a beta tester's card said "Computes again: Registration..." and Registration stayed green)
                after_states = api.states(p2, update=False)
                lost = [(w, st) for w, st in lost if getattr(after_states.get((w, st)), "state", "") != "done"]
            if not lost:
                return ChangeCost()
            wids = sorted({w for w, _s in lost})
            after = api.cost(p2, wids, self.device, self._history_est)
            before = self.cost(wids)
            return ChangeCost(self._lost_blocks(lost), lost, after.seconds - before.seconds, after.measured)
        except (ValueError, KeyError, TypeError, gm.Invalid, _mm().NotInEngine):
            return ChangeCost()

    def _prune_post(self):
        """Post follows the graph (ProjectModel._prune_post), then the graph's wires to Post follow Post: the step ends
        with the graph and Post agreeing, so an undo gives both back as they were shown. Post's page is told when its
        layers changed (an open page would keep, and save again, the layers of a block gone)."""
        was = json.dumps(getattr(self.p, "post", None) or {}, sort_keys=True, default=str)
        super()._prune_post()
        if not getattr(self, "_provisional", False) and getattr(self, "_g", None) is not None and \
                not getattr(self, "_absorbing", False):
            self._follow_post()
            self._drop_gone_levels()
        if json.dumps(getattr(self.p, "post", None) or {}, sort_keys=True, default=str) != was:
            self.postChanged.emit(None)

    def _follow_post(self) -> bool:
        """The graph's wires to Post and its Combine layers made Post's again (the same step); True when they changed."""
        g2 = self._with_post_wires(self._g)
        if g2 is self._g:
            return False
        rows = [r.id for r in g2.rows] != [r.id for r in self._g.rows]
        self._g = g2
        if rows:                                         # a Combine layers came or went: its block is compiled too
            self.compiled = compile_into(g2, self.p)
            self._sig = self._def_sig()
            self.revision += 1
        return True

    def edited(self):
        """An edit: when it is the first since the project was saved or opened and made one step of Undo, that step's
        snapshot is the project as it is saved (an Undo back to it is no edit left)."""
        was = self._dirty
        super().edited()
        if not was and self._dirty and len(self._undo) == self.__dict__.get("_clean_len", 0) + 1:
            self.__dict__["_saved_snap"] = tuple(self._undo[-1])

    def _set_post_layers(self, layers, source, scope):
        """Post's layers written (by Post itself too): the graph's wires and Combine layers follow them at once."""
        super()._set_post_layers(layers, source, scope)
        self._follow_post_now()

    def set_post_version(self, vid: int):
        """Another version shown: the graph draws its Combine layers."""
        super().set_post_version(vid)
        self._follow_post_now()

    def _follow_post_now(self):
        """Outside a step (a step's end follows Post itself: ``_prune_post``)."""
        if self._depth == 0 and not getattr(self, "_provisional", False) and getattr(self, "_g", None) is not None \
                and not getattr(self, "_absorbing", False) and self._follow_post():
            self.revision += 1
            self.pathsChanged.emit()

    def _snapshot(self):
        mm = _mm()
        from dataclasses import asdict
        if self.__dict__.pop("_absorbed", None) != (id(self.__dict__.get("_graph")), self.revision):
            self._absorb()
        # each session's frames excluded by hand, kept aside: a session removed then brought back by Undo gets them
        # back (the exclusions themselves are no step of Undo)
        aside = self.__dict__.setdefault("_excluded_aside", {})
        for s in self.p.sessions:
            aside[int(s.id)] = [str(b) for a, b in self.p.excluded if int(a) == int(s.id)]
        post = json.dumps(getattr(self.p, "post", None) or {}, sort_keys=True)
        return mm._Snap((self._graph_json(), self.p.current, self.p.stack_mode, None, post, asdict(self.p.target),
                         self.p.description, self.p.name, dict(self.p.acquisition)))

    def _restore(self, src: list, dst: list) -> bool:
        """The graph and Post put back as an earlier snapshot had them, compiled into the same definition."""
        from ..core.project import Target
        if not src:
            return False
        now = self._snapshot()
        now.from_post = src[-1].from_post
        step_after = src[-1].after_post                   # Post as the step left it (model._Snap)
        named = src[-1].named                             # a step made before the project's first Save keeps its name
        journal.stamp(now)
        dst.append(now)
        had = {v.pid: self.block_keys(v) for v in self.paths}
        old_keys = self.block_keys(self.path) if self.path is not None else []
        sel = self.graph_view.get("selected")
        old_g = self._g
        pred = None
        if sel in old_g.blocks:
            try:
                pred = gm.Index(old_g).pred(sel)
            except (KeyError, IndexError):
                pred = None
        files_before = [(s.id, *(tuple(getattr(s, k)) for k in gm.FILE_KINDS)) for s in self.p.sessions]
        saved = tuple(src[-1]) == self.__dict__.get("_saved_snap")      # the project back as it is saved
        gjson, current, _mode, _none, post, target, description, name, acquisition = src.pop()
        if named is not None:
            name = named
        self.p.target, self.p.description, self.p.name, self.p.acquisition = Target(**target), description, name, \
            dict(acquisition)
        # Post first, then the graph and the views: the graph's wires to Post are read from Post and the workflows,
        # so nothing may read them while one of the three is still the later step's
        post_back = json.loads(post) != (getattr(self.p, "post", None) or {})
        in_post = self.sel_step in ("final", "composition")
        if post_back:
            here = getattr(self.p, "post", None) or {}
            back = json.loads(post)
            if step_after is not None and now.from_post:   # a step of Post: only what it changed comes back, not the
                back = _mm().merge_post(step_after, back, here)    # edits made since in other versions
            if in_post and here.get("active") is not None and {v["id"] for v in back.get("versions", [])} == \
                    {v["id"] for v in here.get("versions", [])} and any(
                    v["id"] == here["active"] for v in back.get("versions", [])):
                back["active"] = here["active"]
            self.p.post = back
            now.after_post = copy.deepcopy(back)          # its own: Post's edits made since are not the step's
            post_back = back != here
        g = gm.from_dict(json.loads(gjson))
        g.excluded = [[int(a), str(b)] for a, b in self.p.excluded]          # the hand exclusions are not undone
        g.excluded = [x for x in g.excluded if any(n["sid"] == x[0] for n in g.nights)]
        back = [n["sid"] for n in g.nights if not any(o["sid"] == n["sid"] for o in old_g.nights)]
        g.excluded += [[sid, f] for sid in back for f in self.__dict__.get("_excluded_aside", {}).get(sid, ())
                       if [sid, f] not in g.excluded]                # a session back: its exclusions with it
        self._g = g
        self.compiled = compile_into(g, self.p)
        if current is not None and any(w.id == current for w in self.p.workflows):
            self.p.current = current
        self._sig = self._def_sig()
        self.revision += 1
        self._rebuild_views()
        files_after = [(s.id, *(tuple(getattr(s, k)) for k in gm.FILE_KINDS)) for s in self.p.sessions]
        if files_after != files_before:
            self.reload_sources()
        self.pending_change = None
        self.edited()
        if saved and self._dirty:                         # an Undo / Redo back to what is saved: no edit left
            self._dirty = False
            self.dirtyChanged.emit(False)
        self._sync(later=True)
        was = json.dumps(self.p.post, sort_keys=True)
        self._prune_post()                                # a layer of a block that is not there any more goes
        post_back = post_back or json.dumps(self.p.post, sort_keys=True) != was
        self._unpatch_rows()
        # the selection on block ids: a block that came back is selected; a variant's block gone leaves the block it
        # was tried from selected (the one chosen before Try variant); another one gone leaves its predecessor selected
        came = [b for b in g.blocks if b not in old_g.blocks and g.blocks[b].kind != "post"]
        if came:
            self.graph_view["selected"] = came[0]
        elif sel not in (None, "project") and sel not in g.blocks and not any(r.id == sel for r in g.rows):
            self.graph_view["selected"] = _came_from(old_g, g, sel) or (pred if pred in g.blocks else None)
        if self.paths:
            self.current = next((i for i, v in enumerate(self.paths) if v.pid == self.p.current), 0)
            back = [(i, k) for i, v in sorted(enumerate(self.paths), key=lambda iv: iv[0] != self.current)
                    for k in self.block_keys(v) if k != "post" and k not in had.get(v.pid, [])]
            keys = self.block_keys(self.path)
            if in_post:
                pass
            elif back:
                self.current, self.sel_step = back[0]
            elif self.sel_step and self.sel_step not in ("sources", "final") and self.sel_step not in keys                     and self.sel_step not in {f"{k}@{i}" for i in self.p.separate_sessions()
                                              for k in ("session", "calibration")}:   # a session's block, still there
                j = old_keys.index(self.sel_step) if self.sel_step in old_keys else len(old_keys)
                self.sel_step = next((k for k in reversed(old_keys[:j]) if k in keys), keys[-1] if keys else "sources")
        self.pathsChanged.emit()
        self.currentChanged.emit()
        if post_back:
            self.postChanged.emit(None)
        return True

    # the hooks of ProjectModel._edit that edited the workflows after a change: the graph does it, or nothing is needed
    def _sync_graphs(self):
        """Today the graphs follow options set by code that speaks options: here the blocks are the truth."""

    def _prune_breakpoints(self):
        """A block that leaves a workflow takes its pause with it: the pause is the block's (compiled)."""

    def _follow_branch_names(self):
        """A block's image sent to Post keeps a name saying what it is ("Ha · Gradient" becomes "Ha · Denoise" once its
        last block changes); a name the user gave stays. On the rows and taps of the graph."""
        if getattr(self, "_g", None) is None:
            return
        mm = _mm()
        from .graphnode import BY_KEY
        titles = {mm.ProjectModel.branch_name("", k)[3:] for k in BY_KEY}
        names = {w.name for w in self.p.workflows}
        renames = {}
        for w in self.p.workflows:
            flow, sep, title = w.name.partition(" · ")
            if not sep or w.blocks is None or flow not in names - {w.name}:
                continue
            base = title.rsplit(" ", 1)[0] if title not in titles and title.rsplit(" ", 1)[-1].isdigit() else title
            on = [n for n in w.blocks if not n.get("off") and n.get("block") != "output"]
            if base not in titles or not on:
                continue
            want = mm.ProjectModel.branch_name(flow, mm.node_key(on[-1]))
            if want != f"{flow} · {base}":
                renames[w.id] = self.unique_name(want)
        if not renames:
            return
        olds = {w.id: w.name for w in self.p.workflows if w.id in renames}
        q = gm.clone(self._g)
        for f in list(q.rows) + list(q.taps):
            if f.wid in renames:
                f.name = renames[f.wid]
        self._g = q
        self.compiled = compile_into(q, self.p)
        self._sig = self._def_sig()
        self.revision += 1
        for wid, name in renames.items():
            self._rename_layers(wid, name, olds.get(wid))

    def reload_sources(self):
        self._absorb()
        super().reload_sources()

    # ------------------------------------------------------------------ finding things in the graph
    def _flow(self, p, g=None):
        """The row or tap of a workflow (a view, or its id), None."""
        g = g or self._g
        wid = int(getattr(p, "pid", p))
        return next((f for f in list(g.rows) + list(g.taps) if f.wid == wid), None)

    def _row(self, p, g=None):
        f = self._flow(p, g)
        if f is None or not isinstance(f, gm.Row):
            raise GraphRefused(_("not in workflow"))
        return f

    def _chain(self, p, g=None):
        """The block ids of a workflow's chain, in order (its nights excluded)."""
        g = g or self._g
        f = self._flow(p, g)
        if f is None:
            return []
        ix = gm.Index(g)
        if isinstance(f, gm.Row):
            return ix.effective(f.id)
        if f.block not in ix.row_of:
            return []
        eff = ix.effective(ix.row_of[f.block])
        return eff[:eff.index(f.block) + 1]

    def _bid(self, p, key, g=None):
        """The graph block of a view key ("fond~2", "calibration@3", "fusion", "session@2") in a workflow, None."""
        g = g or self._g
        wid = int(getattr(p, "pid", p))
        base, at, sid = key.partition("@")
        mm = _mm()
        for bid, pairs in (self.compiled.map or {}).items():
            blk = g.blocks.get(bid)
            if blk is None:
                continue
            for w, n in pairs:
                if w != wid:
                    continue
                k = _VIEW_OF_NAME.get(n) or mm.view_key(n)
                if k == base and (not at or blk.sid == int(sid)):
                    return bid
        if base == "sources":
            f = self._flow(p, g)
            root = self._root(f, g) if f is not None else None
            if root is not None and root.nights:
                return root.nights[0][0]
        return None

    def _root(self, f, g=None):
        g = g or self._g
        ix = gm.Index(g)
        rid = f.id if isinstance(f, gm.Row) else ix.row_of.get(f.block)
        return ix.row[ix.root(rid)] if rid in ix.row else None

    def _view_of_wid(self, wid):
        self._rebuild_views()
        return self.view(wid)

    def _made_wid(self, res, kind="rows"):
        """The workflow id of the first row (or tap) a gesture made."""
        ids = (res.created or {}).get(kind) or []
        for rid in ids:
            w = self.compiled.wids.get(rid)
            if w is not None:
                return w
        return None

    def _wids(self) -> set:
        return {f.wid for f in list(self._g.rows) + list(self._g.taps) if f.wid is not None}

    def _new_view(self, before: set):
        """The view of the workflow a gesture made (its id not among ``before``)."""
        wid = next((w.id for w in self.p.workflows if w.id not in before), None)
        return self._view_of_wid(wid) if wid is not None else None

    def _sid_block(self, sid, g=None):
        """The Session block drawing a session (the first of them), None for a night no stack draws."""
        g = g or self._g
        return next((b.id for b in g.blocks.values() if b.kind == "session" and b.sid == sid), None)

    # ------------------------------------------------------------------ the blocks of a workflow (Post, the panel)
    def insert_block(self, p, block: str, index: int | None = None, method: str | None = None) -> str:
        mm = _mm()
        wfl = mm.wfl
        g, src = self.graph(p), self.source_kind(p)
        if block == "color" and self.is_mono(p):
            raise ValueError(_(wfl.MONO_NO_COLOUR))
        if index is None:
            index = wfl.insert_place(g, src, block)
            if index is None:
                raise ValueError(self.palette_reason(p, block))
        e = wfl.place_problem(g, src, block, index)
        if e is not None:
            raise ValueError(mm.refused_text(e))
        why = self._synth_solution_reason(p, block)     # (main: Synthetic stars after a combination without the plate
        if why:                                         # solution its inputs bring: refused, in the engine's words)
            raise ValueError(why)
        if block == "align_on":
            self.set_align_on(p, None, method or "stars")
            return "align_on"
        row = self._row(p)
        after = None
        for n in reversed(g[:index]):                     # the block it follows in the graph (the nights' Calibration
            if n["block"] == "calibration":               # and the row's Align on are not blocks of the chain)
                break
            k = mm.node_key(n) if n["block"] != "align_on" else None
            if k is None:
                continue
            after = self._bid(p, k)
            if after is not None:
                break
        ix = gm.Index(self._g)
        if after is None and row.blocks and self._g.blocks[row.blocks[0]].kind in ("image", "combine") and \
                (index > 0 or self._g.blocks[row.blocks[0]].kind == "combine"):
            after = row.blocks[0]                         # after the Image (or Combination) the row starts with: a
            #                                               combination's graph starts after its Output (no node of it)
        if after is not None and after not in row.blocks:
            if row.fork and after == row.fork[1]:
                at = {"type": "insert", "row": row.id, "after": None}
            else:                                         # a block of the part the row shares: in the row holding it
                at = {"type": "insert", "row": ix.row_of[after], "after": after}
        else:
            at = {"type": "insert", "row": row.id, "after": after}
        steps = [("add_block", {"kind": block, "at": at})]
        if method is not None:
            steps.append(("set_method", lambda res: {"block": res[0].created["block"], "method": method}))
        res = self._do(steps)
        new = res.created["block"]
        name = next((n for w, n in self.compiled.map.get(new, []) if w == p.pid), block)
        return mm.view_key(name) if block in wfl.IMAGE_OPS else mm.view_key(block)

    def remove_node(self, p, key: str) -> None:
        why = self.removal_problem(p, key)
        if why:
            raise ValueError(why)
        if key == "align_on":
            self._do([("own_grid", {"row": self._row(p).id})])
            return
        bid = self._bid(p, key)
        if bid is None:
            raise ValueError(_("not in workflow"))
        self._do([("remove_block", {"block": bid})])

    def set_cut(self, paths, key: str, on: bool) -> bool:
        paths = [q for q in paths if self.is_cut(q, key) != on]
        if not paths:
            return False
        for q in paths:
            why = self.can_switch_off(q, key) if on else ""
            if why:
                raise ValueError(why)
        steps, seen = [], set()
        for q in paths:
            if key == "align_on":
                r = self._row(q)
                if r.id not in seen:
                    seen.add(r.id)
                    steps.append(("set_align_off", {"row": r.id}))
                continue
            bid = self._bid(q, key)
            if bid is None:
                raise ValueError(_("not in workflow"))
            if bid not in seen and self._g.blocks[bid].off != on:
                seen.add(bid)
                steps.append(("switch_off", {"block": bid}))
        if not steps:
            return False
        self._do(steps)
        return True

    def set_node_method(self, paths, key: str, method: str) -> bool:
        steps, seen = [], set()
        for q in paths:
            bid = self._bid(q, key)
            if bid is None or bid in seen or self._g.blocks[bid].method == method:
                continue
            seen.add(bid)
            steps.append(("set_method", {"block": bid, "method": method}))
        if not steps:
            return False
        self._do(steps)
        return True

    def set_breakpoint(self, paths, key: str, on: bool = True):
        """Pause after this block in these workflows (or no longer): on the block (its pause), or, for a block the
        graph holds per workflow (a night's Calibration, an Align on), in the workflow's own list."""
        mm = _mm()
        wfl = mm.wfl
        eb = mm.engine_name(key)
        if wfl.base(eb) not in wfl.BLOCKS:
            raise ValueError(f"no breakpoint on {key!r}: it is not a block of the engine")
        want = {}
        for q in paths:
            eb = mm.engine_name(self._bp_key(q, key))
            have = set(self.p.workflow(q.pid).breakpoints)
            new = sorted(have | {eb} if on else have - {eb}, key=wfl.block_order)
            if new != sorted(have, key=wfl.block_order):
                want[q.pid] = (eb, new)
        if not want:
            return
        g = self._g
        steps, kept, switched = [], set(), set()
        for wid, (eb, new) in want.items():
            f = self._flow(wid, g)
            bid = self._bid(wid, mm.view_key(eb) if "@" not in eb else eb, g)
            kind = g.blocks[bid].kind if bid in g.blocks else None
            pausable = kind in ("registration", "selection", "crop", "stacking", "astrometry", "gradient", "deconv",
                                "denoise", "color", "stars", "synth", "image", "combine")
            if f.pauses is None and pausable:
                for other in list(g.rows) + list(g.taps):       # the other workflows of a shared block keep theirs
                    if other.wid not in want and other.wid is not None and other.id not in kept \
                            and bid in self._chain(other.wid, g) and other.pauses is None \
                            and any(w.id == other.wid for w in self.p.workflows):
                        kept.add(other.id)
                        steps.append(("set_flow_pauses", {"flow": other.id,
                                                          "pauses": list(self.p.workflow(other.wid).breakpoints)}))
                if g.blocks[bid].pause != on and bid not in switched:
                    switched.add(bid)
                    steps.append(("set_pause", {"block": bid}))
            else:
                steps.append(("set_flow_pauses", {"flow": f.id, "pauses": list(new)}))
        # a block's pause set here is these workflows' only: the others holding their own list keep it as it is (the
        # core takes a block's pause into every list of the workflows through it, the page's gesture)
        if switched:
            mine = {self._flow(wid, g).id for wid in want}
            steps = [s for s in steps if s[0] == "set_pause"] + [s for s in steps if s[0] != "set_pause"] + [
                ("set_flow_pauses", {"flow": x.id, "pauses": list(x.pauses)}) for x in list(g.rows) + list(g.taps)
                if x.pauses is not None and x.id not in mine and x.id not in kept]
        if steps:
            self._do(steps)

    # ------------------------------------------------------------------ settings (they are the blocks')
    def _owner(self, g, wid, stage):
        """Where a workflow's setting of ``stage`` is stored: ("block", id, stage) | ("row", row id, stage) |
        ("extra", None, stage)."""
        base, at, sid = stage.partition("@")
        f = self._flow(wid, g)
        if base in ("inventory", "calibrate") and at:
            root = self._root(f, g)
            c = next((c for s, c in (root.nights if root else []) if c is not None and g.blocks[c].sid == int(sid)),
                     None)
            return ("block", c, base) if c is not None else ("extra", None, stage)
        if stage in _ROW_STAGES:
            return ("row", f.id, stage) if isinstance(f, gm.Row) else ("extra", None, stage)
        q = gm.clone(g)
        for b in self._chain(wid, g):
            if stage in owned_stages(q, b):
                return "block", b, stage
        return "extra", None, stage

    def set_param(self, p, stage: str, name: str, value, suggested=None):
        ids = [q.pid for q in (self.scope_paths() if p is None else [p])]
        if value is not None and suggested is not None and value == suggested:
            value = None
        self._set_params(ids, [(stage, name, value)])
        self._patch_rows(ids, stage, name, value)

    def _set_params(self, ids, items):
        """Settings stored in these workflows, as the engine stores them (a value equal to a known suggestion is not
        kept: api.set_param's rule, read through api.with_change; an invalid value raises ValueError naming it)."""
        from .. import api
        want = []
        for wid in ids:
            for stage, name, value in items:
                c = api.with_change(self.p, wid, {"kind": "param", "stage": stage, "name": name, "value": value})
                want.append((wid, stage, name, (c.params.get(stage) or {}).get(name)))
        steps = []
        for wid, stage, name, v in want:
            f = self._flow(wid)
            if f is None:
                raise GraphRefused(_("not in workflow"))
            steps.append(("set_flow_param", {"flow": f.id, "stage": stage, "name": name, "value": v}))
        self._do(steps)

    def set_trunk_param(self, stage: str, name: str, value) -> bool:
        try:
            self._set_params([q.pid for q in self.paths], [(stage, name, value)])
        except ValueError:
            return False
        return True

    def apply_change(self, paths, ch) -> list[str]:
        """Replace: the change goes to these workflows (settings on the blocks holding them, a method on its block)."""
        mm = _mm()
        ids = [q.pid for q in paths]
        notes: list[str] = []
        if ch["kind"] == "many":                          # several edits of one block, confirmed together: one step
            with self.batch():
                for c in ch["changes"]:
                    notes += [n for n in self.apply_change(paths, c) if n not in notes]
            return notes
        if ch["kind"] in ("param", "params"):
            items = [(c["stage"], c["name"], c["value"]) for c in mm.ProjectModel._api_changes(ch)]
            self._set_params(ids, items)
            for q in paths:
                if ch["kind"] == "param":
                    self._patch_rows([q.pid], ch["stage"], ch["name"], ch.get("value"))
            return notes
        if ch["kind"] == "combine_type":                  # another recipe (the workflow's name following it)
            with self.batch():
                for q in paths:
                    said = self.set_combination_type(q, ch["type"])
                    if said:
                        notes.append(said)
            return notes
        if ch["kind"] in ("recipe", "method", "combine"):
            # a combination's hues and intensities, when Post mixes its filters, are its graph settings (no run, never
            # a layer of Post: client/postfusion.py); the rest (the balance, the stars) its engine's: one step
            steps = self._block_steps(paths, ch)
            if steps:
                self._do(steps)
            return notes
        if ch["kind"] == "layers_graph":                  # a Combine layers' graph settings, on its block: one step
            from ..graphcore.rules import GRAPH_SETTINGS
            from . import postfusion
            self._do([("set_setting", {"block": ch["block"], "key": GRAPH_SETTINGS,
                                       "value": postfusion.layers_graph(ch["values"])})])
            return notes
        steps, seen = [], set()
        for q in paths:
            for bid, method in self._method_change(q, ch):
                if bid not in seen:
                    seen.add(bid)
                    steps.append(("set_method", {"block": bid, "method": method}))
        if steps:
            self._do(steps)
        return notes

    def _block_steps(self, paths, ch) -> list:
        """The graph core's steps of a change made on one block of these workflows: a parameter of a combination's
        recipe (``recipe``: name, value) or the method of a block placed on the graph only (``method``: the view's key,
        the engine's method), each block once."""
        steps, seen = [], set()
        for q in paths:
            if ch["kind"] in ("combine", "combine_type"):     # the combination's draft: several settings, one step
                bid = self._combine_block(q)
                if bid is not None and bid not in seen:
                    seen.add(bid)
                    steps += self._combine_steps(bid, ch["values"], q.pid) if ch["kind"] == "combine" else \
                        [("set_combination_type", {"block": bid, "type": ch["type"]})]
                continue
            if ch["kind"] == "recipe":
                bid = self._combine_block(q)
                op = ("set_recipe_value", {"block": bid, "name": ch["name"], "value": ch["value"]})
            else:
                bid = self._bid(q, ch["key"])
                if bid is None or self._g.blocks[bid].method == ch["method"]:
                    continue
                op = ("set_method", {"block": bid, "method": ch["method"]})
            if bid is not None and bid not in seen:
                seen.add(bid)
                steps.append(op)
        return steps

    def _combine_steps(self, bid, values: dict, pid: int | None = None) -> list:
        """The graph core's steps of the combination editor's draft on block ``bid`` (client/combineedit.py): its hues
        and intensities, when they are graph settings (``graph_tunable``), by ``set_setting`` (the whole graph settings:
        postfusion.new_tune); a setting of its stage (a hue of the four types, Balance, Stars) by ``set_param``, a
        parameter of another recipe by ``set_recipe_value``, the inputs' weights ({role: weight}) by ``set_input``."""
        from ..graphcore.rules import GRAPH_SETTINGS
        from ..stages import recipes
        blk = self._g.blocks[bid]
        stage = combos.stage(blk)
        out = []
        c = self._combination(pid) if pid is not None else None
        if c is not None and self.graph_tunable(pid):
            from . import postfusion
            part, values = postfusion.split_change(c[1], values)
            if part:
                tune = postfusion.new_tune(c[0], c[1], c[2], (blk.settings or {}).get(GRAPH_SETTINGS), part)
                out.append(("set_setting", {"block": bid, "key": GRAPH_SETTINGS, "value": tune}))
        for name, v in values.items():
            if name == "weights":
                for role, w in sorted(v.items()):
                    out.append(("set_input", {"block": bid, "port": self._port(bid, role), "weight": float(w)}))
            elif stage == recipes.RECIPE_STAGE and name not in ("balance", "stars", "colours", "stretches"):
                out.append(("set_recipe_value", {"block": bid, "name": name, "value": v}))
            else:
                out.append(("set_param", {"block": bid, "stage": stage, "name": name, "value": v}))
        return out

    def _method_change(self, q, ch):
        """A change of an option that is a block's method: [(block, method)]; ◇ raises NotInEngine; an option that
        adds or takes a block is not ported."""
        mm = _mm()
        key, v = ch["key"], ch["value"]
        if key == "dn":
            if v not in mm.DN_ENGINE:
                raise mm.NotInEngine(mm.NOT_IN_ENGINE)
            kind, method = "denoise", mm.DN_ENGINE[v]
        elif key == "fond":
            kind, method = "gradient", mm.GRADIENT_ENGINE.get(v, "polynomial")
        elif key in ("deconv_m",):
            kind, method = "deconv", mm.DECONV_ENGINE.get(v, "rl")
        else:                                           # a method of no block of the graph: said, never raised raw
            raise mm.NotInEngine(mm.NOT_IN_ENGINE)
        b = next((b for b in self._chain(q.pid) if self._g.blocks[b].kind == kind), None)
        return [(b, method)] if b is not None else []

    def add_variant(self, p, ch, title: str):
        """Try as variant: a copy of the workflow through the changed block, the change made on the copy."""
        if ch["kind"] == "many":                          # the first edit makes the variant, the others go on it
            with self.batch():
                q = self.add_variant(p, ch["changes"][0], title)
                for c in ch["changes"][1:]:
                    self.apply_change([q], c)
            return self.view(q.pid) or q
        steps = self._variant_steps(p, ch, title)
        words = ""
        if ch["kind"] in ("param", "params"):             # Undo names it in the user's words, as a setting's step
            try:
                first = _mm().ProjectModel._api_changes(ch)[0]
                words = _param_words(first["stage"], first["name"], first["value"])
            except (KeyError, ValueError, TypeError, IndexError, AttributeError):
                words = ""
        else:
            words = _step_words(self._g, [("set_method", steps[0][1]["change"] | {"block": steps[0][1]["block"]})])                 if "method" in steps[0][1].get("change", {}) else ""
        res = self._do(steps, name=f"{_('Try variant')} · {words}" if words else None)
        return self._view_of_wid(self._made_wid(res))

    #: the stages a variant takes from the stack's start: its frames, their calibration, registration and stack
    _STACK_STAGES = ("inventory", "calibrate", "register", "stack")

    def _variant_fork(self, p, stage: str):
        """The block a variant of a setting no block holds starts from: a setting of the stack's start (a Calibration
        held by the stack, the frames' limit) copies the whole stack, drawing the same nights (its night's Calibration,
        else the stack's first block); any other (the Output, Align on) the workflow's last block."""
        base = stage.partition("@")[0].partition("~")[0]
        chain = self._chain(p.pid)
        if base in self._STACK_STAGES:
            f = self._flow(p.pid)
            root = self._root(f) if f is not None else None
            if root is not None:
                c = next((c for _s, c in root.nights if c is not None), None)
                if c is not None:
                    return c
                if root.blocks:
                    return root.blocks[0]
        return chain[-1] if chain else None

    def _variant_steps(self, p, ch, title: str) -> list:
        """The graph core's steps of Try variant for one change of the panel (a setting, settings, a method)."""
        mm = _mm()
        if ch["kind"] == "layers_graph":                  # a Combine layers' graph settings: no workflow to copy
            raise GraphRefused(_("{lab}: no variant from here").format(lab=_("Combine layers")))
        if ch["kind"] in ("combine", "combine_type"):     # the draft made on the variant's copy of the block
            bid = self._combine_block(p)
            if bid is None:
                raise ValueError(_("not in workflow"))
            steps = [("try_variant", {"block": bid, "change": {"off": False}, "name": self.unique_name(title)})]
            for op, kw in self._block_steps([p], ch):
                steps.append((op, lambda res, kw=kw: dict(kw, block=res[0].focus)))
            return steps
        if ch["kind"] in ("recipe", "method"):            # the change made on the copy of its block
            op, kw = (self._block_steps([p], ch) or [(None, None)])[0]
            if op is None:
                raise ValueError(_("not in workflow"))
            change = {"method": kw["method"]} if op == "set_method" else None
            steps = [("try_variant", {"block": kw["block"], "change": change or {"off": False},
                                      "name": self.unique_name(title)})]
            if change is None:                            # a recipe's value: set on the variant's copy of the block
                steps.append(("set_recipe_value", lambda res, kw=kw: dict(kw, block=res[0].focus)))
            return steps
        if ch["kind"] in ("param", "params"):
            items = [(c["stage"], c["name"], c["value"]) for c in mm.ProjectModel._api_changes(ch)]
            kind, bid, _st = self._owner(self._g, p.pid, items[0][0])
            if items[0][0] == "stack" and kind == "block":
                own = "selection" if items[0][1] in _SELECTION else "crop" if items[0][1] == "zone" else "stacking"
                bid = next((b for b in self._chain(p.pid) if self._g.blocks[b].kind == own), bid)
            if kind != "block":
                # held by the workflow's row or its leftovers (a one-session stack's Calibration, the Output): the
                # variant is made from the block it starts from, unchanged, and the settings go to the variant's row
                bid = self._variant_fork(p, items[0][0])
                if bid is None:
                    raise GraphRefused(_("No variant from here: this workflow has no block to start one from"))
                steps = [("try_variant", {"block": bid, "change": {"off": bool(self._g.blocks[bid].off)},
                                          "name": self.unique_name(title)})]
                for st, nm, v in items:
                    steps.append(("set_flow_param", lambda res, st=st, nm=nm, v=v: {
                        "flow": (res[0].created or {}).get("row"), "stage": st, "name": nm, "value": v}))
                return steps
            stage = items[0][0].partition("@")[0]
            steps = [("try_variant", {"block": bid, "change": {"param": [stage, items[0][1], items[0][2]]},
                                      "name": self.unique_name(title)})]
            for st, nm, v in items[1:]:
                steps.append(("set_param", lambda res, st=st, nm=nm, v=v: {"block": res[0].focus, "stage": st,
                                                                            "name": nm, "value": v}))
            return steps
        pairs = self._method_change(p, ch)
        if not pairs:
            raise ValueError(_("not in workflow"))
        bid, method = pairs[0]
        return [("try_variant", {"block": bid, "change": {"method": method}, "name": self.unique_name(title)})]

    def variant_refusal(self, p, ch) -> str:
        """Why Try variant cannot be made of this change in workflow ``p`` (translated), "" when it can: the steps tried
        on a copy of the graph, nothing changed."""
        try:
            first = ch["changes"][0] if ch["kind"] == "many" else ch
            steps = self._variant_steps(p, first, f"{p.name} · variant")
            view = copy.deepcopy(self.graph_view)
            _g, res = apply_many(self._without_layer_rows(self._g, steps), list(steps), view, _)
        except (ValueError, KeyError, NotPorted, gm.Invalid) as e:
            return str(e) or _("No variant from here")
        return "" if res.ok else (say(res.reason, _) or _("No variant from here"))

    # ------------------------------------------------------------------ the graph's settings (client/postfusion.py)
    def fusion_graph(self, pid: int) -> dict | None:
        """A combination's graph settings ({"hues", "weights"}) when its hues and intensities are graph settings
        (``graph_tunable``) and it has its own; else None (its stored values)."""
        from ..graphcore.rules import GRAPH_SETTINGS
        q = self.view(pid)
        if q is None or not self.graph_tunable(pid):
            return None
        try:
            bid = self._combine_block(q)
        except (ValueError, KeyError):                   # (GraphRefused: a workflow the graph does not draw yet)
            return None
        blk = self._g.blocks.get(bid) if bid is not None else None
        got = (blk.settings or {}).get(GRAPH_SETTINGS) if blk is not None else None
        return copy.deepcopy(got) if got else None

    def layers_graph(self, block) -> dict:
        """A Combine layers block's graph settings, whole (postfusion.layers_graph: its own over a new layer's)."""
        from ..graphcore.rules import GRAPH_SETTINGS
        from . import postfusion
        blk = self._g.blocks.get(block) if block is not None else None
        return postfusion.layers_graph((blk.settings or {}).get(GRAPH_SETTINGS) if blk is not None else None)

    def _layers_block_of(self, lay: dict):
        """The Combine layers block of the graph a layer of Post stands for: the block drawn for it (its ``lid``), else,
        for a layer just made, the first one over its workflow that has no layer yet; None."""
        try:
            bm = self.block_map
            nodes = [n for n in bm.nodes if n.key == "composition"]
        except Exception:  # noqa: BLE001 - no map of the blocks yet: none
            return None
        n = next((n for n in nodes if n.lid is not None and n.lid == lay.get("id")), None)
        if n is None:
            n = next((n for n in nodes if n.lid is None and n.paths and n.paths[0].pid == lay.get("pid")), None)
        return bm.block_of(n) if n is not None else None

    def graph_copy(self, lay: dict) -> dict | None:
        """What a Combine layers layer takes from the graph (model.ProjectModel.graph_copy), node by node: its block's
        blend, stretch and sliders, the hues and intensities of the combination it shows by its filters (``tune``) and
        of each combination nested in it (``tunes``, by the node's path: client/postfusion.py)."""
        from . import postfusion
        if not lay or lay.get("kind") != "workflow" or lay.get("part") not in (None, "combined"):
            return None
        out: dict = {}
        bid = self._layers_block_of(lay) if lay.get("part") == "combined" else None
        if bid is not None:
            out.update(self.layers_graph(bid))
        tree = self.post_graph_tree(lay)
        tunes: dict = {}
        for path, node in postfusion.node_paths(tree).items() if tree else ():
            if node["kind"] != "mix":
                continue
            if path in ("", "starless"):
                if lay.get("starless") == "output" or lay.get("part") is None:
                    out[postfusion.TUNE] = self.block_graph(node["block"])
            else:
                tunes[path] = self.block_graph(node["block"])
        if tunes:
            out[postfusion.TUNES] = tunes
        return out or None

    # ------------------------------------------------------------------ the layer tree (#181)
    def block_graph(self, bid) -> dict | None:
        """The graph settings kept on a block of the combination family ({"hues", "weights"} of a combination), a copy;
        None when it has none of its own."""
        from ..graphcore.rules import GRAPH_SETTINGS
        blk = self._g.blocks.get(bid) if bid is not None else None
        got = (blk.settings or {}).get(GRAPH_SETTINGS) if blk is not None else None
        return copy.deepcopy(got) if got else None

    def post_graph_tree(self, lay: dict) -> dict | None:
        """The layer tree of a layer of Post as the graph gives it (graphcore post.mix_tree, on block ids; derived, never
        saved): a Combine layers layer from the images its two sides read (its Background, its Stars side), a workflow's
        Output layer from the block that sends it to Post. None for another layer or a workflow the graph does not draw.
        Read from the layer, not from a block drawn for it: any version of Post has one."""
        from ..graphcore import post as gp
        g = self._g
        if lay.get("kind") != "workflow" or lay.get("pid") is None:
            return None
        pid = int(lay["pid"])
        flows = gp._flows(g)
        if lay.get("part") is None:
            at = gp.place_of(g, pid, None, flows)
            return gp.mix_tree(g, at[0], at[1]) if at else None
        if lay.get("part") != "combined":
            return None
        at = gp.place_of(g, pid, None if lay.get("starless") == "output" else "starless", flows)
        sp = lay.get("stars_pid", pid)
        st = gp.place_of(g, int(sp), None if lay.get("stars_image") == "output" else "stars", flows) \
            if sp is not None else None
        return gp.layers_tree(g, list(at) if at else None, list(st) if st else None)

    def node_fusion(self, pid: int, tune=None, over: dict | None = None) -> dict | None:
        """The description of a combination as a node of the layer tree (postfusion.describe, with its title): from
        ``tune`` (the node's own settings; None: the block's stored values). Whatever the node is: the layer tree says
        whether Post mixes it."""
        from ..stages import recipes
        from . import postfusion
        from .graphnode import port_name
        c = self._combination(pid) if pid is not None else None
        if c is None:
            return None
        stage, spec, stored, inputs, _why = c
        names = {r: port_name(r) for r in recipes.roles(spec)}
        f = postfusion.describe(stage, spec, postfusion.tuned_stored(stage, spec, stored, tune), names, over,
                                inputs=inputs)
        f["title"] = self.shown_title(pid)
        return f

    def post_tree(self, lay: dict, live: dict | None = None) -> dict | None:
        """The layer tree of a layer of Post as Post's mixers read it (``post_graph_tree``, each node described):
        {"kind": "layers", "block", "sides": {"starless": node, "stars": node}}; {"kind": "mix", "block", "pid",
        "title", "fusion": postfusion.describe, "roles": {role: node}}; {"kind": "image", "block", "port"}; {"kind":
        "fixed", "block", "combination": the combination's title, "by": the title of the block that fixes it (None
        for a recipe composed as lightness and colour), "why": "after" | "depth" | "lightness"}. A node's path names
        it in every saved key (postfusion.child)."""
        from ..graphcore import rules
        from . import postfusion
        tree = self.post_graph_tree(lay)
        if tree is None:
            return None
        g = self._g
        ix = gm.Index(g)

        def title(b):
            return rules.title(g, b, ix, _) if b is not None else None

        def conv(n, path):
            k = n["kind"]
            if k == "layers":
                return {"kind": "layers", "block": n["block"], "sides": {s: conv(c, s) for s, c in n["sides"].items()}}
            if k == "mix":
                r = ix.row.get(ix.row_of.get(n["block"]))
                pid = r.wid if r is not None else None
                return {"kind": "mix", "block": n["block"], "pid": pid, "title": title(n["block"]),
                        "fusion": self.node_fusion(pid, postfusion.tune_at(lay, path), (live or {}).get(path)),
                        "roles": {role: conv(c, postfusion.child(path, role)) for role, c in n["roles"].items()}}
            if k == "fixed":
                return {"kind": "fixed", "block": n["block"], "combination": title(n["block"]), "by": title(n["by"]),
                        "why": n["why"]}
            return dict(n)
        return conv(tree, "")

    def node_copies(self, lay: dict, tree: dict | None = None) -> dict | None:
        """The nested mixes of a layer that have no entry in its ``tunes`` yet, each with its block's graph settings
        (None: none of its own): what ``with_node_copies`` puts. The layer's own mix (``tune``) is copied when the layer
        is made."""
        from . import postfusion
        tree = tree if tree is not None else self.post_graph_tree(lay)
        if tree is None:
            return None
        have = lay.get(postfusion.TUNES) or {}
        out = {path: self.block_graph(n["block"]) for path, n in postfusion.node_paths(tree).items()
               if n["kind"] == "mix" and path not in ("", "starless") and path not in have}
        return {postfusion.TUNES: out} if out else None

    def _drop_gone_levels(self) -> bool:
        """The own settings of a level the graph no longer has (a combination no longer mixed at that node) are dropped from the layers of every version, when the
        graph change that took the level away is committed (never before: a graph Undo gives the layers back as the step
        found them, the settings with them). Nothing is moved to another level: the level, when it comes back, starts
        again from the graph's settings."""
        from . import postfusion
        changed = False
        for v in (getattr(self.p, "post", None) or {}).get("versions") or []:
            for lay in v.get("layers") or []:
                if lay.get("kind") != "workflow" or lay.get("part") not in (None, "combined"):
                    continue
                tree = self.post_graph_tree(lay)
                if tree is not None:
                    nodes = postfusion.node_paths(tree)
                    changed |= postfusion.drop_tunes(lay, [p for p, n in nodes.items() if n["kind"] == "mix"])
                    changed |= postfusion.prune(v.get("layers") or [], lay, nodes)
                    if lay.get("part") is None:                  # (its side is the layer itself: a filter goes to the layer)
                        for f in v.get("layers") or []:
                            if f.get("kind") == "filter" and f.get("target") == lay.get("id") and f.get("sub") in postfusion.SIDES:
                                f["sub"] = None
                                changed = True
        return changed

    def _mixed_blocks(self) -> set:
        """The combinations of the graph Post mixes: the nodes of kind mix in the tree of each layer of Post."""
        from . import postfusion
        out: set = set()
        for lay in self.post_layers():
            tree = self.post_graph_tree(lay) if lay.get("part") in (None, "combined") else None
            out |= {n["block"] for n in postfusion.node_paths(tree).values() if n["kind"] == "mix"} if tree else set()
        return out

    def graph_tunable(self, pid: int) -> bool:
        """Whether a combination's hues and intensities are graph settings (client/postfusion.py): its recipe is not
        composed as lightness and colour and it is not the stars alone (the model's rule, wherever the combination is
        used: Inspect, the recipe panel, drafts), and the layer trees of Post do not have it as a fixed image (a block
        after it, too deep). Post's nodes take their own copy of the settings either way (``graph_copy``)."""
        q = self.view(pid)
        c = self._combination(pid) if q is not None else None
        if c is None or not super().graph_tunable(pid):
            return False
        if c[3] and all(i.get("image") == "stars" for i in c[3]):
            return False
        try:
            return self._combine_block(q) not in self._fixed_blocks()
        except (ValueError, KeyError):                   # (a workflow the graph does not draw yet)
            return True

    def master_layer(self, pid: int) -> dict | None:
        """The combination's master layer (model.master_layer), only when its hues and intensities are graph settings."""
        return super().master_layer(pid) if self.graph_tunable(pid) else None

    def _fixed_blocks(self) -> set:
        """The combinations the layer trees of Post show as a fixed image (a block follows them, or they are too deep)."""
        from . import postfusion
        out: set = set()
        for lay in self.post_layers():
            tree = self.post_graph_tree(lay) if lay.get("part") in (None, "combined") else None
            out |= {n["block"] for n in postfusion.node_paths(tree).values() if n["kind"] == "fixed"} if tree else set()
        return out

    def keep_variant(self, q):
        self._do([("keep_variant", {"row": self._row(q).id})])
        self.current = self.index_of(q.pid)
        self.currentChanged.emit()

    def drop_variant(self, q):
        self._do([("discard_variant", {"row": self._row(q).id})])
        v = self.view(self.p.current) if self.p.current is not None else None
        self.current = self.paths.index(v) if v in self.paths else min(self.current, len(self.paths) - 1)
        self.currentChanged.emit()

    # ------------------------------------------------------------------ confirming a change (the owner's rule)
    def change_cost(self, change, paths=None) -> ChangeCost:
        """What a change would compute again among the results computed AND up to date, nothing changed: the blocks,
        the stages and the time it adds (``ChangeCost``; ``lost`` False: nothing to ask). ``change``: a change of the
        panel (a dict, kind param / params / opt / many) made in ``paths`` (the panel's scope when None), or the graph
        core's steps of a gesture ([(operation, kwargs)]). A change that only adds something to compute loses
        nothing."""
        if not self.ready:
            return ChangeCost()
        try:
            if isinstance(change, dict):
                return self._panel_cost(change, self.scope_paths() if paths is None else list(paths))
            return self._steps_cost(list(change))
        except _mm().NotInEngine:
            return ChangeCost()
        except (ValueError, KeyError, gm.Invalid):
            return ChangeCost()

    def apply_as(self, change, how: str = "replace", paths=None, title: str = ""):
        """The confirmed change of the panel (or of a view keeping its own draft): ``how`` "replace": made in ``paths``
        (the panel's scope when None) as one Undo step, -> the notes; "variant": made on a variant of the first of
        them, which keeps its results, -> the variant's view."""
        paths = self.scope_paths() if paths is None else list(paths)
        if how == "variant":
            p = paths[0]
            return self.add_variant(p, change, title or f"{p.name} · {change.get('short') or _('variant')}")
        return self.apply_change(paths, change)

    @staticmethod
    def _block_of_stage(stage):
        """The block key (graphnode) a stage is computed in, None for a node the compile adds by itself and the user
        never sees as a block (a workflow's automatic Output, the survey Astrometry fetches)."""
        from .graphnode import STEPS
        of = GraphEditing.__dict__.get("_STAGE_BLOCK")
        if of is None:
            of = {st: b["key"] for b in STEPS for st in b["stages"] if b["key"] != "post"}
            GraphEditing._STAGE_BLOCK = of
        return of.get(stage.partition("@")[0].partition("~")[0])

    def _lost(self, v, stages_now, key_now) -> list:
        """The stages of view v computed and up to date whose key would change (still in the chain), of the blocks the
        user sees."""
        out = []
        for stage in self.all_stages(v):
            if self.state(v, stage) == "done" and stage in stages_now and self._block_of_stage(stage) is not None                     and key_now(stage) != self.stage_key(v, stage):
                out.append((v.pid, stage))
        return out

    #: the panel's options that are a block's method: made on the graph's block (``apply_change``), so costed as that
    #: gesture (the what-if workflow of ``_changed`` keeps the block's method: a computed block lost nothing, never asked)
    _METHOD_KEYS = ("dn", "fond", "deconv_m")

    def _panel_cost(self, ch, paths) -> ChangeCost:
        from .. import api
        subs = ch["changes"] if ch["kind"] == "many" else [ch]
        if all(c["kind"] in ("recipe", "method", "combine", "combine_type") for c in subs):   # made on the graph's block: that gesture's cost
            steps = [s for c in subs for s in self._block_steps(paths, c)]
            return self._steps_cost(steps) if steps else ChangeCost()
        if all(c["kind"] == "layers_graph" for c in subs):      # the graph's settings: nothing computed again
            return ChangeCost()
        if all(c["kind"] == "opt" and c.get("key") in self._METHOD_KEYS for c in subs):
            steps, seen = [], set()
            for c in subs:
                for q in paths:
                    for bid, method in self._method_change(q, c):
                        if bid not in seen:
                            seen.add(bid)
                            steps.append(("set_method", {"block": bid, "method": method}))
            return self._steps_cost(steps) if steps else ChangeCost()
        changed, lost = [], []
        for q in paths:
            c = self._changed(q, ch)
            changed.append(c)
            lost += self._lost(q, set(api.chain(self.p, c)), lambda st, c=c: api.stage_key(self.p, c, st))
        if not lost:
            return ChangeCost()
        after, before = self.cost(changed), self.cost([q.pid for q in paths])
        seconds = after.seconds - before.seconds
        # the workflows that read them (a combination of their images) compute again too: their keys follow (the card
        # said "Stacking, Astrometry" and left the S-H-O out, as the gestures' cost does not)
        mine = {q.pid for q in paths}
        others = [v for v in self.paths if v.pid not in mine]
        p2 = self._what_if_workflows(changed) if others else None
        down = []
        for v in others if p2 is not None else ():
            try:
                down += self._lost(v, set(api.chain(p2, v.pid)), lambda st, w=v.pid: api.stage_key(p2, w, st))
            except (ValueError, KeyError):
                continue
        if down:
            wids = sorted({w for w, _s in down})
            seconds += api.cost(p2, wids, self.device, self._history_est).seconds - self.cost(wids).seconds
        return ChangeCost(self._lost_blocks(lost + down), lost + down, seconds, after.measured)

    def _what_if_workflows(self, changed):
        """The project with these workflows changed (what-if copies of ``_changed``), apart from the project (the
        engine's caches of the frames and its rules shared, as ``_what_if_project``)."""
        from .. import api
        from ..core.project2 import Project2
        p2 = Project2.from_dict(self.p.to_dict(), self.p.root)
        by = {w.id: w for w in changed}
        p2.workflows = [copy.deepcopy(by[w.id]) if w.id in by else w for w in p2.workflows]
        c1, c2 = api._ctx(self.p), api._ctx(p2)
        c2.scan, c2.rules_obj, c2.spec = c1.scan, c1.rules(), c1.spec
        c2.autos, c2.stretch, c2.warm_entries = c1.autos, c1.stretch, c1.warm_entries
        return p2

    def _dry_graph(self, steps):
        """The graph a gesture would give, nothing changed (as ``_change`` makes it); None when refused."""
        before = self._g
        if self._row_kept(steps) or self._lights_first(steps):
            return None
        steps = self._variants_kept(steps)
        base = self._without_layer_rows(before, steps)
        view = copy.deepcopy(self.graph_view)
        g, res = apply_many(base, list(steps), view, _)
        if not res.ok:
            return None
        if any(s[0] == "remove_block" for s in steps):
            g, res = self._with_bare_variants_gone(base, g, res, view)
        if any(s[0] == "delete_row" for s in steps):
            g, res = self._with_lone_sessions_gone(base, g, res)
        return self._with_defaults(g, self.p)

    def _what_if_project(self, g):
        """The definition a graph would compile into, apart from the project (the engine's caches of the frames and
        its rules shared: nothing is read from the disk again)."""
        from .. import api
        from ..core.project2 import Project2
        p2 = Project2.from_dict(self.p.to_dict(), self.p.root)
        compile_into(g, p2)
        c1, c2 = api._ctx(self.p), api._ctx(p2)
        c2.scan, c2.rules_obj, c2.spec = c1.scan, c1.rules(), c1.spec
        c2.autos, c2.stretch, c2.warm_entries = c1.autos, c1.stretch, c1.warm_entries
        return p2

    def _steps_cost(self, steps) -> ChangeCost:
        from .. import api
        if not any(self.state(v, st) == "done" for v in self.paths for st in self.all_stages(v)):
            return ChangeCost()
        g = self._dry_graph(steps)
        if g is None:
            return ChangeCost()
        p2 = self._what_if_project(g)
        there = {w.id for w in p2.workflows}
        lost = []
        for v in self.paths:
            if v.pid in there:
                lost += self._lost(v, set(api.chain(p2, v.pid)), lambda st, w=v.pid: api.stage_key(p2, w, st))
        if not lost:
            return ChangeCost()
        wids = sorted({w for w, _s in lost})
        after = api.cost(p2, wids, self.device, self._history_est)
        before = self.cost(wids)
        return ChangeCost(self._lost_blocks(lost), lost, after.seconds - before.seconds, after.measured)

    def _lost_blocks(self, lost) -> list[str]:
        """The names of the blocks of these stages, in the order of their chains, each once (a stage no block shows,
        such as the survey Astrometry fetches, is not named)."""
        from .graphnode import block_title
        out = []
        for wid, stage in lost:
            _base, sep, num = stage.partition("@")[0].partition("~")
            key = self._block_of_stage(stage)
            if key is None:
                continue
            v = self.view(wid) if key == "fusion" else None          # a combination: by its name ("S-H-O")
            t = v.name if v is not None else block_title(None, f"{key}~{num}" if sep else key)
            if t not in out:
                out.append(t)
        return out

    def done_count(self) -> int:
        """How many stages of the workflows are computed and up to date."""
        return sum(1 for st in getattr(self, "_states", {}).values() if st.state == "done")

    #: what the last gesture of the page made stale, or the work it added (ChangeCost), for its toast; None: nothing
    last_stale = None

    def _done_and_chains(self):
        return ({k for k, st in getattr(self, "_states", {}).items() if st.state == "done"},
                {w: set(c) for w, c in getattr(self, "_chains", {}).items()})

    def stale_watch(self):
        """Before a gesture of the page: the stages computed and up to date, the chains and the run's time (None when
        nothing is computed: the gesture then says nothing more)."""
        self.last_stale = None
        if not self.ready:
            return None
        done, chains = self._done_and_chains()
        if not done:
            return None
        return done, chains, self.total_seconds()

    def stale_said(self, before):
        """After it (applied at once: the gesture is the validation): the blocks the user sees whose up-to-date results
        it made stale ("Computes again"), else the blocks it added to compute ("To compute"), with the time it adds,
        in ``last_stale``; the automatic nodes of the compile never count."""
        self.last_stale = None
        if before is None:
            return
        done, chains, sec = before
        now, chains_now = self._done_and_chains()
        lost = [(w, s) for w, s in done - now if s in chains_now.get(w, ()) and self._block_of_stage(s) is not None]
        added = [(w, s) for w, c in chains_now.items() for s in sorted(c - chains.get(w, set()))
                 if w in chains and self._block_of_stage(s) is not None and (w, s) not in now]
        if not lost and not added:
            return
        order = {(w, s): i for w, c in getattr(self, "_chains", {}).items() for i, s in enumerate(c)}
        stages = sorted(lost or added, key=lambda k: (k[0], order.get(k, 0)))
        self._cache.pop(("cost", None, self.device), None)   # the time after it is worked out now: a total kept from before
        c = self.cost()                                      # the gesture gave the toast "≤ 1 min" over a run of hours
        self.last_stale = ChangeCost(self._lost_blocks(stages), stages, c.seconds - sec, c.measured, again=bool(lost))

    # ------------------------------------------------------------------ workflows: names, copies, deletion
    def rename(self, pid: int, name: str) -> bool:
        name = name.strip()
        if name == self.p.workflow(pid).name or self.name_problem(name, pid=pid):
            return False
        self._rename(pid, name)
        return True

    def _rename(self, pid: int, name: str):
        old = self.p.workflow(pid).name
        f = self._flow(pid)
        if f is None:
            raise GraphRefused(_("not in workflow"))
        step = ("rename_row", {"row": f.id, "name": name}) if isinstance(f, gm.Row) else \
            ("rename_tap", {"tap": f.id, "name": name})
        with self._edit():                                # (the step is named by who asked: Post's page, the panel)
            self._do([step])                              # its Post layers' names in the same step (``_change``)

    def _layers_follow_names(self, before, g):
        """A step that renamed workflows (whatever asked for it: the name typed on a block from F2 or the menu, the
        panel): their layers of Post follow, in the same step."""
        was = {f.wid: f.name for f in list(before.rows) + list(before.taps) if f.wid is not None}
        for f in list(g.rows) + list(g.taps):
            if f.wid in was and was[f.wid] != f.name:
                self._rename_layers(f.wid, f.name, was[f.wid])

    def _rename_layers(self, pid, name, old=None):
        """Post's layers named after a workflow follow its new name (GUI exploration 3.4): those whose name is the
        default one built from the workflow's ("Full", "Full · Combine layers", "Full · Combine layers 2", "Full ·
        Starless image"...); a name the user typed is never replaced, even one that begins with the workflow's."""
        if old is None or old == name:
            return
        import re
        parts = "|".join(re.escape(x) for x in _mm().POST_PART_NAMES.values())
        default = re.compile(re.escape(old) + r"(( · (?:" + parts + r"))?( \d+)?)")
        done = False
        for v in self.p.post["versions"]:
            out = []
            for x in v.get("layers") or []:
                m = default.fullmatch(str(x.get("name", ""))) if x.get("kind") == "workflow" and x.get("pid") == pid                     else None
                out.append({**x, "name": name + m.group(1)} if m else x)
                done = done or bool(m)
            v["layers"] = out
        if done:
            self.postChanged.emit(None)                   # Post's page, when open, reads its layers again

    def duplicate(self, src, name: str):
        """A copy of a workflow: the same blocks drawn once, a workflow of its own ending where src ends (a tap)."""
        new_name = self.unique_name(name)

        def raw(g):
            f = self._flow(src.pid, g)
            chain = self._chain(src.pid, g)
            if f is None or not chain:
                raise GraphRefused(_("not in workflow"))
            t = gm.Tap(gm.new_id(g, "t"), chain[-1], new_name)
            from ..graphcore.operations import _copy_flow
            _copy_flow(t, f)
            t.pauses = list(self.p.workflow(src.pid).breakpoints)
            t.wid, g.next_wid = g.next_wid, g.next_wid + 1
            g.order.append(t.wid)
            g.taps.append(t)
        before = self._wids()
        self._do(raw=raw)
        return self._new_view(before)

    def remove_path(self, i: int):
        pid = self.paths[i].pid
        self._delete_flow(pid)
        self.current = min(self.current, len(self.paths) - 1)
        self.currentChanged.emit()

    def _delete_flow(self, pid):
        f = self._flow(pid)
        if f is None:
            raise GraphRefused(_("not in workflow"))
        if isinstance(f, gm.Tap):
            self._do([("remove_tap", {"tap": f.id})])
            return
        ix = gm.Index(self._g)
        kids = [c for c in ix.children[f.id]]
        if kids:                                          # its variants become workflows of their own: not ported
            raise GraphRefused(_("Its variants start from this workflow: delete them first, or delete its row in the graph"))
        self._do([("delete_row", {"row": f.id})])

    # ------------------------------------------------------------------ a block's image to Post
    def send_to_post(self, p, key: str, name: str):
        if not self.can_send_to_post(p, key):
            raise ValueError(_("no Post from here"))
        bid = self._bid(p, key)
        if bid is None:
            raise ValueError(_("no Post from here"))
        before = self._wids()
        with self._edit():                                # its layer written at once, in the same step
            self._do([("send_to_post", {"block": bid, "name": self.unique_name(name)})])
            v = self._new_view(before)
            if v is not None:
                self._write_branch_layer(v)
        return v

    # ------------------------------------------------------------------ an Image block
    def set_image_file(self, p, path: str | None = None, stretched: bool | None = None,
                       unstretch: str | None = None):
        from ..stages.image import stretched_by_nature
        src = dict(self.p.workflow(p.pid).source or {})
        before = stretched_by_nature(src.get("path") or "")
        old_path = str(src.get("path") or "")
        reset = bool(src.get("unstretch"))
        if path is not None:
            src["path"] = Path(path).as_posix() if path else ""
        if stretched is not None:
            src["stretched"] = bool(stretched)
        elif path and stretched_by_nature(path) and not self.graph(p):
            src["stretched"] = True
        elif path and before and not self.graph(p):
            src["stretched"] = False

        f = self._flow(p.pid)
        root = self._root(f) if f is not None else None
        head = root.blocks[0] if root is not None and root.blocks else None
        if head is None or self._g.blocks[head].kind != "image":
            raise GraphRefused(_("not in workflow"))
        args = {"block": head, "path": src.get("path", ""), "stretched": src.get("stretched")}
        if unstretch is not None:
            args["unstretch"] = unstretch
        changed = path is not None and bool(path) and Path(path).as_posix() != old_path
        with self._edit():
            self._do([("set_image_file", args)])
            if changed:
                self._follow_image_name(p, old_path, str(path))
                if reset and unstretch is None:                 # said in the log, never by a pop-up (#174)
                    self.log("Undo stretch reset on “{name}”: a new image is read as it is",
                             name=self.p.workflow(p.pid).name)

    def _follow_image_name(self, p, old_path: str, new_path: str):
        """The workflow of an Image takes its file's name when it still bears the name its first file gave it (the
        file's name, numbered or not), or its default one when it had no file ("Image 2"): a name typed by the user
        stays. The palette's "for ..." and the group title read it."""
        import re
        name = self.p.workflow(p.pid).name
        old = Path(old_path).stem if old_path else ""
        if old:
            if not (name == old or re.fullmatch(re.escape(old) + r" \d+", name)):
                return
        elif not re.fullmatch(r"Image( \d+)?", name):
            return
        new = self.unique_name(Path(new_path).stem)
        if new != name:
            self._rename(p.pid, new)

    # ------------------------------------------------------------------ combinations
    def _source_port(self, pid, image):
        """(block, out port) a combination's input reading a workflow's image is wired from."""
        chain = self._chain(pid)
        if image in ("starless", "stars"):
            b = next((x for x in chain if self._g.blocks[x].kind == "stars"), None)
            return b, _PORT_OF_IMAGE[image]
        b = next((x for x in reversed(chain) if "image" in gm.out_ports(self._g.blocks[x])), None)
        return b, "image"

    def input_problem(self, p, role: str, pid: int, image: str = "output") -> str:
        """Why a combination's input cannot read this workflow's image, as the project model says, and a workflow of a
        Session alone (no block gives an image yet): its list greys it with that reason (a beta tester picked
        « Session 1 » and got « no workflow », the input left empty)."""
        why = super().input_problem(p, role, pid, image)
        if why:
            return why
        try:
            src, _port = self._source_port(int(pid), image)
        except Exception:  # noqa: BLE001 - a workflow the graph does not draw: nothing to wire from
            src = None
        return "" if src is not None else _("no image yet: place its Stacking first")

    def _combine_block(self, p):
        r = self._row(p)
        head = r.blocks[0] if r.blocks else None
        if head is None or self._g.blocks[head].kind != "combine":
            raise GraphRefused(_("not in workflow"))
        return head

    def _wire_steps(self, j, inputs, ports):
        """The wires of a combination's inputs; ``ports``: {role: the block's port} (its recipe's labels)."""
        steps, fix = [], []
        for i in inputs:
            image = i.get("image", "output") or "output"
            src, port = self._source_port(int(i["pid"]), image)
            if src is None:
                raise ValueError(_("no workflow"))
            dport = ports.get(str(i["role"]), str(i["role"]))
            steps.append(("wire", (lambda res, src=src, port=port, dport=dport, ch=str(i.get("channel", "L")):
                                   {"src": src, "src_port": port, "dst": j(res), "dst_port": dport, "channel": ch})))
            fix.append((dport, int(i["pid"]), None if image == "output" else image))
        return steps, fix

    @staticmethod
    def _fix_wires(g, j, fix):
        """The input wires of combination j carry their workflow's id and image as the engine stores them."""
        for dport, pid, image in fix:
            w = next((w for w in g.wires if w.dst == [j, dport] and w.active), None)
            if w is not None:
                w.wid = pid
                w.image = image

    def add_fusion(self, name: str, kind: str, inputs: list[dict] | None = None):
        def j(res):
            return res[0].created["block"]
        steps = [("add_combination", {"type": kind, "name": self.unique_name(name)})]
        more, fix = self._wire_steps(j, inputs or [], combos.type_ports(kind))
        steps += more

        def raw(g):
            jb = next(r.blocks[0] for r in reversed(g.rows) if r.blocks and g.blocks[r.blocks[0]].kind == "combine")
            self._fix_wires(g, jb, fix)
        before = self._wids()
        self._do(steps, raw=raw)
        return self._new_view(before)

    def remove_fusion(self, p):
        self._do([("delete_row", {"row": self._row(p).id})])
        self.current = min(self.current, len(self.paths) - 1)
        self.currentChanged.emit()

    def set_fusion_input(self, p, role: str, pid: int, image: str = "output") -> bool:
        f = self.p.workflow(p.pid).source["fusion"]
        cur = next((i for i in f["inputs"] if i["role"] == role), None)
        if cur is not None and cur["pid"] == int(pid) and cur.get("image", "output") == image:
            return False
        why = self.input_problem(p, role, int(pid), image)
        if why:
            raise ValueError(why)
        j = self._combine_block(p)
        ch = (cur or {}).get("channel") or self._default_channel(p, role, self.view(int(pid)))
        steps, fix = self._wire_steps(lambda res: j, [{"pid": pid, "role": role, "channel": ch, "image": image}],
                                      {role: self._port(j, role)})
        self._do(steps, raw=lambda g: self._fix_wires(g, j, fix))
        return True

    def set_fusion_channel(self, p, role: str, channel: str) -> bool:
        from ..stages.combine import CHANNELS
        f = self.p.workflow(p.pid).source["fusion"]
        cur = next((i for i in f["inputs"] if i["role"] == role), None)
        if cur is None or channel not in CHANNELS or cur.get("channel", "L") == channel:
            return False
        j = self._combine_block(p)
        self._do([("set_input", {"block": j, "port": self._port(j, role), "channel": channel})])
        return True

    def set_fusion_image(self, p, role: str, image: str) -> bool:
        cur = next((i for i in self.p.workflow(p.pid).source["fusion"]["inputs"] if i["role"] == role), None)
        return cur is not None and self.set_fusion_input(p, role, cur["pid"], image)

    def set_fusion_weight(self, p, role: str, weight: float) -> bool:
        w = self.p.workflow(p.pid)
        st = _mm().wfl.combine_stage(w)
        cur = dict((w.params.get(st) or {}).get("weights") or {})
        weight = round(float(weight), 3)
        if cur.get(role, 1.0) == weight:
            return False
        j = self._combine_block(p)
        self._do([("set_input", {"block": j, "port": self._port(j, role), "weight": weight})])
        return True

    def clear_fusion_input(self, p, role: str) -> bool:
        f = self.p.workflow(p.pid).source["fusion"]
        if not any(i["role"] == role for i in f["inputs"]):
            return False
        j = self._combine_block(p)
        port = self._port(j, role)
        w = next((w for w in self._g.wires if w.dst == [j, port] and w.active), None)
        if w is None:
            return False
        self._do([("unwire", {"wire": w.id})])
        return True

    def _port(self, j, role: str) -> str:
        """The port of combination block ``j`` that takes ``role`` (its recipe's label)."""
        return combos.port_of(self._g.blocks[j], role)

    def _default_channel(self, p, role: str, q) -> str:
        """The channel a new input reads: the one the recipe gives the input when it is not the grey (a dual-band
        image's red for H-alpha), else as the four types always did (model.py)."""
        from ..stages import recipes
        f = self.p.workflow(p.pid).source["fusion"]
        ch = recipes.default_channel(recipes.recipe_of(f), role)
        return ch if ch != "L" else super()._default_channel(p, role, q)

    def recipe_inputs(self, p) -> list[dict]:
        """A combination's inputs as its recipe gives them: [{"role", "label", "type", "channel"}]."""
        return combos.inputs(self._g.blocks[self._combine_block(p)])

    def recipe_status(self, p) -> dict:
        """A combination's recipe against the application's: {"id", "project", "folder", "newer", "changed"}."""
        return combos.status(self._g.blocks[self._combine_block(p)])

    def recipe_parameters(self, p) -> dict:
        """The parameters of a combination's recipe {name: {"default", "min", "max" or "choices", "label", "help"}}
        with their value in this project ("value"), when its stage reads them in ``values`` (the recipes other than
        the four types' frozen ones; theirs are the stage's own settings, shown as any block's): {} else."""
        from ..stages import recipes
        b = self._g.blocks[self._combine_block(p)]
        if combos.stage(b) != recipes.RECIPE_STAGE:
            return {}
        vals = (b.params.get(recipes.RECIPE_STAGE) or {}).get("values") or {}
        out = {n: {**q, "value": vals.get(n, q["default"]), "at_default": vals.get(n, q["default"]) == q["default"]}
               for n, q in combos.parameters(b).items()}
        auto = [n for n, q in out.items() if q["default"] == "auto"]
        if auto:
            # a default its operation works out (the H-beta share, from the inputs' filters): shown as its value
            from ..stages.combine import hbeta_of
            spec = combos.spec(b)
            c = self._combination(p.pid)
            got = hbeta_of(type("P", (), {"values": vals, "bands": (c[2] if c else {}).get("bands") or {}})(), spec,
                           spec["output"]["matrix"]) if spec["output"].get("hbeta_line") else None
            for n in auto:
                if got is not None:                 # the default is the worked-out value, whatever the setting now is
                    if out[n]["value"] == "auto":
                        out[n]["value"] = round(got["default"], 3)
                    out[n]["default"] = round(got["default"], 3)
                if got is not None:                 # which filter receives it, and the value worked out
                    out[n]["note"] = _("Goes to the {channel} channel (486 nm falls in its filter); the default worked "
                                       "out for these filters is {value}.").format(
                        channel=_("green") if got["row"] == 1 else _("blue"), value=number(got["default"], 3))                         if got["default"] > 0 else _("No filter holds 486 nm: the default is 0.")
        return out

    def set_recipe_value(self, p, name: str, value) -> bool:
        """A parameter of a combination's recipe (None: back to its default); ValueError saying why it is refused."""
        self._do([("set_recipe_value", {"block": self._combine_block(p), "name": name, "value": value})])
        return True

    def set_combination_type(self, p, t: str) -> str:
        """Another recipe for a combination (its panel's list): the application's recipe of that type copied in, the
        wires of the inputs it also has kept, one Undo step. Nothing is renamed: a name made from the recipe's title
        ("S-H-O", "S-H-O · Stars") is shown with the recipe's title where the block is titled (graphcore
        combos.retitled), never written over (the reviewer's round 2: toasts of renames the user did not make, Post's
        layer renamed). Returns what the change did, translated (the new recipe's inputs and each wire that went: the
        panel's toast), "" when nothing changed."""
        j = self._combine_block(p)
        blk = self._g.blocks[j]
        if combos.kind(blk) == t:
            return ""
        res = self._do([("set_combination_type", {"block": j, "type": t})])
        return res.toast_text(_) or _("Recipe changed")

    def update_recipe(self, p) -> bool:
        """The application's newer version of a combination's recipe copied into it: the user's click, one Undo
        step; the results it changes become Outdated."""
        self._do([("update_recipe", {"block": self._combine_block(p)})])
        return True

    # ------------------------------------------------------------------ alignment (#165, INTEGRATION 4.3)
    def _align_from(self, ref_pid, block):
        """The block of the target workflow an Align on leaves from: ``block`` an engine node name, None."""
        if ref_pid is None or block is None:
            return None
        return next((b for b, pairs in self.compiled.map.items() for w, n in pairs if w == int(ref_pid) and n == block),
                    None)

    def set_align_reference(self, p, pid: int | None, block: str | None = "auto") -> bool:
        mm = _mm()
        n = self.align_node(p)
        if block == "auto":
            block = self.default_align_source(pid)
        elif block is not None:
            block = mm.engine_name(block)
        if n is None or (n.get("reference") == pid and n.get("reference_block") == block):
            return False
        if pid is not None:
            why = self.join_problem(p.pid, int(pid), True)
            if why:
                raise ValueError(why)
        ref = self._flow(int(pid)) if pid is not None else None
        self._do([("set_align", {"row": self._row(p).id, "ref": ref.id if ref is not None else None,
                                 "block": self._align_from(pid, block), "method": n.get("method")})])
        return True

    def set_align_on(self, p, reference: int | None, method: str = "stars", block: str | None = "auto") -> bool:
        mm = _mm()
        wfl = mm.wfl
        if self.align_node(p) is not None:
            return self.set_align_reference(p, reference, block)
        if block == "auto":
            block = self.default_align_source(reference)
        elif block is not None:
            block = mm.engine_name(block)
        if reference is not None:
            why = self.join_problem(p.pid, int(reference), True)
            if why:
                raise ValueError(why)
        g, src = self.graph(p), self.source_kind(p)
        index = wfl.insert_place(g, src, "align_on")
        if index is None:
            raise ValueError(self.palette_reason(p, "align_on"))
        e = wfl.place_problem(g, src, "align_on", index)
        if e is not None:
            raise ValueError(mm.refused_text(e))
        ref = self._flow(int(reference)) if reference is not None else None
        self._do([("set_align", {"row": self._row(p).id, "ref": ref.id if ref is not None else None,
                                 "block": self._align_from(reference, block) if reference is not None else None,
                                 "method": method})])
        return True

    def align_without_astrometry(self, p, reference: int) -> None:
        self.set_align_on(p, reference)
        astro = [b for b in self._chain(p.pid) if self._g.blocks[b].kind == "astrometry"]
        if astro:
            self._do([("remove_block", {"block": b}) for b in astro])

    # ------------------------------------------------------------------ templates (graphcore.templates)
    def _run_plan(self, plan):
        """A template's plan as one step: its operations, then Post's actions by the model's own Post functions."""
        with self._edit():
            res = self._change(plan.steps)
            if not res.ok:
                raise GraphRefused(say(res.reason, _))
            wids = self.compiled.wids
            rows = res.created["rows"]
            keys = {}
            wid_of = {r: wids.get(r) for r in rows} | dict(wids)
            for a in plan.post(rows):
                if a[0] == "add_layer":
                    keys[a[3]] = self.add_post_layer(wid_of[a[1]], a[2], None)
                elif a[0] == "side":
                    self.set_layer_side(keys[a[1]], a[2], wid_of[a[3]], a[4])
                elif a[0] == "remove_part":
                    self.remove_post_part(wid_of[a[1]], a[2], None)
                elif a[0] == "removed":
                    gone = {(int(x), y) for x, y in self.p.post.get("removed") or []} | \
                        {(wid_of[r], part) for r, part in a[1]}
                    self.p.post = {**self.p.post, "removed": sorted([list(x) for x in gone], key=str)}
        return res

    def _template(self, t, name, opts):
        from ..graphcore import templates
        return templates.build(self._g, t, name, opts, tr=_)

    def apply_template(self, t: dict, name: str, opts: dict) -> Result:
        """A template of the gallery made as one step (its workflow, then Post's layers): -> Result, a refusal saying
        why and changing nothing."""
        self._absorb()
        try:
            return self._run_plan(self._template(t, name, opts))
        except GraphRefused as e:
            return Result(False, reason=str(e))

    def add_sho_rgb(self, name: str, kind: str, filters: list[str], opts: dict):
        self._absorb()
        t = {"kind": "fusion", "rgb_stars": True, "filters": list(filters), "palette": combos.type_title(kind)}
        res = self._run_plan(self._template(t, name, opts))
        return self._view_of_wid(self._fusion_made(res))

    def add_dual_x2(self, name: str, opts: dict):
        self._absorb()
        t = {"kind": "fusion", "dual_x2": True, "palette": "S-H-O"}
        res = self._run_plan(self._template(t, name, opts))
        return self._view_of_wid(self._fusion_made(res))

    def add_mono_combination(self, name: str, kind: str, filters: list[str], opts: dict):
        """The "Mono RGB" / "Mono LRGB" templates (graphcore.templates): one row per filter, the combination of type
        ``kind`` reading their Outputs, one Color block after it; one Undo step. Returns the combination."""
        self._absorb()
        t = {"kind": "fusion", "mono_rgb": True, "filters": list(filters), "palette": combos.type_title(kind)}
        res = self._run_plan(self._template(t, name, opts))
        return self._view_of_wid(self._fusion_made(res))

    def _fusion_made(self, res):
        """The last combination a gesture made reading starless images (or the last one)."""
        out = None
        for rid in res.created["rows"]:
            r = next((x for x in self._g.rows if x.id == rid), None)
            if r is not None and r.blocks and self._g.blocks[r.blocks[0]].kind == "combine":
                out = r.wid if out is None or " · " not in r.name else out
        return out

    def add_filters_combination(self, name: str, kind: str, made: list, stars: bool):
        from ..graphcore import templates
        self._absorb()
        g = self._g
        plan = templates.Plan(g)
        rows = []
        for f, q in made:
            row = self._row(q)
            b = {}
            for x in self._chain(q.pid):
                b[g.blocks[x].kind] = x
            rows.append((f, row.id, b))
        if not stars:
            templates._combination(plan, name, kind, rows, "output")
        else:
            from ..graphcore.msg import name_of
            from ..graphcore.msg import TR
            token = TR.set(_)
            try:
                star_fus = templates._combination(plan, f"{name} · " + name_of("Stars"), kind, rows, "stars")
                fus = templates._combination(plan, name, kind, rows, "starless")
            finally:
                TR.reset(token)
            plan.actions += [("add_layer", fus, "combined", "lay"), ("side", "lay", "starless", fus, "output"),
                             ("side", "lay", "stars", star_fus, "output"), ("remove_part", fus, None),
                             ("remove_part", star_fus, None),
                             ("removed", [(fus, None), (star_fus, None)] + [(r, "combined") for _f, r, _b in rows])]
        res = self._run_plan(plan)
        return self._view_of_wid(self._fusion_made(res))

    # ------------------------------------------------------------------ new workflows
    def _nodes_of(self, opts, src="frames", end=None, colour=True):
        mm = _mm()
        wfl = mm.wfl
        e = mm.KEY_ENGINE_BLOCK.get(end, end) if end else None
        return [dict(n) for n in wfl.from_options(mm.to_engine(dict(opts)), e, src)
                if not n["off"] and (colour or n["block"] != "color")]

    def _new_stack(self, name, sids, nodes, params=None, all_nights=False, end=None, options=None, calibration=True):
        """A stack drawing these sessions with these nodes' blocks, its settings stored where they belong.
        ``options``: a workflow made from options (today's ``add_workflow``): a row made before the free graph, kept
        as its options until the first change of its chain (as the converter keeps one). ``calibration``: its nights
        with their Calibration, or without."""
        from ..graphcore.templates import chain_of
        chain = chain_of(nodes)

        def made(res):
            return res[0].created["row"]
        steps = [("add_stack", {"name": name, "nights": list(sids), "blocks": chain, "align": None,
                                "all_nights": all_nights, "calibration": calibration}),  # no session yet: refused
                 ("set_flow_options", lambda res: {"flow": made(res), "options": copy.deepcopy(options), "end": end})]
        if params:
            steps.append(("store_params", lambda res: {"flow": made(res), "params": copy.deepcopy(params)}))
        before = self._wids()
        self._do(steps)
        return self._new_view(before)

    def _legacy_nodes(self, options, end, src, mono):
        """The blocks a workflow made from options draws (convert._legacy_nodes: a mono one has no Color)."""
        wfl = _mm().wfl
        return [dict(n) for n in wfl.from_options(options, end, src)
                if not n["off"] and n["block"] not in ("image", "output", "align_on", "calibration")
                and not (mono and n["block"] == "color")]

    def _path_params(self, params):
        """today's add_path: a new workflow's settings, the current one's pre-processing when it has none of its own,
        the camera white balance as the project's first workflow has it."""
        mm = _mm()
        params = copy.deepcopy(params or {})
        if not params and self.path is not None:
            params = {s: dict(v) for s, v in self.path.params.items() if s in mm.TRUNK}
        have = [w.params.get("stack", {}).get("white_balance", False) for w in self.p.workflows]
        if (bool(have[0]) if have else True):
            params.setdefault("stack", {})["white_balance"] = True
        return params

    def add_path(self, name: str, opts: dict, params: dict | None = None, end: str | None = None):
        mm = _mm()
        params = self._path_params(params)
        e = mm.wfl.check_end(mm.KEY_ENGINE_BLOCK.get(end, end)) if end else None
        options = mm.wfl.check_options(mm.to_engine(opts))
        sids = [s.id for s in self.p.sessions]
        mono = bool(sids) and all(s.filter for s in self.p.sessions)
        return self._new_stack(name, sids, self._legacy_nodes(options, e, "frames", mono), params, all_nights=True,
                               end=e, options=options)

    def add_graph_workflow(self, name: str, blocks: list[dict], source: dict | None = None,
                           sessions: list[int] | None = None):
        if source is not None:
            raise GraphRefused(_("A workflow from an image is made by placing the image on the graph"))
        sids = list(sessions) if sessions is not None else [s.id for s in self.p.sessions]
        params = self._path_params(None)
        with self._edit():
            cal = any(n.get("block") == "calibration" for n in blocks)
            q = self._new_stack(self.unique_name(name), sids, [n for n in blocks if n.get("block") != "align_on"],
                                params, all_nights=sessions is None, calibration=cal)
            r = self._row(q.pid)
            if r.calib_node != cal:
                def raw(g):
                    self._row(q.pid, g).calib_node = cal
                self._do(raw=raw)
        return self._view_of_wid(q.pid)

    def ensure_frames_workflow(self):
        if not self.p.sessions or any(q.source is None for q in self.paths):
            return None
        return self.add_graph_workflow(_("Workflow"), [])

    def filter_workflow(self, flt: str, opts: dict | None = None, name: str | None = None):
        sids = self.filters().get(flt)
        if not sids:
            return None
        for q in self.paths:
            if q.source is None and q.sessions is not None and sorted(q.sessions) == sorted(sids) and not q.end:
                return q
        mm = _mm()
        o = dict(opts or {"debruitage": True, "etoiles": "garder", "fond": "simple"})
        options = mm.wfl.check_options(mm.to_engine(o))
        with self._edit():                                # one step, as today's
            if self.p.stack_mode == "together":
                self._do([("set_calibrate_together", {"on": False})])
            return self._new_stack(self.unique_name(name or flt), sids, self._legacy_nodes(options, None, "frames", True),
                                   options=options)

    def add_image_workflow(self, name: str, path: str, opts: dict | None = None, stretched: bool = False):
        mm = _mm()
        o = dict(opts or {"debruitage": False, "etoiles": "garder", "fond": "simple"})
        if stretched and o.get("etoiles") == "retirer":
            o["debruitage"] = True
        options = mm.wfl.check_options(mm.to_engine(o))
        src = "stretched" if stretched else "image"
        nodes = self._legacy_nodes(options, None, src, False)
        source = {"path": Path(path).as_posix() if path else "", "stretched": bool(stretched)}
        name = self.unique_name(name)

        def last(res):                                    # the block the last step made (the Image first)
            return next(x.created["block"] for x in reversed(res) if x.created and x.created.get("block"))
        steps = [("add_row", {"kind": "image", "name": name})]
        for n in nodes:
            steps.append(("add_block", lambda res, k=n["block"]: {
                "kind": k, "at": {"type": "insert", "row": res[0].created["row"], "after": last(res)}}))
            if n.get("method") is not None:
                steps.append(("set_method", lambda res, m=n["method"]: {"block": last(res), "method": m}))
        steps += [("set_image_file", lambda res: {"block": res[0].created["block"], "path": source["path"],
                                                  "stretched": source["stretched"]}),
                  ("set_flow_options", lambda res: {"flow": res[0].created["row"], "options": copy.deepcopy(options)})]
        before = self._wids()
        self._do(steps)
        return self._new_view(before)

    def set_graph(self, p, blocks: list[dict]) -> None:
        """A workflow given a whole graph (a template's): its row's chain replaced by these nodes' blocks, its settings
        kept where the new blocks hold them (the others in its leftovers); a row kept as its options is one of blocks
        from then on."""
        self._replace_chain(p, blocks)

    def set_opts(self, p, opts: dict):
        """The options of a workflow replaced as a whole: a workflow of blocks takes the blocks they give (today's
        ``_sync_graphs``); one kept as its options keeps them."""
        mm = _mm()
        wfl = mm.wfl
        w = self.p.workflow(p.pid)
        o = wfl.check_options(mm.to_engine(opts))
        if w.blocks is None:
            src = wfl.source_of(w)
            self._replace_chain(p, self._legacy_nodes(o, w.end, src, self.is_mono(p, frames=False)), options=o)
            return
        src = wfl.source_of(w)
        try:
            same = wfl.options_of(w.blocks, src) == o
        except ValueError:
            same = False
        if not same:
            self._replace_chain(p, wfl.sync_blocks(copy.deepcopy(w.blocks), src, o))

    def add_exit(self, src, end: str, name: str):
        """A workflow that copies another up to Stacking, then goes to its own Output (today's ``api.add_exit``: made
        from options, the settings of the stages it runs)."""
        mm = _mm()
        wfl = mm.wfl
        block = mm.KEY_ENGINE_BLOCK.get(end, end)
        if block not in wfl.EXITS:
            raise ValueError(f"no early output at {block!r} (allowed: {list(wfl.EXITS)})")
        w = self.p.workflow(src.pid)
        chain = wfl.chain(w.options, block, reference=bool(self.p.reference_image))
        params = {s: copy.deepcopy(kv) for s, kv in w.params.items() if s in chain}
        sids = [s.id for s in self.p.sessions]
        mono = bool(sids) and all(s.filter for s in self.p.sessions)
        return self._new_stack(self.unique_name(name), sids, self._legacy_nodes(w.options, block, "frames", mono),
                               params, all_nights=True, end=block, options=dict(w.options))

    def _replace_chain(self, p, blocks, options=None):
        """The row of workflow ``p``: its chain made of these nodes (``options``: kept as these options, made before
        the free graph), its workflow's settings stored again where the new blocks hold them."""
        from ..graphcore.compile import NODE_KINDS
        w = self.p.workflow(p.pid)
        r = self._row(p.pid)
        ix = gm.Index(self._g)
        if r.fork or ix.children[r.id] or any(t.block in r.blocks for t in self._g.taps):
            raise GraphRefused(_("Variants or Post layers start from this workflow: its blocks are changed one by one in the "
                                  "graph"))
        chain, align, cal = [], None, None
        for n in blocks:
            k = n["block"]
            if k == "calibration":
                cal = n
            elif k == "align_on":
                align = n
            elif k in NODE_KINDS:
                chain.append({"kind": k, "method": n.get("method"), "off": bool(n.get("off")), "fork": n.get("fork"),
                              "engine": n.get("name")})
        if align is not None:
            ref = self._flow(align["reference"]) if align.get("reference") is not None else None
            align = {"ref": ref.id if ref is not None else None, "method": align.get("method"),
                     "off": bool(align.get("off"))}
        self._do([("replace_chain", {"row": r.id, "blocks": chain,
                                     "calibration": {"off": bool(cal.get("off"))} if cal is not None else False,
                                     "align": align, "options": copy.deepcopy(options),
                                     "params": copy.deepcopy(w.params)})])

    def add_branch(self, p, key: str, block: str):
        """A new branch (issue #47): a workflow with the settings of ``p``, its chain up to the block ``key``, then
        ``block`` from its defaults, drawn as a variant forking there (beside a night's Calibration: a stack drawing
        the same nights, that night's Calibration its own). Returns the branch and its new block's key."""
        mm = _mm()
        wfl = mm.wfl
        if not self.can_branch(p, key, block):
            raise ValueError(self.palette_reason(p, block) or _("no branch from here"))
        night = self._branch_night(p, key)
        g = self.graph(p)
        i = self.node_index(p, key)
        head = [dict(n) for n in g[:i + 1]] if night is None else []
        method = None
        nxt = g[i + 1] if i is not None and i + 1 < len(g) else None
        if nxt is not None and nxt["block"] == block and block in wfl.METHODS:
            # the same block with the same method would be the same result, drawn once: the branch tries another one
            method = next((m for m in wfl.METHODS[block] if m != nxt["method"]), None)
        n = wfl.node(block, method, name=wfl.new_name(head, block))
        flow = p.name.partition(" · ")[0]                 # beside a block of the frames: named from the flow it leaves,
        if block not in wfl.FRAME_BLOCKS or flow not in {w.name for w in self.p.workflows}:     # not the last branch
            flow = p.name
        bid = self._night_calibration(p, night) if night is not None else self._bid(p, key)
        f = self._flow(p)
        if bid is None or f is None:
            raise ValueError(_("no branch from here"))
        before = self._wids()
        self._do([("add_branch", {"block": bid, "kind": block, "flow": f.id, "method": method,
                                  "name": self.unique_name(self.branch_name(flow, mm.node_key(n)))})])
        new = mm.node_key(n)
        return self._new_view(before), f"{new}@{night}" if night is not None and self.separate_sessions() else new

    def image_name(self, base: str) -> str:
        if not any(isinstance(q.source, dict) and "path" in q.source for q in self.paths):
            return self.unique_name(base)

        def free() -> str:
            names = {x.name for x in self.paths}
            n = 1
            while f"{base} {n}" in names:
                n += 1
            return f"{base} {n}"
        for q in list(self.paths):
            if q.name == base and isinstance(q.source, dict) and "path" in q.source:
                self._rename(q.pid, free())               # the Image named after its kind takes its number
                self._rebuild_views()
        return free()

    # ------------------------------------------------------------------ the calibration (INTEGRATION 4.4)
    def set_stack_mode(self, mode: str) -> bool:
        from ..core.project2 import STACK_MODES
        if mode not in STACK_MODES:
            raise ValueError(f"not a stack mode: {mode!r}")
        if mode == self.p.stack_mode:
            return False
        self._do([("set_calibrate_together", {"on": mode == "together"})])
        return True

    def _night_calibration(self, p, sid):
        """The Calibration block of a night in a workflow's stack."""
        f = self._flow(p)
        root = self._root(f) if f is not None else None
        c = next((c for s, c in (root.nights if root else []) if c is not None and self._g.blocks[c].sid == int(sid)),
                 None)
        if c is None:
            raise GraphRefused(_("not in workflow"))
        return c

    def _set_calibration_files(self, paths, sid: int, kind: str, files) -> None:
        steps, seen = [], set()
        for q in paths:
            c = self._night_calibration(q, sid)
            if c in seen:
                continue
            seen.add(c)
            if files is None:
                if kind in (self._g.blocks[c].own or {}):
                    steps.append(("follow_session", {"block": c, "kind": kind}))
            else:
                steps.append(("set_own_calibration", {"block": c, "kind": kind, "paths": list(files),
                                                      "mode": "replace"}))
        if steps:
            self._do(steps)

    def remove_own_calibration(self, p, sid: int) -> None:
        c = self._night_calibration(p, sid)
        if self._g.blocks[c].own:
            self._do([("remove_own_calibration", {"block": c})])

    # ------------------------------------------------------------------ sessions and their files
    def _night_edit(self, sid, files=None, name=None, flt=None, left_out=None, toast=""):
        """A session's lists of files (``files``: {kind: list}), name, filter or frames left out, as one step: on the
        Session blocks drawing it, else on the night no stack draws."""
        steps = [("set_session_files", {"sid": sid, "kind": k, "paths": list(lst)}) for k, lst in (files or {}).items()]
        if name is not None:
            steps.append(("rename_session", {"sid": sid, "name": name}))
        if flt is not None:
            steps.append(("set_session_filter", {"sid": sid, "filter": flt}))
        if left_out is not None:
            steps.append(("set_left_out", {"sid": sid, "left_out": copy.deepcopy(left_out)}))
        return self._do(steps, name=toast or None)

    def rename_session(self, sid: int, name: str) -> bool:
        name = name.strip()
        s = self.p.session(sid)
        if name == s.name or self.name_problem(name, sid=sid):
            return False
        self._night_edit(sid, name=name)
        return True

    def set_session_filter(self, sid: int, flt: str) -> bool:
        s = self.p.session(sid)
        if flt == s.filter:
            return False
        self._night_edit(sid, flt=flt)
        return True

    def add_filter_session(self, flt: str, name: str = "") -> int:
        from .. import api
        sid = max([s.id for s in self.p.sessions] + [n["sid"] for n in self._g.nights], default=0) + 1
        name = api.unique_session_name(self.p, flt or name) if flt or name else self.new_session_name(sid)
        steps = [("new_night", {"name": name, "filter": flt})]
        if len(self.p.sessions) + 1 >= 2 and self.p.stack_mode == "together":
            steps.append(("set_calibrate_together", {"on": False}))
        self._do(steps, name=_("session “{name}” added").format(name=name))     # its Undo says what it takes back
        return self._g.nights[-1]["sid"]

    def add_session(self, name: str = "", lights=(), **calibration) -> int | None:
        from .. import api
        mm = _mm()
        bad = set(calibration) - set(mm.CALIBRATION_KINDS)
        if bad:
            raise ValueError(f"not kinds of calibration frames: {sorted(bad)}")
        sid = max((s.id for s in self.p.sessions), default=0) + 1
        nm = api.unique_session_name(self.p, name) if name else self.new_session_name(sid)
        files = {"lights": [Path(x).as_posix() for x in lights]} | \
            {k: [Path(x).as_posix() for x in v] for k, v in calibration.items()}

        def raw(g):
            from ..graphcore.operations import _night
            g.nights.append({"sid": sid, "name": nm, "filter": "",
                             "files": {k: list(files.get(k, [])) for k in gm.FILE_KINDS}, "left_out": {}})
            for r in g.rows:                            # a stack of every night draws it too (one made before any
                if r.all_nights and not r.fork and (r.nights or not r.blocks or      # night was added included)
                                                    g.blocks[r.blocks[0]].kind not in ("image", "combine")):
                    last = r.nights[-1][1] if r.nights else None    # calibrated as the stack's nights are
                    pair = _night(g, nm, {k: v for k, v in files.items() if v},
                                  last is not None if r.nights else r.calib_node)
                    for b in pair:
                        if b is not None:
                            g.blocks[b].sid = sid
                    if pair[1] is not None:
                        g.blocks[pair[1]].off = g.blocks[last].off if g.calibrate_together and last else False
                    r.nights.append(pair)
        self._do(raw=raw, name=_("session “{name}” added").format(name=nm))       # its Undo says what it takes back
        self.reload_sources()
        return sid

    def add_session_entries(self, sid: int, kind: str, paths, notes: list | None = None, left: list | None = None,
                            all_images: bool = False, twice: list | None = None) -> int:
        """Files or folders into a kind of a session, each frame stored on its own. A colour image (JPEG, PNG, TIFF)
        beside raw or FITS frames of its folder, given now or already in the kind, is not added (the engine reads a
        file entry as it is: it would be one more frame), unless ``all_images`` (the user's explicit « Take all »):
        its paths go to ``left`` and a note says it. With a ``twice`` list, lights already in another session of the
        same stack are not added either: their paths go there and a note says it (« Add anyway » passes None)."""
        from ..core.project import frame_kind, list_frames
        from .services.worker import norm_path
        mm = _mm()
        if kind not in ("lights",) + tuple(mm.CALIBRATION_KINDS):
            raise ValueError(f"not a kind of frames: {kind!r}")
        s = self.p.session(sid)
        notes = [] if notes is None else notes
        cur = list(getattr(s, kind))
        have = {norm_path(self.p.abspath(e)) for e in cur}
        folders = {norm_path(self.p.abspath(e)) for e in cur if Path(self.p.abspath(e)).is_dir()}

        def known(f) -> bool:
            return norm_path(f) in have or (bool(frame_kind(Path(f))) and norm_path(str(Path(f).parent)) in folders)
        new: list[str] = []
        set_aside: list[str] = []               # a folder's JPEGs beside its raws (list_frames's own rule), said too
        for x in paths:
            px = Path(x)
            files = [str(f) for f in list_frames([str(px)])] if px.is_dir() else [str(px)]
            if px.is_dir():
                set_aside += [q.as_posix() for q in sorted(px.iterdir())
                              if q.is_file() and frame_kind(q) == "colour" and str(q) not in files
                              and not known(str(q))]
            if not files:
                notes.append(("“{name}” holds no frames (camera raw, FITS, JPEG, PNG or TIFF): not added.", px.name))
            elif all(known(f) for f in files):
                notes.append(("“{name}” is already in the session.", px.name))
            for f in files:
                if not known(f):
                    new.append(Path(f).as_posix())
                    have.add(norm_path(f))
        if not all_images:
            from .graphview.files import beside_raws, summary
            aside = set(beside_raws(new, [self.p.abspath(e) for e in cur])) | set(set_aside)
            if aside:
                new = [f for f in new if f not in aside]
                notes.append(("{name} left: beside raw frames", summary(aside)))
                if left is not None:
                    left += sorted(aside)
        if kind == "lights" and twice is not None:     # the same frames already in another session of the project
            from .graphview.files import stack_lights      # (the graph page's own rule: every way of adding reads it)
            mine = next((b for b, o in self._g.blocks.items() if o.kind == "session" and o.sid == sid), None)
            others = {norm_path(self.p.abspath(f)): name for f, name in stack_lights(self._g, session=mine).items()}
            hit = [f for f in new if norm_path(f) in others]
            if hit:
                new = [f for f in new if norm_path(f) not in others]
                names = sorted({others[norm_path(f)] for f in hit})
                from .i18n import _
                notes.append(("{name}", _("{n} already in {sessions}: not added").format(
                    n=len(hit), sessions=", ".join(quoted(x) for x in names))))
                twice += hit
        if not new:
            return 0
        # frames are filed by where they are added, never by their headers: the session's filter stays the user's
        left = copy.deepcopy(s.left_out)
        probe = type("S", (), {"left_out": left})()
        mm.ProjectModel._note_left_out(probe, kind, new, False)
        with self._edit():
            self._night_edit(sid, files={kind: cur + new}, left_out=probe.left_out)
        # its Undo says what it takes back (Edit > Undo said only "a change of the workflows (Graph)")
        from ..graphcore.rules import files_msg
        from .i18n import _ as tr                        # (``_`` is a local name of this function, set further up)
        self.name_step(say(files_msg(len(new), kind, "{n} {one} added to “{t}”", "{n} {kind} added to “{t}”",
                                     t=s.name), tr))
        self.reload_sources()
        return len(new)

    def remove_session_files(self, sid: int, kind: str, files: list[str]) -> bool:
        from .services.worker import norm_path
        s = self.p.session(sid)
        gone = {norm_path(self.p.abspath(f)) for f in files}
        keep: list[str] = []
        for e in getattr(s, kind):
            pth = self.p.abspath(e)
            if norm_path(pth) in gone:
                continue
            if not Path(e).suffix:
                inside = [x for x in self.session_files(sid, kind) if norm_path(str(Path(x).parent)) == norm_path(pth)]
                if any(norm_path(x) in gone for x in inside):
                    keep += [x for x in inside if norm_path(x) not in gone]
                    continue
            keep.append(e)
        once: dict[str, str] = {}
        for e in keep:
            once.setdefault(norm_path(self.p.abspath(e)), e)
        keep = list(once.values())
        if keep == list(getattr(s, kind)):
            return False
        # its Undo says what it brings back, as the adding's says what it takes back
        from ..graphcore.rules import files_msg
        self._night_edit(sid, files={kind: keep}, toast=say(files_msg(
            len(files), kind, "{n} {one} removed from “{t}”", "{n} {kind} removed from “{t}”", t=s.name), _))
        self.reload_sources()
        return True

    def remove_session_entry(self, sid: int, kind: str, entry: str) -> bool:
        from .services.worker import norm_path
        s = self.p.session(sid)
        lst = list(getattr(s, kind))
        keep = [e for e in lst if norm_path(self.p.abspath(e)) != norm_path(self.p.abspath(entry))]
        if len(keep) == len(lst):
            return False
        self._night_edit(sid, files={kind: keep})
        self.reload_sources()
        return True

    def use_from_session(self, src: int, dst: int, kind: str) -> bool:
        mm = _mm()
        if kind not in mm.CALIBRATION_KINDS:
            raise ValueError(f"not a kind of calibration frames: {kind!r}")
        frm, to = self.p.session(src), self.p.session(dst)
        want = [self.p.abspath(e) for e in getattr(frm, kind)]
        if [self.p.abspath(e) for e in getattr(to, kind)] == want:
            return False
        self._night_edit(dst, files={kind: [Path(x).as_posix() for x in want]})
        self.reload_sources()
        return True

    def remove_session(self, sid: int) -> bool:
        """A session out of the project (its files are never touched): its night out of every stack drawing it (a
        stack of that night alone goes with it), its frames excluded by hand, its own settings."""
        if self.session_removal_problem(sid):
            return False
        self._do([("remove_session", {"sid": sid})])
        self.current = max(0, min(self.current, len(self.paths) - 1))
        self.reload_sources()
        return True

    def join_session(self, p, sid: int):
        """A new session joins the chosen flow of frames ``p`` (today's rules: a filter's flow, else a flow of its own;
        see ProjectModel.join_session), on the graph: its night drawn in the stacks of that flow."""
        frames = [w for w in self.p.workflows if w.source is None]
        ses = self.p.session(sid)

        def ids(w):
            return None if w.sessions is None else tuple(sorted(w.sessions))
        flows = {ids(w) for w in frames if ids(w) is None or sid not in ids(w)}
        w = next((x for x in frames if p is not None and x.id == p.pid), None)
        if w is None and p is None and len(flows) == 1:
            w = next(x for x in frames if ids(x) in flows)
        if w is not None and sid in (w.sessions or ()):
            return self._view_of(w.id)
        flt = {x.filter for x in self.p.sessions_of(w.id) if x.id != sid} if w is not None else set()
        like = None
        if w is not None and ses.filter and flt and flt != {ses.filter}:
            like = w
            w = next((x for x in frames if x.sessions and sid not in x.sessions
                      and {s.filter for s in self.p.sessions_of(x.id)} == {ses.filter}), None)
            if w is not None:
                flt = {ses.filter}
        with self._edit():
            if w is None:                                 # a flow of its own: the stacks of every night keep theirs
                mine = [x.id for x in self.p.sessions if x.id != sid]
                every = {x.id for x in frames if x.sessions is None}

                def raw(g):
                    for f in list(g.rows) + list(g.taps):
                        if f.wid in every and f.all_nights:
                            f.all_nights = False
                            f.sessions = list(mine)
                    for r in g.rows:
                        gone = [pr for pr in r.nights if g.blocks[pr[0]].sid == sid]
                        if gone and len(gone) < len(r.nights) and not r.fork:
                            for pr in gone:
                                r.nights.remove(pr)
                                for b in pr:
                                    g.blocks.pop(b, None)
                self._do(raw=raw)
                blocks = copy.deepcopy(self.p.workflow(like.id).blocks) if like is not None and \
                    self.p.workflow(like.id).blocks else []
                return self.add_graph_workflow(ses.filter or _("Flow"), blocks, sessions=[sid])
            if len(flt) == 1 and "" not in flt and not ses.filter:
                new_flt = next(iter(flt))
                mates = [x.name for x in self.p.sessions_of(w.id) if x.id != sid]
                default = ses.name.startswith(_("Session {n}").format(n="")) and ses.name.split()[-1].isdigit()
                name = None
                if default and mates and all(new_flt in x for x in mates):
                    k = len(mates) + 1
                    while f"{new_flt} {k}" in {x.name for x in self.p.sessions}:
                        k += 1
                    name = f"{new_flt} {k}"
                self._night_edit(sid, flt=new_flt, name=name)
            if w.sessions is not None:
                flow = ids(w)
                wids = {x.id for x in frames if ids(x) == flow}
                self._share_night(sid, wids)
        return self._view_of(w.id)

    def _share_night(self, sid, wids):
        """The night ``sid`` drawn in the stacks of these workflows (their session lists take it too)."""
        def raw(g):
            from ..graphcore.operations import _night
            ix = gm.Index(g)
            src = next((b for b in g.blocks.values() if b.kind == "session" and b.sid == sid), None)
            entry = next(n for n in g.nights if n["sid"] == sid)
            done = set()
            for wid in wids:
                f = self._flow(wid, g)
                if f is None:
                    continue
                if f.sessions is not None and sid not in f.sessions:
                    f.sessions = list(f.sessions) + [sid]
                rid = f.id if isinstance(f, gm.Row) else ix.row_of.get(f.block)
                root = ix.row[ix.root(rid)] if rid in ix.row else None
                if root is None or root.id in done or any(g.blocks[s].sid == sid for s, _c in root.nights):
                    continue
                done.add(root.id)
                files = {k: list(v) for k, v in src.files.items()} if src is not None else \
                    {k: list(v) for k, v in (entry.get("files") or {}).items() if v}
                last = root.nights[-1][1] if root.nights else None     # calibrated as the stack's nights are
                pair = _night(g, src.name if src is not None else entry.get("name", ""), files,
                              last is not None if root.nights else root.calib_node)
                for b in pair:
                    if b is not None:
                        g.blocks[b].sid = sid
                if pair[1] is not None and last is not None and g.calibrate_together:
                    g.blocks[pair[1]].off = g.blocks[last].off
                root.nights.append(pair)
        self._do(raw=raw)

    def add_parallel_flow(self):
        """A second flow of frames: its own empty Session; the stacks that took every session keep the ones they had."""
        with self._edit():
            mine = [s.id for s in self.p.sessions]
            every = {w.id for w in self.p.workflows if w.source is None and w.sessions is None}
            if every and not mine:
                mine = [self.add_filter_session("")]
                self._share_night(mine[0], every)

            def raw(g):
                for f in list(g.rows) + list(g.taps):
                    if f.wid in every:
                        f.all_nights = False
                        f.sessions = list(mine)
            if every:
                self._do(raw=raw)
            sid = self.add_filter_session("")
            q = self.add_graph_workflow(_("Flow"), [], sessions=[sid])
        return q

    def _refile_session(self, sid: int) -> None:
        """A session whose filter changed leaves the flow it was in and joins its filter's (``join_session``)."""
        frames = [w for w in self.p.workflows if w.source is None]
        w = next((x for x in frames if x.sessions is not None and sid in x.sessions), None) \
            or next((x for x in frames if x.sessions is None), None)
        if w is None:
            return
        listed = {x.id for x in frames if x.sessions is not None and sid in x.sessions}

        def raw(g):
            ix = gm.Index(g)
            for f in list(g.rows) + list(g.taps):
                if f.wid not in listed:
                    continue
                if f.sessions is not None:
                    f.sessions = [k for k in f.sessions if k != sid]
                rid = f.id if isinstance(f, gm.Row) else ix.row_of.get(f.block)
                root = ix.row[ix.root(rid)] if rid in ix.row else None
                gone = [pr for pr in (root.nights if root else []) if g.blocks[pr[0]].sid == sid]
                if root is not None and gone and len(gone) < len(root.nights):
                    for pr in gone:
                        root.nights.remove(pr)
                        for b in pr:
                            g.blocks.pop(b, None)
        with self._edit():
            if listed:
                self._do(raw=raw)
            self.join_session(self._view_of(w.id), sid)


#: the writers of today's model the mixin re-expresses on the graph, and those not ported yet (NotImplementedError)
PORTED = (
    "_snapshot", "_restore", "_sync_graphs", "_prune_breakpoints", "_follow_branch_names", "reload_sources",
    "insert_block", "remove_node", "set_cut", "set_node_method", "set_breakpoint", "set_param", "set_trunk_param",
    "apply_change", "add_variant", "keep_variant", "drop_variant", "rename", "_rename", "duplicate", "remove_path",
    "delete_workflow", "send_to_post", "set_image_file", "add_fusion", "remove_fusion", "set_fusion_input",
    "set_fusion_channel", "set_fusion_image", "set_fusion_weight", "clear_fusion_input", "set_align_reference",
    "set_align_on", "align_without_astrometry", "add_sho_rgb", "add_dual_x2", "add_mono_combination",
    "add_filters_combination", "add_path",
    "add_graph_workflow", "ensure_frames_workflow", "filter_workflow", "add_image_workflow", "image_name", "set_graph",
    "set_opts", "add_exit", "remove_session", "join_session", "add_parallel_flow", "_refile_session",
    # today's code, unchanged, on ported facades: new_session, delete_workflow
    "set_stack_mode", "_set_calibration_files", "remove_own_calibration", "rename_session", "set_session_filter",
    "add_filter_session", "add_session", "add_session_entries", "remove_session_files", "remove_session_entry",
    "use_from_session", "add_branch",
)
NOT_PORTED = ()
#: kept as today's: they read the compiled definition, or edit Post / the parts of the definition the graph absorbs
READERS_KEPT = ("graph", "gives_post", "feeds_fusion", "is_sent_branch", "synth_wanted", "removal_problem",
                "palette_reason", "name_problem", "throws_away", "cost_with", "cost_of_change", "scope_paths",
                "set_layer_side", "calibration_files", "add_calibration_files", "remove_calibration_files",
                "follow_session", "set_excluded", "set_calibration_excluded", "leave_out_calibration")
