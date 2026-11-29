"""The store of a v2 project: stage results addressed by a key, and the project a job's stage code sees.

A done stage result lives in ``store/<stage>/<key>/``. Its key hashes everything that decides
the result, and nothing else::

    key(wf, s) = sha1(canonical_json({"s": s, "v": key_label, "p": key_params(wf, s),
                                      "u": {d: key(wf, d) for d in deps_in_chain(wf, s)},
                                      "x": project_part(s)}))[:16]

``key_params`` are the values the workflow stored, with those its options imply and the excluded frames on top,
validated through the stage's Params (2, 2.0 and "2" hash the same; an invalid value is a ValueError naming the
setting). The rule on defaults:

- a field with an automatic rule (``AUTO_FIELDS``) is never dropped: a stored value equal to the static default
  overrides the automatic value, so it may be another result;
- a field without one is dropped at its static default: the effective value is the same;
- a field whose default changed (``KEY_BASELINE``: its previous default) is in the key with its effective value,
  stored or not, unless that value is the previous default: unset, it gets a new key (the new default's result);
  stored at the previous default, it keeps the key it always had. A setting removed from a stage (``RETIRED``) is
  ignored where a definition still stores it; one whose last value must stay in the keys (``KEY_CONSTANTS``) is
  added with that value, so the results computed with it keep their keys.

``key_label`` is the stage's label in its keys (core/stage.Stage.key_label, or what its ``frozen_key_label(values)``
makes of the definition's settings when it has one). It is FROZEN: it never changes, on any stage, for it would make
every project recompute. It is not the version of the stage's method: that one (``Stage.version``,
``KeyRules.algorithm_version``) is no part of any key. A result records the version it was computed with
(``algorithm_version`` in its manifest); a result of another version than the code's stays the block's result, said
"computed with an earlier version" (``earlier_version``), and the user decides whether to recompute it.

A result recomputed that way takes the earlier one's place under the same key. So each result has a ``stamp`` (made
once, when it is computed) and records the stamps of the results it read (``upstream`` in its manifest): a result made
from an upstream result recomputed since is to recompute (``Upstream``). Manifests written before the stamps count as
matching.

Hence a setting added to a stage later, whose static default keeps the previous behaviour and which has no automatic
rule at that default, never enters the key of a definition that leaves it at its default, stored or not: every key
computed before it existed stays the same (tests/test_stacking.py).

Automatic values are not in the key: they follow from the upstream results, which the upstream keys stand for.
Settings that never change a result (worker counts) are left out. The key is the same in every process (canonical
JSON, no set or hash order).

The project parts read the disk (each session's frame files, the reference image): ``InputScan`` caches them. A scan
stats every frame: keep it out of the client's interface thread.

Issue #43: a chain entry may be an instance of a stage for one session, "calibrate@2". Its results live in the
stage's folder (``store/calibrate/<key>``); its key is that of a project holding that session alone: the stage's name,
its settings (the session's own, "calibrate@2" in the definition, over the stage's), the session's frames. A job of an
instance reads its session's instances under the stages' names; a job after the sessions' join reads the join as
"inventory" and "calibrate", and a workflow that starts from an image reads the image as "stack" (workflow.PROVIDES).

``StoreProject`` lets the stage code, and v1's ``Pipeline._run_stage``, run one job: its own stage writes into
``<key>.tmp`` (the runner renames it on success), every ancestor reads its done key folder, and any other stage
resolves to ``store/_absent/<stage>``, which is never created (``Context.has`` is false there).
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from . import workflow as wfl
from .params import StageParams
from .project import Inputs, ProjectConfig, list_frames
from .project2 import KINDS, Project2, Workflow
from .workflow import COMBINE, Chains, base, session_of

#: the target's fields added after the first keys were made: left out of the astrometry's key while unset (#38)
LATER_TARGET_FIELDS = ("pixel_um",)

STORE = "store"
TMP = ".tmp"                 # store/<stage>/<key>.tmp/: a job in progress, never done
TRASH = "_trash"             # done folders replaced by a re-run
ABSENT = "_absent"           # where the stages a chain does not have resolve; never created
KEY_LEN = 16
_KEY = re.compile(r"^[0-9a-f]{16}$")



def canonical_json(obj: Any) -> str:
    """The one JSON text of a value that gets hashed: sorted keys, no spaces, ASCII."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def mtime_key(mtime_ns: int) -> int:
    """A file's mtime as a key holds it: in seconds, rounded UP to an even second. exFAT keeps modification times to
    2 s and rounds a copied file's time up to the next even second, so a copy from NTFS to an exFAT disk gets a
    different time; rounded up to the even second, both give the same. A time already on an even second (every file
    written on exFAT) keeps its value, so the keys already computed there do not move."""
    return -(-mtime_ns // 2_000_000_000) * 2


def file_id(path: str | Path) -> list:
    """What stands for a file in a key: [name, size, mtime in seconds rounded up to even (``mtime_key``)], or
    [name, None, None] when it does not exist. The folder is left out, so a copy elsewhere (on NTFS or exFAT) that
    keeps the date keeps the key."""
    p = Path(path)
    name = os.path.normcase(p.name)
    try:
        st = p.stat()
    except OSError:
        return [name, None, None]
    return [name, st.st_size, mtime_key(st.st_mtime_ns)]


#: an image source's content sample: this many pieces of PIECE bytes, spread over the file
PIECES, PIECE = 16, 4096


def content_sample(path: str | Path) -> str | None:
    """A short hash of pieces of a file spread over it (GUI exploration 7.7): two images of the same name, size and
    date in two folders (a batch export writes them in the same second) differ in it, a copy elsewhere keeps it.
    Reads 64 KB at most; None when the file cannot be read."""
    try:
        with open(path, "rb") as f:
            size = os.fstat(f.fileno()).st_size
            h = hashlib.sha1()
            for i in range(PIECES):
                f.seek(max(0, (size - PIECE) * i // max(PIECES - 1, 1)))
                h.update(f.read(PIECE))
    except OSError:
        return None
    return h.hexdigest()[:16]


def _absolute(project: Project2, path: str | Path) -> str:
    """A path of the definition, absolute (relative to the project) and normalised, with '/'."""
    return Path(os.path.abspath(project.abspath(path))).as_posix()


# ---------------------------------------------------------------------------------------------- rules

class KeyRules:
    """What the key needs to know of the stages: their graph (``Chains``), the fields an ``auto()`` can set, the
    fields that never change a result (left out of the key; a job still gets them), the values workflow options imply,
    and the tables of changed defaults, removed settings and key constants.
    ``auto_fields`` None counts every field as automatic: nothing is ever dropped (the safe side)."""

    def __init__(self, chains: Chains, auto_fields: Mapping[str, Iterable[str]] | None = None,
                 non_key: Mapping[str, Iterable[str]] | None = None,
                 implied: Callable[[dict[str, Any], str], dict[str, Any]] = wfl.implied,
                 baseline: Mapping[str, Mapping[str, Any]] | None = None,
                 retired: Mapping[str, Iterable[str]] | None = None,
                 constants: Mapping[str, Mapping[str, Any]] | None = None):
        self.chains = chains
        self._auto = None if auto_fields is None else {s: frozenset(f) for s, f in auto_fields.items()}
        self._baseline = {s: dict(d) for s, d in (baseline or {}).items()}
        self._retired = {s: frozenset(f) for s, f in (retired or {}).items()}
        self._constants = {s: dict(d) for s, d in (constants or {}).items()}
        self._non_key = {s: frozenset(f) for s, f in (non_key or {}).items()}
        self.implied = implied
        self._defaults: dict[str, dict[str, Any]] = {}

    def params(self, stage: str) -> type[StageParams]:
        return self.chains.stages[wfl.base(stage)].Params     # a graph's later node ("denoise~2"): its stage's

    def key_label(self, stage: str, values: Mapping[str, Any] | None = None, mono_lights: int | None = None) -> str:
        """The stage's label in a key, FROZEN (core/stage.Stage.key_label: never change one, it would make every
        project recompute): its ``key_label``; with the definition's validated ``values``, the stage's
        ``frozen_key_label(values)`` when it has one (the stack's Classic part); for a monochrome workflow of
        ``mono_lights`` light frames, its ``frozen_mono_key_label(values, mono_lights)`` when it has one (the Denoise
        network of few frames, issue #45). The version of the stage's method is no part of it."""
        st = self.chains.stages[wfl.base(stage)]
        mv = getattr(st, "frozen_mono_key_label", None)
        if mono_lights is not None and callable(mv) and values is not None:
            return str(mv(dict(values), mono_lights))
        kv = getattr(st, "frozen_key_label", None)
        return str(kv(dict(values)) if callable(kv) and values is not None else getattr(st, "key_label", "1"))

    def algorithm_version(self, stage: str, values: Mapping[str, Any] | None = None,
                          mono_lights: int | None = None) -> str:
        """The version of the method the stage computes with today, for these settings: its ``version``, or its
        ``algorithm_version(values)`` / ``mono_algorithm_version(values, mono_lights)`` when it has one (a part of the
        stage revised on its own). Recorded in the results; in no key."""
        st = self.chains.stages[wfl.base(stage)]
        mv = getattr(st, "mono_algorithm_version", None)
        if mono_lights is not None and callable(mv) and values is not None:
            return str(mv(dict(values), mono_lights))
        kv = getattr(st, "algorithm_version", None)
        return str(kv(dict(values)) if callable(kv) and values is not None else st.version)

    def auto_fields(self, stage: str) -> frozenset[str]:
        """The fields an ``auto()`` can set (stages/v2.AUTO_FIELDS); without that table, every field (the safe
        side)."""
        if self._auto is None:
            return frozenset(self.params(stage).model_fields)
        return self._auto.get(wfl.base(stage), frozenset())

    def baseline(self, stage: str) -> dict[str, Any]:
        """{field: its previous default} of the fields whose default changed (stages/v2.KEY_BASELINE): the key holds
        their effective value, stored or not, unless it is that previous default."""
        return self._baseline.get(wfl.base(stage), {})

    def retired(self, stage: str) -> frozenset[str]:
        """The settings removed from the stage (stages/v2.RETIRED): a stored one is ignored."""
        return self._retired.get(wfl.base(stage), frozenset())

    def constants(self, stage: str) -> dict[str, Any]:
        """{field: value} of the removed settings whose last value stays in every key (stages/v2.KEY_CONSTANTS)."""
        return self._constants.get(wfl.base(stage), {})

    def non_key(self, stage: str) -> frozenset[str]:
        return self._non_key.get(wfl.base(stage), frozenset())

    def defaults(self, stage: str) -> dict[str, Any]:
        """The static defaults of a stage, in their JSON form."""
        if stage not in self._defaults:
            self._defaults[stage] = self.params(stage)().model_dump(mode="json")
        return self._defaults[stage]

    def injects_exclude(self, stage: str) -> bool:
        """Whether the definition's excluded frames reach this stage (``stack.exclude``)."""
        return stage == "stack" and "exclude" in self.params(stage).model_fields


_RULES: list[KeyRules] = []


def key_rules() -> KeyRules:
    """The rules of the v2 stages: ``workflow.chains()`` with the tables of stages/v2.py."""
    if not _RULES:
        from ..stages import v2
        _RULES.append(KeyRules(wfl.chains(), v2.AUTO_FIELDS, v2.NON_KEY, baseline=v2.KEY_BASELINE,
                               retired=v2.RETIRED, constants=v2.KEY_CONSTANTS))
    return _RULES[0]


# ---------------------------------------------------------------------------------------------- disk parts

def _useful_area(path: Path) -> list | None:
    """The useful area of a FITS frame as a key holds it; None for any other file, or a header that cannot be read."""
    from ..io.frames import fits_header, frame_kind, useful_area
    if frame_kind(path) != "fits":
        return None
    try:
        area = useful_area(fits_header(path))
    except Exception:  # noqa: BLE001 - a frame that cannot be read is said by the inventory, not by a key
        return None
    return list(area) if area is not None else None


class InputScan:
    """The parts of the keys that read the disk, cached: each session's frame files (by its folder and file lists)
    and file ids (the reference image). Call ``forget`` when files may have changed."""

    def __init__(self) -> None:
        self._sessions: dict[tuple, dict[str, list[tuple[Path, int]]]] = {}
        self._files: dict[str, list] = {}
        self._abs: dict[tuple[str, str], str] = {}
        self._repeats: dict[tuple, dict] = {}
        self._frames: dict[tuple, list[list]] = {}     # frames(): the estimates of a large project ask it thousands
                                                        # of times (GUI exploration 4: 9 to 40 s at its opening)

    def forget(self) -> None:
        self._sessions.clear()
        self._files.clear()
        self._abs.clear()
        self._frames.clear()
        self._repeats.clear()

    def _entries(self, project: Project2, session: Any) -> tuple:
        """A session's folder and file lists, absolute: what its frames are found from."""
        root = str(getattr(project, "root", ""))
        out = []
        for k in KINDS:
            row = []
            for f in getattr(session, k):
                a = self._abs.get((root, f))
                if a is None:
                    a = self._abs[(root, f)] = _absolute(project, f)
                row.append(a)
            out.append(tuple(row))
        return tuple(out)

    def session_frames(self, project: Project2, session: Any) -> dict[str, list[tuple[Path, int]]]:
        """{kind: [(file, size)]} of one session, as list_frames finds them."""
        entries = self._entries(project, session)
        got = self._sessions.get(entries)
        if got is None:
            got = {}
            for kind, paths in zip(KINDS, entries):
                files = []
                for f in list_frames(list(paths)):
                    try:
                        files.append((f, f.stat().st_size))
                    except OSError:              # gone since the listing
                        pass
                got[kind] = files
            self._sessions[entries] = got
        return got

    def repeats(self, project: Project2, sessions: list) -> dict:
        """{(session id, file): (first session id, first file)} of the light files of ``sessions`` that are the same
        shot as an earlier file of the list (core/shots): the same path, or a copy with the same name, size and
        capture date of its header. Cached with the sessions' file lists."""
        from .shots import repeated
        memo = tuple((s.id, self._entries(project, s)[0]) for s in sessions)
        got = self._repeats.get(memo)
        if got is None:
            got = self._repeats[memo] = repeated([(s.id, self.session_frames(project, s)["lights"])
                                                  for s in sessions])
        return got

    def frames(self, project: Project2, sid: int | None = None, sessions: list | None = None,
               after: list | None = None) -> list[list]:
        """inventory's project part: [kind, file name, size] of each frame of the union of the sessions (``sid``: of
        that session only), per kind, in the order the inventory reads them (list_frames: by full path). Names and
        sizes, so copied raws keep the key; ordered, because the half-stack blocks follow the order.

        A frame of a session after the project's first carries that session's id (issue #56): capture programs
        number every night's frames alike ("Light_001.fits", the same size, even the same dates on a camera whose
        clock was reset), so that two nights' frames would be taken for the same ones. The first session's frames
        carry none: a project of one session, and the first night of several, keep their keys.

        A light that is the same shot as an earlier file (``repeats``; of ``after``, sessions that come before these
        ones and are not listed, then of these) is left out: it is stacked once, with the first session.

        The list is cached (until ``forget``) and shared: read it, never change it."""
        first = min((s.id for s in project.sessions), default=None)
        sessions = (sessions if sessions is not None else project.sessions) if sid is None else [project.session(sid)]
        after = list(after or [])
        memo = (first, tuple((s.id, self._entries(project, s)) for s in sessions),
                tuple((s.id, self._entries(project, s)[0]) for s in after))
        got = self._frames.get(memo)
        if got is None:
            got = self._frames[memo] = self._list_frames(project, sessions, first, after)
        return got

    def _list_frames(self, project: Project2, sessions: list, first: int | None, after: list = ()) -> list[list]:
        out: list[list] = []
        rep = self.repeats(project, [*after, *sessions])
        for kind in KINDS:
            sizes: dict[Path, int] = {}
            tag: dict[Path, int | None] = {}
            for s in sessions:
                for f, n in self.session_frames(project, s)[kind]:
                    if kind == "lights" and (s.id, f) in rep:      # the same shot as an earlier file: stacked once
                        continue
                    sizes.setdefault(f, n)
                    tag.setdefault(f, None if s.id == first else s.id)
            out += [[kind, f.name, sizes[f]] + ([tag[f]] if tag[f] is not None else []) for f in sorted(sizes)]
        return out

    def useful_areas(self, project: Project2, sessions: list) -> list[list]:
        """The FITS useful areas (io/frames.useful_area) the sessions' lights are read through, from the header of each
        session's first frame: [[session id, area]], empty for frames that have none (every frame of a camera raw file
        or of a FITS file without such a section, which then keeps its key). Results computed when the area was not
        read (full-size masters and calibrated frames) are not the same results."""
        out = []
        for s in sessions:
            lights = self.session_frames(project, s)["lights"]
            if not lights:
                continue
            k = "area:" + str(lights[0][0])
            if k not in self._files:
                self._files[k] = _useful_area(lights[0][0])
            if self._files[k] is not None:
                out.append([s.id, self._files[k]])
        return out

    def excluded_paths(self, project: Project2) -> list[str]:
        """The files of the excluded (session, name) pairs, written as the inventory writes them (``stack.exclude``)."""
        out: set[str] = set()
        for sid, name in project.excluded:
            frames = self.session_frames(project, project.session(sid))["lights"]
            out.update(str(f) for f, _ in frames if f.name == name)
        return sorted(out)

    def file_id(self, path: str) -> list:
        if path not in self._files:
            self._files[path] = file_id(path)
        return self._files[path]

    def image_id(self, path: str) -> list:
        """An image source's id: its ``file_id`` and its ``content_sample`` (GUI exploration 7.7)."""
        k = "image:" + path
        if k not in self._files:
            fid = self.file_id(path)
            self._files[k] = fid + [content_sample(path) if fid[1] is not None else None]
        return self._files[k]


# ---------------------------------------------------------------------------------------------- keys

class Keys:
    """The stage keys of one state of a project definition. Build a new one after an edit (it is cheap; pass the
    same ``InputScan`` to keep the disk parts). A workflow is given by id or as a Workflow object."""

    def __init__(self, project: Project2, rules: KeyRules | None = None, scan: InputScan | None = None):
        self.project = project
        self.rules = rules or key_rules()
        self.scan = scan if scan is not None else InputScan()
        self._pinned: dict[int, Workflow] = {}       # memos are per Workflow object: a what-if copy keeps its own
        self._chains: dict[int, list[str]] = {}
        self._keys: dict[tuple[int, str], str] = {}

    def _wf(self, wf: int | Workflow) -> Workflow:
        w = self.project.workflow(wf)
        self._pinned[id(w)] = w
        return w

    # ------------------------------------------------------------------ chains
    def chain(self, wf: int | Workflow) -> list[str]:
        """The stages of a workflow, in order."""
        w = self._wf(wf)
        if id(w) not in self._chains and getattr(w, "blocks", None) is not None:      # a graph (issue #47)
            self._chains[id(w)] = self.rules.chains.sequence(wfl.sequence_chain(
                w.blocks, wfl.source_of(w), reference=bool(self.project.reference_image),
                sessions=self.project.separate_sessions(w), combine=wfl.combine_stage(w), catalogs=self.project.catalogs_wanted(w)))
        if id(w) not in self._chains:
            from .project2 import is_fusion, is_image, is_stretched
            src = getattr(w, "source", None)
            self._chains[id(w)] = self.rules.chains.chain(
                w.options, w.end, reference=bool(self.project.reference_image),
                sessions=self.project.separate_sessions(w), image=is_image(w) if src else False,
                mono=self.project.is_mono(w) if src is None else False,
                fusion=wfl.combine_stage(w) if src and is_fusion(w) else "",
                stretched=is_stretched(w) if src else False)
        return self._chains[id(w)]

    def deps(self, wf: int | Workflow, stage: str) -> tuple[str, ...]:
        """What a stage reads in the workflow's chain (deps_in_chain: optional and extra ones only when present)."""
        return self.rules.chains.deps_in_chain(self.chain(wf), stage)

    def ancestors(self, wf: int | Workflow, stage: str) -> list[str]:
        """Every stage the stage reads, directly or not, in the workflow's chain."""
        return self.rules.chains.ancestors(self.chain(wf), stage)

    # ------------------------------------------------------------------ the key
    def _given(self, w: Workflow, stage: str, exclude: list[str] | None) -> dict[str, Any]:
        """The values a stage gets over the automatic ones: stored < implied < injected (later wins). The excluded
        frames come from the definition only; a setting the stage no longer has (``retired``) is ignored. An
        instance gets the stage's stored values, then its own (issue #43: "calibrate@2" in the definition)."""
        b = base(stage)
        gone = self.rules.retired(b)
        stored = {**w.stored(b), **(w.stored(stage) if stage != b else {})}
        if "~" in stage:                                 # a later node of a graph's block: its own settings only
            stored = w.stored(stage)
        imp = wfl.node_implied(w.blocks, stage, wfl.source_of(w)) if getattr(w, "blocks", None) is not None \
            else self.rules.implied(w.options, b)
        v = {**{k: x for k, x in stored.items() if k not in gone}, **imp}
        if self.rules.injects_exclude(stage):
            v.pop("exclude", None)
            if exclude:
                v["exclude"] = exclude
        return v

    def _validated(self, w: Workflow, stage: str, values: dict[str, Any]) -> dict[str, Any]:
        stage = base(stage)
        try:
            return self.rules.params(stage)(**values).model_dump(mode="json")
        except ValidationError as e:
            what = "; ".join(f"{stage}.{'.'.join(str(x) for x in er['loc'])}: {er['msg']}" for er in e.errors())
            raise ValueError(f"workflow {w.name!r}: invalid setting {what}") from None

    def key_params(self, wf: int | Workflow, stage: str) -> dict[str, Any]:
        """The parameter part of a stage's key."""
        return self._key_values(self._wf(wf), stage)[0]

    def _key_values(self, w: Workflow, stage: str) -> tuple[dict[str, Any], dict[str, Any]]:
        """(the parameter part of the key, every validated value of the stage, defaults included)."""
        r = self.rules
        b = base(stage)
        pairs = sorted(self.project.excluded) if r.injects_exclude(b) else []
        v = self._given(w, stage, [name for _, name in pairs])       # validated as names, keyed as pairs
        v = {k: x for k, x in v.items() if k not in r.non_key(b)}
        m = self._validated(w, stage, v)
        p = {k: m[k] for k in v}
        auto, default = r.auto_fields(b), r.defaults(b)
        p = {k: x for k, x in p.items() if k in auto or x != default.get(k)}
        for k, before in r.baseline(b).items():      # a changed default: the effective value against the previous
            if k in m:
                if m[k] != before:
                    p[k] = m[k]
                else:
                    p.pop(k, None)
        p.update(r.constants(b))
        if "exclude" in p and pairs:
            p["exclude"] = [list(t) for t in pairs]    # (session, name): the same after the raws move
        return p, m


    def project_part(self, stage: str, w: Workflow | None = None) -> Any:
        """The project's part of a stage's key: the frame list for inventory, the target for astrometry, the image's
        file id for reference; None for the others."""
        p = self.project
        if base(stage) == "inventory":
            sid = session_of(stage)
            own = w is not None and bool(w.calibration)        # its Calibration placed in parallel: its own files
            if own and sid is not None:
                sessions = [p.own_session(w, int(sid))]
                frames = self.scan.frames(p, None, sessions)
            elif own:
                sessions = [p.own_session(w, s.id) for s in p.sessions_of(w)]
                frames = self.scan.frames(p, None, sessions)
            elif sid is None and w is not None and w.sessions is not None:     # a filter's workflow: its sessions'
                frames, sessions = self.scan.frames(p, None, p.sessions_of(w)), p.sessions_of(w)
            else:
                # a session calibrated on its own stacks no shot an earlier session of its workflow has
                before = []
                if sid is not None and w is not None and int(sid) in p.separate_sessions(w):
                    for o in p.sessions_of(w):
                        if o.id == int(sid):
                            break
                        before.append(o)
                frames = self.scan.frames(p, int(sid) if sid is not None else None, None, before)
                sessions = p.sessions if sid is None else [p.session(int(sid))]
            # frames whose header gives a useful area only: the key of every other project stays what it was
            areas = self.scan.useful_areas(p, sessions)
            return {"frames": frames, "useful_areas": areas} if areas else frames
        if stage == "astrometry":
            # a field added later (pixel_um, issue #38) counts only when it is set: the keys of the projects made
            # before it stay as they were
            return {k: float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else x
                    for k, x in asdict(p.target).items() if not (k in LATER_TARGET_FIELDS and x is None)}
        if stage == "reference":
            return self.scan.file_id(_absolute(p, p.reference_image)) if p.reference_image else None
        return None

    def source_part(self, w: Workflow, stage: str) -> Any:
        """The source of a workflow that does not start from frames, for its first stage's key: an image file's id
        (name, size, date, a sample of its content; stretched or not); a fusion's palette and its inputs' keys (each
        input workflow's Output and Astrometry: a change in a channel's workflow makes the fusion Outdated)."""
        src = getattr(w, "source", None)
        if stage == "image" and src:
            # 7.7: with a sample of its content, so that two images alike by name, size and date differ
            path = _absolute(self.project, src["path"]) if src["path"] else ""
            fid = self.scan.image_id(path) if path else ["", None, None]
            # review 4.1: a FITS stored bottom up, read upside down before, is read top row first (no other key moves)
            from ..stages.image import bottom_up
            fid = fid + ["rows-up-1"] if path and bottom_up(path) else fid
            if src.get("stretched"):
                return fid + ["stretched"]
            # issue #174: a stretch the header lists exactly is undone by the run (the key says so: the result is not the
            # file's values as they are); an estimated undo is asked for; no other key moves
            from ..stages.unstretch import colour_line, header_exact
            # the header says the colours were calibrated: the Output does not balance them again (the key says so)
            fid = fid + ["colour-calibrated"] if path and colour_line(path) else fid
            if src.get("unstretch") == "estimated":
                return fid + ["unstretch-estimated"]
            return fid + ["unstretch-header"] if path and header_exact(path) else fid
        if base(stage) in COMBINE and src:
            # each port's channel and the keys of what it reads: the workflow's Output or its starless image (its
            # Stars/background), and its plate solution; a change in a channel's workflow makes the combination Outdated
            from ..stages import recipes
            spec = recipes.recipe_of(src["fusion"])
            part = {"inputs": [
                {"role": i["role"], "channel": i.get("channel", recipes.default_channel(spec, i["role"])),
                 "out": self._input_key(i["pid"], _read(i)),
                 "wcs": self._input_key(*self._plate(i["pid"]).get("astrometry", (i["pid"], "")))} | ({"image": i["image"]} if _read(i) != "render_simple"
                                                                    else {})
                for i in src["fusion"]["inputs"]]}
            if base(stage) == recipes.RECIPE_STAGE:
                # the recipe copied into the project (what of it decides the image); the four types' frozen recipes
                # run on their own stages, keyed as they always were
                part["recipe"] = recipes.computational(spec)
            return part
        if stage == "align_on":
            # the keys of what it reads on the reference's side (its image); the reference's id is not part of it
            pid = self.reference_of(w)
            st = self.read_stage(pid) if pid is not None else None
            return {"reference": self._input_key(pid, st) if st else None,
                    "solution": {d: self._input_key(q, x) for d, (q, x) in self.solution(w).items()}}
        return None

    def reference_of(self, wf: int | Workflow) -> int | None:
        """The workflow an Align on block of this workflow aligns it on (None: no such block, or not wired)."""
        w = self._wf(wf)
        n = next((x for x in getattr(w, "blocks", None) or [] if x["block"] == "align_on" and not x.get("off")), None)
        return n.get("reference") if n is not None else None

    def read_stage(self, wf: int | Workflow) -> str | None:
        """The stage of a workflow whose image the blocks after its Stacking (or Image) read, and so what an Align on
        block takes as the reference's image: its own Align on, else its Stacking or its Image; None for a workflow
        with no image of that kind (a combination)."""
        ch = self.chain(wf)
        return next((s for s in ("align_on", "stack", "image") if s in ch), None)

    def grid(self, wf: int | Workflow, _seen: tuple = ()) -> Any:
        """The pixel grid of a workflow's image, as a value that is equal for two workflows exactly when their images
        are on the same grid: that of its reference when it has an active Align on; else the Registration it stacks
        from with the stack's scale and zone, the Image block's file, or the combination it starts from. Two variants
        that share a Registration share a grid."""
        w = self._wf(wf)
        ch = self.chain(w)
        if "align_on" in ch:
            ref = self.reference_of(w)
            return ["unwired", w.id] if ref is None or ref in _seen else self.grid(ref, (*_seen, w.id))
        if "image" in ch:
            # an image file with a plate solution: its grid on the sky, after its Crop (images already on one frame
            # are combined as they are, stages/image.same_sky_grid); else the file is its own grid
            from ..stages.image import sky_grid
            return sky_grid(self._image_file(w), self.key_params(w, "image").get("zone")) or \
                ["image", self._input_key(w, "image")]
        if "register" in ch and "stack" in ch:
            p = self.key_params(w, "stack")
            return ["frames", self.key(w, "register"), p.get("scale"), p.get("zone")]
        return ["workflow", w.id]

    def _image_file(self, w: Workflow) -> str:
        """The file of the Image block a workflow starts from (absolute), "" for any other workflow."""
        src = getattr(w, "source", None)
        return _absolute(self.project, src["path"]) if isinstance(src, dict) and src.get("path") else ""

    def _plate_file(self, wf: int | Workflow, _seen: tuple = ()) -> str:
        """The file whose header holds the plate solution of a workflow's grid: its Image block's file, or, when its
        image is aligned on another, that workflow's (the grid is the reference's); "" for a stack."""
        w = self._wf(wf)
        if "align_on" in self.chain(w):
            ref = self.reference_of(w)
            return self._plate_file(ref, (*_seen, w.id)) if ref is not None and ref not in _seen else ""
        return self._image_plate(w)

    def _image_plate(self, w: Workflow) -> str:
        """The file holding the plate solution of a workflow's own image: the file's solution in the image's pixels
        (top row first, after its Crop) beside the Image's result (stages/image.FILE_WCS); its Image block's file
        without a project folder."""
        f = self._image_file(w)
        if f and "image" in self.chain(w) and self.project.root is not None:
            from ..stages.image import FILE_WCS
            return str(Store(self.project.root).dir("image", self.key(w, "image")) / FILE_WCS)
        return f

    def solution(self, wf: int | Workflow) -> dict[str, tuple[int, str]]:
        """{stage of the Astrometry block: (workflow, stage)} of the plate solution an Align on block outputs with the
        aligned image: the reference workflow's, when the wire leaves from its Astrometry (or a block after it); {} when
        it brings none (#165)."""
        w = self._wf(wf)
        if any(base(x) in COMBINE for x in self.chain(w)) and getattr(w, "source", None):
            # a combination is on its inputs' grid: the plate solution of the first input that has one (the reference
            # row's: its own Astrometry, or the one its Align on takes from the reference)
            return next((s for i in w.source["fusion"]["inputs"] if (s := self._plate(i["pid"]))), {})
        ref = self.project.plate_reference(w)
        if ref is None or "align_on" not in self.chain(w):
            return {}
        return {d: (ref, d) for d in wfl.ASTROMETRY_STAGES if d in self.chain(ref)}

    def _plate(self, wf: int | Workflow) -> dict[str, tuple[int, str]]:
        """{stage of the Astrometry block: (workflow, stage)} of the plate solution of a workflow's image: its own
        Astrometry's, else the one its Align on or its combination outputs; {} when it has none."""
        w = self._wf(wf)
        own = {d: (w.id, d) for d in wfl.ASTROMETRY_STAGES if d in self.chain(w)}
        return own or self.solution(w)

    def cross_inputs(self, wf: int | Workflow, stage: str) -> list[tuple[int, str]]:
        """(workflow id, stage) of what a stage reads in other workflows: a combination's inputs (each port's image,
        its Output or its Stars/background's starless image, and its Astrometry when it has one), an Align on block's
        reference (the image its workflow's later blocks read)."""
        w = self._wf(wf)
        out: list[tuple[int, str]] = []
        if base(stage) in COMBINE:
            for i in w.source["fusion"]["inputs"]:
                for st in (_read(i), "astrometry"):
                    if st in self.chain(i["pid"]) and (i["pid"], st) not in out:
                        out.append((i["pid"], st))
            out += [x for x in self.solution(w).values() if x not in out]
        elif base(stage) == "align_on":
            pid = self.reference_of(w)
            st = self.read_stage(pid) if pid is not None else None
            if st:
                out.append((pid, st))
            out += [x for x in self.solution(w).values() if x not in out]
        return out

    def wiring_problem(self, wf: int | Workflow, stage: str) -> str:
        """Why a stage that reads other workflows cannot run yet ("" when it can): the combination's empty ports, or its
        inputs not on one grid; an Align on block's reference not wired. The graph greys the block with this reason; the
        runner leaves the block and what follows out."""
        w = self._wf(wf)
        if base(stage) in COMBINE:
            from ..stages.combine import PORT_NAMES, TO_WIRE, grid_problem
            from ..stages.recipes import recipe_of, roles
            f = w.source["fusion"]
            ports = roles(recipe_of(f))
            empty = [PORT_NAMES.get(r, r) for r in ports if r not in {i["role"] for i in f["inputs"]}]
            if empty:
                return TO_WIRE.format(names=", ".join(empty))
            return grid_problem([{"role": i["role"], "grid": self.grid(i["pid"])} for i in f["inputs"]], ports)
        if base(stage) == "align_on" and self.reference_of(w) is None:
            from ..stages.align_on import NO_REFERENCE
            return NO_REFERENCE
        ch = self.chain(w)
        c = next((x for x in ch if base(x) in COMBINE), None)
        if c is not None and stage in ch and ch.index(stage) > ch.index(c):
            # a block that reads the plate solution after a combination: it needs the one the combination outputs
            need = self.rules.chains.stages[base(stage)].deps
            if base(stage) in wfl.INSTEAD and any(d in wfl.INSTEAD[base(stage)] and d not in ch for d in need):
                need = (*need, "astrometry")           # the stars of a combination: redrawn with its plate solution
            lack = [d for d in need if d in wfl.ASTROMETRY_STAGES
                    and d not in self.rules.chains.optional.get(base(stage), ()) and d not in self.solution(w)]
            if lack:
                from ..stages.combine import NO_PLATE_SOLUTION
                return NO_PLATE_SOLUTION
        if "align_on" in ch and stage in ch and base(stage) != "align_on" and ch.index(stage) > ch.index("align_on"):
            # a block that reads the plate solution and has no Astrometry before it: it needs the one Align on outputs
            lack = [d for d in self.rules.chains.stages[base(stage)].deps if d in wfl.ASTROMETRY_STAGES and d not in ch
                    and d not in self.rules.chains.optional.get(base(stage), ()) and d not in self.solution(w)]
            if lack:
                from ..stages.align_on import NO_PLATE_REFERENCE, NO_REFERENCE
                return NO_REFERENCE if self.reference_of(w) is None else NO_PLATE_REFERENCE
        return ""

    def _input_key(self, pid: int, stage: str) -> str | None:
        """The key of a stage of another workflow (a combination's input), None when its chain has none."""
        try:
            return self.key(pid, stage) if stage in self.chain(pid) else None
        except (KeyError, ValueError):
            return None

    def bands(self, wf: int | Workflow) -> dict[str, list[float]]:
        """{port: [pivot, RMS width] nm, + 1 when the file's header also calibrates its flux} of a combination's inputs
        whose Image block's file gives its filter's width in its header (stages/combine.file_band; an HST file's PHOTPLAM
        and PHOTBW): the H-beta share reads them."""
        from ..stages.combine import file_band
        w = self._wf(wf)
        out = {}
        for i in (((getattr(w, "source", None) or {}).get("fusion") or {}).get("inputs") or []):
            try:
                f = self._image_file(self._wf(i["pid"])) if "image" in self.chain(i["pid"]) else ""
            except (KeyError, ValueError):
                f = ""
            b = file_band(f) if f else None
            if b:
                # a third value, 1: the file's header calibrates its flux (F_nu), the units of the H-beta share's formula
                out[i["role"]] = [*b, 1.0] if self.flux_of(i["pid"]) else b
        return out

    def full_scale(self, pid: int) -> float:
        """The sensor's full scale above its dark level (ADU, from the Calibration's result) of a workflow's image: the
        unit of its pixel values, which a combination's linear match needs to read Siril's bounds as fractions of it
        (stages/combine.py). An image file's: what its Image block measured. 1 for a workflow with neither."""
        if "image" in self.chain(pid) and self.project.root is not None:
            # an image file: the full scale its Image block wrote (stages/image.py: 65535 for values brought from
            # 0-1, else its brightest value); 1 for a result written before it
            try:
                return max(float(self._image_meta(pid).get("full_scale", 1.0)), 1e-12)
            except (ValueError, TypeError):
                return 1.0
        st = next((s for s in self.chain(pid) if base(s) == "calibrate"), None)
        k = self._input_key(pid, st) if st else None
        if k and self.project.root is not None:
            try:
                info = json.loads((Store(self.project.root).dir(st, k) / "cache.json").read_text(encoding="utf-8"))
                return max(float(info["white_level"]) - float(info.get("dark_level") or 0.0), 1.0)
            except (OSError, KeyError, ValueError, TypeError):
                pass
        return 1.0

    def _image_meta(self, pid: int) -> dict:
        """What a workflow's Image block wrote of its image (drz_meta.json), {} for a workflow without one or before
        its result."""
        if "image" not in self.chain(pid) or self.project.root is None:
            return {}
        k = self._input_key(pid, "image")
        try:
            return json.loads((Store(self.project.root).dir("image", k) / "drz_meta.json").read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return {}

    def flux_of(self, pid: int) -> dict | None:
        """The flux calibration of a workflow's image file, from its header (stages/image.flux_calibration), which a
        combination puts its filters in one flux system by; None for a workflow without one."""
        f = self._image_meta(pid).get("flux")
        return f if isinstance(f, dict) and float(f.get("to_fnu") or 0) > 0 else None

    def key_parts(self, wf: int | Workflow, stage: str) -> dict[str, Any]:
        """What a stage's key hashes (the manifest keeps it as ``key_parts``)."""
        w = self._wf(wf)
        p, m = self._key_values(w, stage)
        b = base(stage)
        x = self.source_part(w, stage) if b in ("image", "align_on") or b in COMBINE else self.project_part(stage, w)
        sid = session_of(stage)
        # an instance reads its session's instances under the stages' names: keyed so, as in a one-session project
        u = {(base(d) if sid is not None and session_of(d) == sid else d): self.key(w, d) for d in self.deps(w, stage)}
        # a block placed twice ("gradient~2") is keyed by its stage, not by its number: the same computation has the
        # same key whatever the graph numbered it (GUI exploration 2). Only "~" names change: no other key moves.
        u = {(k.split("~", 1)[0] if "~" in k and k.split("~", 1)[0] not in u else k): x for k, x in u.items()}
        lights = self.mono_lights(w) if hasattr(self.rules.chains.stages[b], "frozen_mono_key_label") else None
        return {"s": b, "v": self.rules.key_label(b, m, lights), "p": p, "u": u, "x": x}

    def algorithm_version(self, wf: int | Workflow, stage: str) -> str:
        """The version of the method this stage of the workflow is computed with today (``KeyRules.algorithm_version``
        for its settings): what a result records, and what an earlier result is compared with."""
        w = self._wf(wf)
        b = base(stage)
        _p, m = self._key_values(w, stage)
        lights = self.mono_lights(w) if hasattr(self.rules.chains.stages[b], "mono_algorithm_version") else None
        return self.rules.algorithm_version(b, m, lights)

    def inputs(self, wf: int | Workflow, stage: str) -> dict[str, tuple[int, str]]:
        """{name: (workflow id, stage)} of the results a job of this stage reads: its own chain's (named by their
        stage) and the other workflows' (a combination's inputs, an Align on's reference: "stage#workflow id")."""
        w = self._wf(wf)
        out = {d: (w.id, d) for d in self.deps(w, stage)}
        out.update({f"{st}#{pid}": (pid, st) for pid, st in self.cross_inputs(w, stage)})
        return out

    def mono_lights(self, wf: int | Workflow) -> int | None:
        """The light frames a monochrome workflow stacks, its frame limit applied; None for any other workflow. What a
        key can know before the run: the frames the stack's selection will set aside are not counted."""
        w = self._wf(wf)
        if getattr(w, "source", None) is not None or not self.project.is_mono(w):
            return None
        n = sum(f[0] == "lights" for f in self.scan.frames(self.project, None, self.project.sessions_of(w)))
        limit = self._key_values(w, "inventory")[1].get("max_lights", 0) if "inventory" in self.chain(w) else 0
        return min(n, limit) if limit else n

    def key(self, wf: int | Workflow, stage: str) -> str:
        """The key of a stage in a workflow (ValueError when the stage is not in its chain)."""
        w = self._wf(wf)
        k = self._keys.get((id(w), stage))
        if k is None:
            k = hashlib.sha1(canonical_json(self.key_parts(w, stage)).encode("ascii")).hexdigest()[:KEY_LEN]
            self._keys[(id(w), stage)] = k
        return k

    def keys(self, wf: int | Workflow) -> dict[str, str]:
        """{stage: key} for the workflow's chain."""
        return {s: self.key(wf, s) for s in self.chain(wf)}

    def sharing(self, wf: int | Workflow, stage: str) -> list[int]:
        """The ids of the project's workflows that have this stage with the same key (one result for all of them)."""
        k = self.key(wf, stage)
        return [o.id for o in self.project.workflows if stage in self.chain(o) and self.key(o, stage) == k]

    def block_key(self, wf: int | Workflow, block: str) -> tuple[str, ...]:
        """A block's key: the keys of its stages (Chains.key_stages); Output adds the workflow id (never shared)."""
        w = self._wf(wf)
        ks = tuple(self.key(w, s) for s in self.rules.chains.key_stages(block, self.chain(w)))
        return ks + ((f"workflow {w.id}",) if block == "output" else ())

    # ------------------------------------------------------------------ what a job gets
    def overrides(self, wf: int | Workflow, stage: str) -> dict[str, Any]:
        """The values a job of the stage runs with over the automatic ones: stored, implied and injected (the
        excluded frames' files), validated. Settings left out of the key are kept: they change how the job runs, not
        its result."""
        w = self._wf(wf)
        excl = self.scan.excluded_paths(self.project) if self.rules.injects_exclude(base(stage)) else None
        v = self._given(w, stage, excl)
        if base(stage) == "image" and getattr(w, "source", None):
            v["path"] = _absolute(self.project, w.source["path"]) if w.source["path"] else ""
            v["stretched"] = bool(w.source.get("stretched"))
            v["unstretch"] = str(w.source.get("unstretch") or "")
        if base(stage) in COMBINE and getattr(w, "source", None):
            store = Store(self.project.root) if self.project.root is not None else None

            def folder(pid, st, file=""):
                k = self._input_key(pid, st)
                return str(store.dir(st, k) / file) if store and k else ""
            def plate(pid, file=""):
                q, x = self._plate(pid).get("astrometry", (pid, "astrometry"))
                return folder(q, x, file)
            from ..stages import recipes
            spec = recipes.recipe_of(w.source["fusion"])
            v["recipe"] = w.source["fusion"].get("recipe") or {}
            v["inputs"] = [{"role": i["role"], "channel": i.get("channel", recipes.default_channel(spec, i["role"])),
                            "pid": i["pid"],
                            "image": i.get("image", "output"), "dir": folder(i["pid"], _read(i)),
                            "wcs": plate(i["pid"], "wcs.fits"), "grid": self.grid(i["pid"]),
                            "full_scale": self.full_scale(i["pid"]), "flux": self.flux_of(i["pid"]),
                            # its stack's saturation map (its Align on's or its Stacking's), which an RGB or LRGB
                            # hands on to the Color block after it (stages/combine.py)
                            "saturation": folder(i["pid"], st, "saturation.npy")
                            if (st := self.read_stage(i["pid"])) else ""}
                           for i in w.source["fusion"]["inputs"]]
            v["solution"] = {d: folder(q, x) for d, (q, x) in self.solution(w).items()}
            v["bands"] = self.bands(w)
        if base(stage) == "align_on":
            ref = self.reference_of(w)
            if ref is not None:
                st = self.read_stage(ref)
                store = Store(self.project.root) if self.project.root is not None else None
                k = self._input_key(ref, st) if st else None
                v["reference"] = {"pid": ref, "dir": str(store.dir(st, k)) if store and k else "",
                                  "wcs": self._plate_file(ref), "path": self._image_plate(w),
                                  "solution": {d: folder for d, (q, x) in self.solution(w).items()
                                               if store and (k2 := self._input_key(q, x)) and (folder := str(store.dir(x, k2)))}}
        m = self._validated(w, stage, v)
        return {k: m[k] for k in v}


def stage_key(project: Project2, wf: int | Workflow, stage: str, scan: InputScan | None = None) -> str:
    """The key of one stage on the v2 stages (Keys(project).key)."""
    return Keys(project, scan=scan).key(wf, stage)


# ---------------------------------------------------------------------------------------------- folders

class Store:
    """The result folders of a v2 project: ``store/<stage>/<key>/`` a done result, ``<key>.tmp/`` a job in progress
    (never done), ``_trash/`` results replaced by a re-run, ``_absent/<stage>`` the folder of a stage a chain does
    not have (never created)."""

    def __init__(self, root: str | Path):
        self.path = Path(os.path.abspath(root)) / STORE
        self._usable: dict[tuple[str, str], bool] = {}

    @staticmethod
    def _check(key: str) -> str:
        if not isinstance(key, str) or not _KEY.match(key):
            raise ValueError(f"not a stage key: {key!r}")
        return key

    def dir(self, stage: str, key: str) -> Path:
        """``store/<stage>/<key>``; an instance's result lives in its stage's folder. When the project has no result
        of that key but one made under earlier key labels (``find_earlier``), that result's folder: every reader
        goes through here, so the blocks after it, the runs, Post and Inspect read it as the block's result."""
        return self.path / base(stage) / self.found_key(stage, key)

    def own_dir(self, stage: str, key: str) -> Path:
        """``store/<stage>/<key>`` itself, never an earlier result's folder: where a job of this key puts its result."""
        return self.path / base(stage) / self._check(key)

    def found_key(self, stage: str, key: str) -> str:
        """The key of the folder that holds the result of this key: the key itself, or that of the result made under
        earlier key labels that stands for it (``find_earlier``; in memory only)."""
        return _EARLIER.get(_store_id(self), {}).get((base(stage), self._check(key)), key)

    def is_done(self, stage: str, key: str, manifest: Mapping[str, Any]) -> bool:
        """``done``, the manifest of ``dir(stage, key)`` already read."""
        return is_done(manifest, self.found_key(stage, key))

    def tmp_dir(self, stage: str, key: str) -> Path:
        return self.path / base(stage) / (self._check(key) + TMP)

    def absent_dir(self, stage: str) -> Path:
        return self.path / ABSENT / base(stage)

    @property
    def trash(self) -> Path:
        return self.path / TRASH

    def manifest(self, stage: str, key: str) -> dict:
        """The manifest of a done folder ({} when there is none or it is unreadable)."""
        f = self.dir(stage, key) / "manifest.json"
        try:
            return json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def done(self, stage: str, key: str) -> bool:
        """Whether ``store/<stage>/<key>/`` holds a done result of that key (a ``.tmp`` folder never does), or the
        project has a result made under earlier key labels that stands for it (``find_earlier``)."""
        return self.is_done(stage, key, self.manifest(stage, key))

    def usable_as_input(self, stage: str, key: str) -> bool:
        """Whether a done result can feed a job: false when it lost data outside its folder (inventory: a frame of
        frames.json; calibrate: the calibrated frame cache of cache.json). Cached per key: ``forget`` after a run."""
        if not self.done(stage, key):
            return False
        if (stage, key) not in self._usable:
            self._usable[(stage, key)] = _external_data_ok(stage, self.dir(stage, key))
        return self._usable[(stage, key)]

    def forget(self) -> None:
        self._usable.clear()


def is_done(manifest: Mapping[str, Any], key: str) -> bool:
    """Whether a manifest is that of a done result of this key (the key of its folder)."""
    return manifest.get("status") == "done" and manifest.get("key", key) == key


#: {store folder: {(stage, today's key): the key of the result made under earlier labels that stands for it}}, set by
#: ``use_earlier``. In memory only: nothing of it is ever written in a project.
_EARLIER: dict[str, dict[tuple[str, str], str]] = {}


def _store_id(store: Store) -> str:
    """A store's folder as ``_EARLIER`` names it: the same for every Store object of a project."""
    return os.path.normcase(str(store.path))


def use_earlier(store: Store, found: Mapping[tuple[str, str], str]) -> None:
    """From now on, in this process, the readers of this store find these results (``find_earlier``)."""
    _EARLIER[_store_id(store)] = dict(found)


def drop_earlier(store: Store, stage: str, key: str) -> None:
    """A result of this key was just computed: its own folder is read from now on."""
    _EARLIER.get(_store_id(store), {}).pop((base(stage), key), None)


def _stands_for(manifest: Mapping[str, Any], folder_key: str) -> set[str]:
    """The keys a result answers to in the records of the results made from it: its folder's, and those of the earlier
    results it was made again in the place of without changing (``same_as``: a result that had lost its data outside
    its folder)."""
    same = manifest.get("same_as")
    return {folder_key, *(str(k) for k in same)} if isinstance(same, list) else {folder_key}


def find_earlier(keys: Keys, store: Store, seen: dict | None = None) -> dict[tuple[str, str], str]:
    """The results of a project made under EARLIER KEY LABELS, for the stages that have no result of today's key.

    Before the labels were frozen, a new version of a stage's method changed the label in its keys: the results of a
    project computed then are under other keys than today's. {(stage, today's key): the key found}: a done result of
    the same stage in the project's store whose recorded key parts are today's (same settings, same input files) but
    for the labels: its own ("v"), and the keys of the results it read, each of which must itself be the result found
    for today's key of that stage (a result of today's key, or one found the same way). The most recent such result.

    A result that was made again in its place after it lost its data outside its folder answers to the earlier
    result's key too (``same_as``), so what was made from the earlier one is still found.

    Reads manifests only: one per stage of the project, and, for a stage without a result of today's key, those of
    its stage's folder (once). ``seen``: what a caller keeps of them from one call to the next, while the disk does
    not change (the API: until ``refresh``), so that an edit of the definition reads nothing again. Nothing is
    written; the caller hands the answer to ``use_earlier``."""
    project = keys.project
    seen = {} if seen is None else seen
    listed: dict[str, list[tuple[str, dict]]] = seen.setdefault("listed", {})
    manifests: dict[tuple[str, str], dict] = seen.setdefault("manifests", {})

    def read(b: str, k: str) -> dict:
        if (b, k) not in manifests:
            try:
                manifests[(b, k)] = json.loads((store.path / b / k / "manifest.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                manifests[(b, k)] = {}
        return manifests[(b, k)]

    def results(b: str) -> list[tuple[str, dict]]:
        if b not in listed:
            try:
                names = [n for n in os.listdir(store.path / b) if _KEY.match(n)]
            except OSError:
                names = []
            got = [(n, m) for n, m in ((n, read(b, n)) for n in names)
                   if is_done(m, n) and isinstance(m.get("key_parts"), dict)]
            got.sort(key=lambda r: (str(r[1].get("finished") or ""), r[0]), reverse=True)     # the most recent first
            listed[b] = got
        return listed[b]

    todo: list[tuple[Workflow, str, str]] = []
    for w in project.workflows:
        try:
            todo += [(w, s, keys.key(w, s)) for s in keys.chain(w)]
        except (KeyError, ValueError):                   # a workflow whose keys cannot be made now: nothing of it
            continue
    answers: dict[str, set[str]] = {}                    # today's key: the keys its result answers to in the records
    found: dict[tuple[str, str], str] = {}

    def same(recorded: Any, today: Any) -> bool:
        """The recorded part is today's, a key of today standing for the result found for it."""
        if isinstance(today, str) and today in answers:
            return isinstance(recorded, str) and recorded in answers[today]
        if isinstance(today, dict):
            return isinstance(recorded, dict) and recorded.keys() == today.keys() and \
                all(same(recorded[n], x) for n, x in today.items())
        if isinstance(today, list):
            return isinstance(recorded, list) and len(recorded) == len(today) and \
                all(same(r, x) for r, x in zip(recorded, today))
        return recorded == today

    for _pass in range(len(todo) + 1):                   # a result is found once those it read are: until none is new
        new = False
        for w, s, k in todo:
            if k in answers:
                continue
            b = base(s)
            m = read(b, k)
            if is_done(m, k):
                answers[k] = _stands_for(m, k)
                new = True
                continue
            try:
                parts = json.loads(json.dumps(keys.key_parts(w, s), default=str))
            except (KeyError, ValueError):
                continue
            for n, om in results(b):
                old = om["key_parts"]
                if old.get("s") == parts["s"] and old.get("p") == parts["p"] and same(old.get("u"), parts["u"]) \
                        and same(old.get("x"), parts["x"]):
                    answers[k] = _stands_for(om, n)
                    found[(b, k)] = n
                    new = True
                    break
        if not new:
            break
    return found


def recorded_version(manifest: Mapping[str, Any]) -> str | None:
    """The version of the method a result was computed with: what its manifest records (``algorithm_version``); for a
    result recorded before that, the label its key parts kept (it was the version then), else its stage's ``version``.
    None when the manifest says nothing of it."""
    v = manifest.get("algorithm_version")
    if v is None:
        parts = manifest.get("key_parts")
        v = parts.get("v") if isinstance(parts, dict) else None
    if v is None:
        v = manifest.get("version")
    return None if v is None else str(v)


def earlier_version(keys: Keys, wf: int | Workflow, stage: str, manifest: Mapping[str, Any]) -> tuple[str, str] | None:
    """(from, to) when a done result was computed with another version of its stage's method than today's code; None
    when it is today's, or when nothing says which it was."""
    old = recorded_version(manifest)
    if old is None:
        return None
    try:
        now = keys.algorithm_version(wf, stage)
    except (KeyError, ValueError):
        return None
    return None if old == now else (old, now)


class Upstream:
    """Whether the done results of a project still stand on the upstream results they were made from.

    A result recomputed in its place ("Recompute") keeps its key, so the results made from the
    earlier one would still look valid. Each manifest has a ``stamp`` (made once, when the result is computed) and
    ``upstream``: {name: {"key", "stamp"}} of the done results it read. ``redone(wf, stage)`` is true when one of them
    has another stamp now, when one is itself in that case, or when one is among ``redo`` (the keys a plan recomputes
    in their place). A manifest without ``upstream`` (written before the stamps) matches, unless the upstream result
    says it replaced an earlier one (``replaced``): it was then made after everything that has no record of it.
    Reads each manifest once."""

    def __init__(self, keys: Keys, store: Store | None, redo: Iterable[str] = ()):
        self.keys, self.store, self.redo = keys, store, set(redo)
        self._manifests: dict[tuple[str, str], dict] = {}
        self._redone: dict[str, bool] = {}

    def manifest(self, stage: str, key: str) -> dict:
        k = (base(stage), key)
        if k not in self._manifests:
            self._manifests[k] = self.store.manifest(stage, key) if self.store is not None else {}
        return self._manifests[k]

    def redone(self, wf: int | Workflow, stage: str) -> bool:
        """Whether the done result of this stage was made from an upstream result recomputed since (false for a stage
        that has no done result)."""
        try:
            key = self.keys.key(wf, stage)
        except (KeyError, ValueError):
            return False
        if key not in self._redone:
            self._redone[key] = False                    # (a graph has no loop; this only guards a broken one)
            self._redone[key] = self._check(wf, stage, key)
        return self._redone[key]

    def _check(self, wf: int | Workflow, stage: str, key: str) -> bool:
        m = self.manifest(stage, key)
        if self.store is None or not self.store.is_done(stage, key, m):
            return False
        rec = m.get("upstream")
        try:
            inputs = self.keys.inputs(wf, stage)
        except (KeyError, ValueError):
            return False
        for name, (pid, st) in inputs.items():
            try:
                k = self.keys.key(pid, st)
            except (KeyError, ValueError):
                continue
            if k in self.redo:
                return True
            um = self.manifest(st, k)
            if not self.store.is_done(st, k, um):
                continue                                 # no result there now: nothing says it changed
            if isinstance(rec, dict):
                r = rec.get(name)
                if isinstance(r, dict) and (r.get("stamp") or "") != (um.get("stamp") or ""):
                    return True
            elif um.get("replaced"):
                return True
            if self.redone(pid, st):
                return True
        return False


def _external_data_ok(stage: str, d: Path) -> bool:
    stage = base(stage)
    try:
        if stage == "inventory":
            frames = json.loads((d / "frames.json").read_text(encoding="utf-8"))
            return all(Path(f["path"]).is_file() for infos in frames.values() for f in infos)
        if stage in ("calibrate", "sessions"):
            c = json.loads((d / "cache.json").read_text(encoding="utf-8"))
            return Path(c["path"]).is_file() and (not c.get("rgb_path") or Path(c["rgb_path"]).is_file())
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return True


# ---------------------------------------------------------------------------------------------- the shim

class StoreProject:
    """The project one job's stage code sees: the surface of core/project.Project that stages and v1's
    ``Pipeline._run_stage`` use, over the store.

    - ``stage_dir``: the job's own stage → ``<key>.tmp`` (or ``own_dir``: a resolve that must not touch the store);
      every ancestor → its done key folder; any other stage → ``store/_absent/<stage>``, never created.
    - ``config``: name, inputs (the union of the sessions), target, devices, reference image; no params or variants.
    - ``overrides(stage)``: stored + implied + injected values, validated. Every path handed out is absolute.
    - ``logs`` is the project's (one STOP file), ``results`` is export/, ``scratch`` is ``<scratch>/<key>``.
    """

    def __init__(self, keys: Keys, wf: int | Workflow, stage: str, *, own_dir: str | Path | None = None,
                 devices: dict[str, str] | None = None):
        p = keys.project
        if p.root is None:
            raise ValueError(f"project {p.name!r} has no folder yet")
        self.keys = keys
        self.workflow = p.workflow(wf)
        self.stage = stage
        self.chain = keys.chain(self.workflow)
        self.key = keys.key(self.workflow, stage)
        self.root = Path(os.path.abspath(p.root))
        self.store = Store(self.root)
        self.logs = self.root / "logs"
        self.results = self.root / "export"
        self.scratch = Path(os.path.abspath(p.scratch)) / self.key
        sid = session_of(stage)
        inputs = p.session_inputs(int(sid), self.workflow) if sid is not None else p.inputs(self.workflow)
        if getattr(self.workflow, "source", None) is not None:
            inputs = Inputs()                            # an image source: no frames
        devs = p.devices if devices is None else devices
        self.config = ProjectConfig(
            name=p.name, inputs=Inputs(**{k: [_absolute(p, f) for f in getattr(inputs, k)] for k in KINDS}),
            target=copy.deepcopy(p.target), scratch_dir=str(self.scratch),
            reference_image=_absolute(p, p.reference_image) if p.reference_image else "",
            description=p.description, devices={k: v for k, v in devs.items() if v}, created=p.created)
        self.dirs: dict[str, Path] = {a: self.store.dir(a, keys.key(self.workflow, a))
                                      for a in keys.ancestors(self.workflow, stage)}
        self.dirs[stage] = Path(own_dir) if own_dir is not None else self.store.tmp_dir(stage, self.key)
        # the names the stage code reads (issue #43): an instance reads its session's instances under the stages'
        # names, and itself under its stage's; later stages read what stands for a stage (the join, the image)
        self.alias: dict[str, str] = {}
        for a in self.dirs:
            if session_of(a) is not None and session_of(a) == sid:
                self.alias[base(a)] = a
        for a in self.dirs:
            for d in wfl.PROVIDES.get(base(a), ()):
                if base(a) in ("align_on", *COMBINE) and d in wfl.ASTROMETRY_STAGES and d not in keys.solution(self.workflow):
                    continue                             # the solution Align on or a combination outputs, when there is one (#165)
                self.alias.setdefault(d, a)
        # issue #165: a stage after the Align on block reads the aligned image where it would have read the entry that
        # block reads (the stack, or the image and what it stands for)
        self.redirect: dict[str, str] = {}
        if "align_on" in self.chain and stage != "align_on" and stage in self.chain \
                and self.chain.index(stage) > self.chain.index("align_on"):
            entry = keys.deps(self.workflow, "align_on")[0]
            self.redirect = {n: "align_on" for n in (entry, *(d for d in wfl.PROVIDES.get(entry, ()) if d not in self.chain),
                                                     "stack")}

    def own_dir(self) -> Path:
        """The job's own folder (a graph's later node, "denoise~2", reads the first one as "denoise", issue #47)."""
        return self.dirs[self.stage]

    def stage_dir(self, stage: str) -> Path:
        if stage in self.redirect:
            return self.dirs["align_on"]
        d = self.dirs.get(stage)
        if d is None and stage in self.alias:
            d = self.dirs.get(self.alias[stage])
        return d if d is not None else self.store.absent_dir(stage)

    def overrides(self, stage: str) -> dict[str, Any]:
        if stage == base(self.stage):
            stage = self.stage                           # the job's own stage, an instance's settings included
        return self.keys.overrides(self.workflow, stage) if stage in self.chain else {}


def _read(i: dict) -> str:
    """The stage of its workflow a combination's input reads: its Output's, or its Stars/background's (stages/combine)."""
    from ..stages.combine import IMAGES
    return IMAGES[i.get("image", "output")][0]
