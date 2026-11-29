"""The blocks of the graph as the run, Inspect, the Report and the panel know them, apart from the drawing: the block
table (``STEPS``, ``BY_KEY``, ``TOOLS``), the views' block keys and their titles, the state words and their order, the
block-level answers over a project model (stages, state, duration, summary), ``Node`` (one block over the workflows
going through it) and ``BlockMap`` (the blocks of a stored graph, each as a ``Node``, from the compiled definition).

It imports neither the model nor the graph page, so that both can import it (``BlockMap`` takes the model as an
argument). The constants and the functions above ``Node`` are those of today's ``blocks.py``, which went with the swap
to the new graph page.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ..stages.combine import STAGES as COMBINE
from .i18n import _, plural

# the columns of the graph, left to right; optional columns only appear when a workflow uses them
COLUMNS = ["sources", "calibration", "alignement", "selection", "crop", "empilement", "align_on", "astrometrie", "fond",
           "couleur", "deconv", "debruitage", "etoiles", "synth", "post", "fusion", "composition", "final"]
OPTIONAL = {"crop", "debruitage", "deconv", "etoiles", "synth", "post", "fusion", "composition"}
PHASES = [("Pre-processing", "calibration", "empilement"), ("Linear processing", "astrometrie", "etoiles"),
          ("Composition", "fusion", "composition")]
TOOL_COLUMN = {"debruitage": "debruitage", "etoiles": "etoiles", "deconv": "deconv",
               "auto": "fond", "rbf": "fond", "simple": "fond"}
TITLES = {"align_on": "Align on", "sources": "Frames", "final": "Post", "image": "Image", "session": "Session",
          "fusion": "Combination",
          "calibration": "Calibration",
          "alignement": "Registration",
          "selection": "Selection", "crop": "Crop", "empilement": "Stacking", "astrometrie": "Astrometry", "fond": "Gradient",
          "couleur": "Color", "debruitage": "Denoise", "deconv": "Deconvolution",
          "etoiles": "Stars/background", "synth": "Synthetic stars",
          "post": "Output", "demi_piles": "Half-stacks", "composition": "Combine layers"}
#: a combination's named inputs as the user reads them (stages/combine.py ports)
PORT_NAMES = {"SII": "S II", "Ha": "Hα", "OIII": "O III", "L": "L", "R": "R", "G": "G", "B": "B"}


def combine_kind(q) -> str:
    """The type of the combination a workflow starts from ("sho"...), "" for another workflow."""
    f = (getattr(q, "source", None) or {}).get("fusion") if isinstance(getattr(q, "source", None), dict) else None
    return str(f.get("type") or "") if isinstance(f, dict) else ""


def combine_spec(q) -> dict | None:
    """The recipe a workflow's combination runs (its copy; a project saved before recipes: its type's frozen one),
    None for another workflow."""
    from ..stages.recipes import LEGACY, recipe_of
    f = (getattr(q, "source", None) or {}).get("fusion") if isinstance(getattr(q, "source", None), dict) else None
    if not isinstance(f, dict) or not (f.get("recipe") or f.get("type") in LEGACY):
        return None
    return recipe_of(f)


def combine_title(kind: str, q=None) -> str:
    """A combination's block name, translated: its recipe's (S-H-O, HOO...: the words before a parenthesis, the whole
    name in its tooltip), the workflow's copy first; the group's for none."""
    from ..graphcore import combos
    spec = combine_spec(q) if q is not None else None
    if spec is not None:
        return _(combos.short(spec["name"]))
    return _(combos.type_title(kind)) if kind else _("Combination")


def port_name(role: str) -> str:
    """A named input's name (S II, Hα, O III, R...), translated (G is V in French)."""
    return _(PORT_NAMES.get(role, role))


# the optional blocks, in the toolbar's order
TOOLBOX = ["debruitage", "deconv", "etoiles"]
WARN_MARK = "⚠ "                       # a summary that opens with it: the block draws a warning icon (issue #58)
#: the two images of the Stars block (the parts of Post's layers) and their words on the wires
STAR_OUTPUTS = (("starless", "Starless image"), ("stars", "Stars alone"))
# the engine's block names (core/workflow.BLOCKS) and the views' keys
ENGINE_BLOCK = {"fusion": "fusion", "align_on": "align_on", "image": "image", "calibration": "calibration",
                "registration": "alignement",
                "selection": "selection", "crop": "crop",
                "stacking": "empilement", "astrometry": "astrometrie", "color": "couleur", "denoise": "debruitage",
                "deconv": "deconv", "synth": "synth", "stars": "etoiles", "gradient": "fond", "output": "post"}
KEY_ENGINE_BLOCK = {v: k for k, v in ENGINE_BLOCK.items()}


def view_block(block: str) -> str | None:
    """The views' key of an engine block of a job: a graph's later block (issue #47) "gradient~2" → "fond~2", a
    session's "calibration@2" → "calibration@2" (exploration 6.1); None for a block the views do not have."""
    b, sep, n = block.partition("~")
    b, at, sid = b.partition("@")
    if b in COMBINE:                                  # a combination's stage (combine_rgb, combine_recipe...): its block
        b = "fusion"
    if b not in ENGINE_BLOCK:
        return None
    return ENGINE_BLOCK[b] + (f"~{n}" if sep else "") + (f"@{sid}" if at else "")


def run_jobs(track, node) -> list:
    """The jobs of a run (``services.run.RunTrack``) that compute a block of the graph, as its row in the run window
    holds them: its own, and those of the blocks the graph does not show folded into it (#136: the Output's in the
    last block); [] without a run or a node."""
    if track is None or node is None:
        return []
    pids = {getattr(p, "pid", None) for p in node.paths}
    keys = {j.key for j in track.jobs if view_block(j.block) == node.ref and pids & set(j.wf)}     # "fond~2" too (4.2)
    keys |= {k for g in getattr(track, "groups", None) or [] if keys & set(g) for k in g}
    return [j for j in track.jobs if j.key in keys]
# the wires that are not the chain: what a block takes from a block further back, shown when it is selected
SIDE_INPUTS = {
    "debruitage": [("empilement", "half-stacks")],
    "couleur": [("astrometrie", "Gaia spectra")],
}
TRUNK = ["inventory", "calibrate", "register", "stack"]
#: the image blocks: placed in any order and more than once (issue #47), drawn in columns by their rank
IMAGE_KEYS = {"align_on", "astrometrie", "fond", "couleur", "debruitage", "deconv"}
#: the frame blocks, in their columns
FRAME_KEYS = ["calibration", "alignement", "selection", "crop", "empilement"]

# every state a block can be in: up to date, pending, outdated, and what a run adds
STATE_WORD = {"done": "Up to date", "pending": "Not computed yet", "stale": "Outdated", "running": "Running",
              "failed": "Failed", "interrupted": "Stopped", "skipped": "Skipped"}
#: the stages that resume inside the block after a stop (core/stage checkpoints used by the stage's code); every other
#: block, the stack included, starts again from its beginning
RESUMES = ("calibrate", "register")
#: a block done with its declared fallback (Graph.fallback): drawn in orange, its reasons after this
FALLBACK_WORD = "Done with fallback"
# worst first: a block is as bad as its worst stage in any of its workflows
STATE_ORDER = ["running", "failed", "interrupted", "stale", "skipped", "pending", "done"]

# the review points ("Review pause"): a dot like a debugger's, red while the run will stop there, yellow with
# the pause bars while the run is stopped there for the user, green once the user has checked these results
BREAK_COL, PAUSE_COL, REVIEWED_COL = "#e5484d", "#f5c542", "#5fbf7f"
# the most urgent first: what a block shows when its workflows are not all in the same case
REVIEW_ORDER = ["paused", "pending", "reviewed"]

# the block table: key, phase, title, kind (fixed | tool | auto | slot), engine stages, what it does
STEPS = [
    dict(key="session", phase=0, title="Session", kind="fixed", stages=[],
         what="One night: its light frames and the dark, flat and bias frames chosen for it, and the filter."),
    dict(key="image", phase=0, title="Image", kind="fixed", stages=["image"],
         what="An image file (a linear stack) this workflow starts from: the blocks after it read it as a stack."),
    dict(key="align_on", phase=3, title="Align on", kind="slot", stages=["align_on"],
         what="Brings this workflow's image onto the grid of another workflow's image, through their stars or their plate "
              "solutions: it takes the size and framing of its reference, what overflows is cut. Placed right after "
              "Stacking, while the stars are there."),
    dict(key="calibration", phase=1, title="Calibration", kind="fixed", stages=["inventory", "calibrate"],
         what="Dark and flat masters, then each light calibrated: thermal signal, vignetting and defective pixels "
              "removed."),
    dict(key="alignement", phase=2, title="Registration", kind="fixed", stages=["sessions", "register"],
         what="Measures the stars of each frame (size, transparency) and aligns all frames on the sharpest one."),
    dict(key="selection", phase=2, title="Selection", kind="fixed", stages=[], run=["register"],
         what="Which frames go into the stack: by star size and transparency thresholds, or one by one."),
    dict(key="crop", phase=2, title="Crop", kind="fixed", stages=[], run=["register"],
         what="The part of the field that is stacked and processed: a small target no longer costs the whole frame. "
              "Calibration and Registration keep the whole field."),
    dict(key="empilement", phase=3, title="Stacking", kind="fixed", stages=["stack"],
         what="Stacks the frames straight from the sensor's pixels (drizzle without debayering for a colour sensor) and rejects "
              "trails and outlier pixels."),
    dict(key="demi_piles", phase=3, title="Half-stacks", kind="auto", stages=[], run=["stack"],
         what="Two independent stacks of about 360 frames each: their difference measures the noise, which lets "
              "Denoise work without inventing anything. Computed during stacking, at no extra time."),
    dict(key="astrometrie", phase=4, title="Astrometry", kind="fixed",
         stages=["astrometry", "reference", "catalogs"],
         what="Finds where the image points on the sky by matching its stars to Gaia, then fetches the catalogue "
              "stars."),
    dict(key="couleur", phase=4, title="Color", kind="fixed", stages=["color"],
         what="Measures the sensor's response on the Gaia spectra of the field stars, then the matrix to the true "
              "sky colors."),
    dict(key="synth", phase=4, title="Synthetic stars", kind="fixed", stages=["synth_stars"],
         what="Draws the detected stars again, with the shape of this image or of the instrument."),
    dict(key="deconv", phase=4, title="Deconvolution", kind="tool", tool="deconv", stages=["deconv"],
         what="Sharpens the image with the point spread function measured on the stars."),
    dict(key="debruitage", phase=4, title="Denoise", kind="tool", tool="debruitage", stages=["denoise"],
         what="A network learns on the two half-stacks to predict one from the other: it removes the noise without "
              "inventing anything."),
    dict(key="etoiles", phase=4, title="Stars/background", kind="tool", tool="etoiles", stages=["star_removal"],
         what="A network trained on our stacks takes the stars off the image: two images, the starless image and the "
              "stars alone, sent to Post as they are or combined by a Combine layers block."),
    dict(key="fond", phase=4, title="Gradient", kind="slot", stages=["gradient"],
         what="Models the sky gradient (light pollution, the Moon, vignetting) on the stack and removes it from what "
              "every later block reads. Polynomial: a smooth surface fitted on the sky between the objects. "
              "Automatic: a more flexible surface that follows complex gradients."),
    dict(key="post", phase=5, title="Output", kind="fixed", stages=["render_simple"],
         what="Prepares the render: what this workflow gives in Post, its image and its sliders."),
    # the combinations of filters (stages/combine.py): one block per type, its title and its settings its stage's
    dict(key="fusion", phase=6, title="Combination", kind="slot", stages=list(COMBINE),
         what="Combines the images of several workflows (one per filter, or a dual-band image's channels) into one "
              "colour image, on one grid: S-H-O, H-O, HOO, RGB, LRGB or HaRGB, by what was photographed."),
    dict(key="composition", phase=6, title="Combine layers", kind="slot", stages=[],
         what="Combines the Stars/background block's two images: the starless image and the stars, each stretched, the stars "
              "put back on top (Screen, Linear dodge or Lighten). Its settings are those of its layer in Post."),
]
BY_KEY = {b["key"]: b for b in STEPS}
# what the optional blocks say they do (the toolbar cards' tooltips)
TOOLS = {
    "debruitage": dict(title="Denoise", phase=4,
                       what="Removes the noise without inventing anything: a network learns on the two half-stacks "
                            "to predict one from the other."),
    "etoiles": dict(title="Stars/background", phase=4,
                    what="Takes the stars off the image with a trained network: the starless image and the stars "
                         "alone, two images for Post (combined by a Combine layers block, or as they are)."),
    "synth": dict(title="Synthetic stars", phase=4,
                  what="Draws the detected stars again, with the shape of this image or of the instrument."),
    "deconv": dict(title="Deconvolution", phase=4,
                   what="Sharpens the image with the point spread function measured on the stars."),
}


def kbase(key: str) -> str:
    """A view's block key without its session or its number: "calibration@2" → "calibration", "debruitage~2" →
    "debruitage"."""
    return key.partition("@")[0].partition("~")[0]


def knum(key: str) -> str:
    """The number of a graph's later node of a block ("2" for "debruitage~2", issue #47), "" otherwise."""
    return key.partition("@")[0].partition("~")[2]


def block_title(p, key: str) -> str:
    """The name of a block, translated. The output of a workflow carries the workflow's name; a block placed twice
    in a graph, its number ("Denoise 2")."""
    if key == "post" and p is not None:
        return p.name
    n = knum(key)
    base = kbase(key)                                 # a session's block: its block's name
    t = _(TITLES.get(base) or BY_KEY[base]["title"])
    if p is not None and getattr(p, "model", None) is not None:   # numbered left to right in its workflow, the
        try:                                                       # same name everywhere (GUI exploration 4.1)
            same = [k for k in chain(p) if kbase(k) == base]
        except (KeyError, ValueError, AttributeError):
            same = []
        if key in same:
            return f"{t} {same.index(key) + 1}" if len(same) > 1 else t
    return f"{t} {n}" if n else t


def calibration_counts(darks, flats, bias=None, gone=()) -> str:
    """"3 darks · 1 flat (· 0 bias)": each count with its noun in the right form, as the lights' (GUI exploration 2).
    A kind in ``gone`` (``gone_kinds``) without a frame: its folder is not found, not empty (GUI exploration 4)."""
    def one(kind, n, counted, missing):
        return _(missing) if kind in gone and not int(n or 0) else counted
    parts = [one("darks", darks, plural(int(darks or 0), "{n} dark", "{n} darks"), "darks not found"),
             one("flats", flats, plural(int(flats or 0), "{n} flat", "{n} flats"), "flats not found")]
    if bias is not None:
        parts.append(one("bias", bias, plural(int(bias or 0), "{n} bias", "{n} bias"), "bias not found"))
    return " · ".join(parts)


def gone_kinds(s, sids=None) -> set[str]:
    """The kinds of frames (lights, darks...) of these sessions (all when None) one of whose folders is not there:
    moved or renamed outside, its disk unplugged (GUI exploration 4). Each folder is looked at once, never each file."""
    if not hasattr(s, "session") or getattr(s, "p", None) is None:
        return set()
    out: set[str] = set()
    for se in s.p.sessions:
        if sids is not None and se.id not in sids:
            continue
        for kind in ("lights", "darks", "flats", "bias", "flat_darks"):
            folders = {(p if not p.suffix else p.parent) for p in (Path(s.p.abspath(e)) for e in getattr(se, kind))}
            if any(not f.exists() for f in folders):
                out.add(kind)
    return out


def own_calibration_summary(s, p, sid: int) -> str:
    """Under a Calibration placed in parallel: its counts, and whether they are its own or still its Session's."""
    n = {k: len(s.calibration_files(p, sid, k)) for k in ("darks", "flats")}
    follows = all(s.calibration_follows(p, sid, k) for k in ("darks", "flats", "bias", "flat_darks"))
    return (_("as Session") if follows else _("own files")) + " · " + calibration_counts(n["darks"], n["flats"])


def session_summary(s, sid: int) -> str:
    """Under a Session block's name: its lights, its calibration frames, its filter; a kind whose folder is not
    found says so (GUI exploration 4)."""
    ses = next((x for x in s.sessions if x["id"] == sid), {})
    gone = gone_kinds(s, {sid})
    if not int(ses.get("lights") or 0):                # issue #48: a Session placed empty says what it needs
        se = s.session(sid) if hasattr(s, "session") else None
        flt = getattr(se, "filter", "")
        return (_("lights folder not found") if "lights" in gone else _("lights to add")) + (f" · {flt}" if flt else "")
    text = plural(int(ses.get("lights") or 0), "{n} light", "{n} lights")
    text += " · " + calibration_counts(ses.get("darks", 0), ses.get("flats", 0), gone=gone)
    flt = getattr(s.session(sid), "filter", "") if hasattr(s, "session") else ""
    warn = WARN_MARK if hasattr(s, "file_warnings") and s.file_warnings(sid) else ""   # issue #58: see its panel
    return warn + text + (f" · {flt}" if flt else "")


def node_title(s, n) -> str:
    """The name a block shows: a session's name for its Session block, the workflow's for its Output, the frames'
    block named after its one session (or "All nights")."""
    if n.key == "session":
        return s.session(n.sid).name or _("Session {n}").format(n=n.sid)
    if n.key == "post" and not n.handle:              # issue #47: the block's name; the workflow's under it
        return _("Output")
    if n.key == "composition" and hasattr(s, "layers_title"):   # its layer of Post's name, its one name everywhere
        return s.layers_title(n)
    if n.key == "composition" and n.num:              # several Combine layers blocks: all numbered, top to bottom, as
        return f"{block_title(None, 'composition')} {n.num}"     # Gradient 1, Gradient 2 (control round)
    if n.num and n.key in FRAME_KEYS:                 # frame blocks placed in parallel, the same way
        return f"{block_title(None, n.key)} {n.num}"
    if n.key == "image" and n.paths and n.paths[0].name:   # its workflow's name, which carries the number (#155: one
        return n.paths[0].name                              # source; numbered by place, a deletion shifted them)
    if n.key == "fusion" and n.paths and getattr(s, "_g", None) is not None:
        # a combination: its block's name as the graph shows it (graphcore rules.title), the same everywhere
        try:
            from ..graphcore import rules
            return rules.title(s._g, s._combine_block(n.paths[0]), tr=_)
        except Exception:  # noqa: BLE001 - not on the graph now: the name below
            pass
    if n.key == "fusion" and n.paths:                 # a combination: its type's name (S-H-O...); several of a type:
        kind = combine_kind(n.paths[0])               # numbered in the project's order (exploration 2, control round);
        bk = getattr(s, "block_key", None)            # a branch shares its source's block: counted once (round 4)
        ident = (lambda q: bk(q, n.key)) if bk is not None else (lambda q: q.pid)
        same = []
        for q in getattr(s, "paths", []):
            if combine_kind(q) == kind and ident(q) not in same:
                same.append(ident(q))
        mine = ident(n.paths[0])
        title = combine_title(kind, n.paths[0])
        return f"{title} {same.index(mine) + 1}" if len(same) > 1 and mine in same else title
    if n.paths and "~" in n.key or (n.paths and n.key in ("fond", "couleur", "debruitage")):
        # issue #47: a block placed twice, numbered left to right; shared by a branch that has it twice: numbered
        # as in that branch ("Gradient 1" before its "Gradient 2", control round)
        base = kbase(n.key)
        p = max(n.paths, key=lambda q: sum(kbase(k) == base for k in _safe_chain(q)))
        return block_title(p, n.key)
    if n.key == "sources" and hasattr(s, "session") and s.sessions:
        if len(s.sessions) == 1:
            return s.sessions[0]["name"] or _("Session")
        if getattr(s, "stack_mode", "together") == "together":
            return _("All nights")
    return block_title(n.paths[0] if n.paths else None, n.key)


def review_title(key: str) -> str:
    """The name of a block in the texts about a pause (the output of a workflow is just "Output" there)."""
    return _("Output") if key == "post" else block_title(None, key)


def _safe_chain(p) -> list[str]:
    try:
        return chain(p) if getattr(p, "model", None) is not None else []
    except (KeyError, ValueError, AttributeError):
        return []


def chain(p) -> list[str]:
    """The block keys of a workflow, in order (the frames excluded, its Output last); a workflow pulled to the post
    from a block stops there, then has its output."""
    m = p.model
    return list(m.display_keys(p) if hasattr(m, "display_keys") else m.block_keys(p))


# ------------------------------------------------------------------ block-level answers over a model
def stages_of(s, p, key: str) -> list[str]:
    """The engine stages of this block in the workflow's chain; a session's block ("calibration@2"), that session's
    instances (issue #43)."""
    allst = s.all_stages(p)
    k, _at, sid = key.partition("@")
    k, _t, num = k.partition("~")                     # a graph's later node (issue #47): its own stage
    return [x for x in (f"{st}@{sid}" if sid else f"{st}~{num}" if num else st for st in BY_KEY[k]["stages"])
            if x in allst]


def run_stages(s, p, key: str) -> list[str]:
    """What Run to here runs for this block (Selection: Registration; a Crop after an Image: the Image, which reads
    its zone)."""
    if kbase(key) == "crop" and "register" not in s.all_stages(p) and "image" in s.all_stages(p):
        return ["image"]
    return BY_KEY[kbase(key)].get("run") or stages_of(s, p, key)


def block_state(s, p, key: str) -> str:
    """The state of a block in one workflow: the worst of its stages (Selection follows Registration)."""
    st = run_stages(s, p, key)
    if not st:
        return "done"
    states = {s.state(p, x) for x in st}
    return next((w for w in STATE_ORDER if w in states), "pending")


def block_fallback(s, p, key: str) -> list[str]:
    """Why the stages of a block, done, took their declared fallback in one workflow (core/stage.Context.fallback: the
    engine's words, each once); [] when they did their usual work."""
    info = getattr(s, "state_info", None)
    out: list[str] = []
    for x in run_stages(s, p, key) if info is not None else ():
        st = info(p, x)
        why = getattr(st, "fallback", "") if st is not None and st.state == "done" else ""
        if why and why not in out:
            out.append(why)
    return out


def block_flux(s, p, key: str) -> bool:
    """Whether the done stages of a block took the filters' header calibration (api.StageState.flux_calibrated)."""
    info = getattr(s, "state_info", None)
    return info is not None and any(getattr(info(p, x), "flux_calibrated", False) for x in run_stages(s, p, key))


def block_per_filter(s, p, key: str) -> bool:
    """Whether the done stages of a block came after a combination whose colours are per filter, and so balanced
    nothing (api.StageState.per_filter)."""
    info = getattr(s, "state_info", None)
    return info is not None and any(getattr(info(p, x), "per_filter", False) for x in run_stages(s, p, key))


def block_earlier(s, p, key: str, stages=None) -> list[tuple[str, str]]:
    """The (from, to) of the stages of a block whose done result, in one workflow, was computed with an earlier version
    of their method than today's code (api.StageState.earlier), each once; [] when its results are today's. A fact of
    the results: the block stays "Up to date" and the blocks after it read them. ``stages``: the block's stages when
    they are not its key's (a session's Calibration)."""
    info = getattr(s, "state_info", None)
    out: list[tuple[str, str]] = []
    for x in (run_stages(s, p, key) if stages is None else stages) if info is not None else ():
        st = info(p, x)
        ev = getattr(st, "earlier", None) if st is not None and st.state == "done" else None
        if ev and tuple(ev) not in out:
            out.append(tuple(ev))
    return out


#: the blocks with no result of a method of their own: never "of an earlier version"
NO_EARLIER = ("session", "post", "combine_layers")


def node_earlier(s, node, kind: str = "") -> list[tuple[str, str]]:
    """The (from, to) versions of the stages of a block of the map computed with an earlier version of their method,
    over all its workflows; [] for a block cut or greyed, or with no result of its own. The one place that decides
    it: the graph's amber state, the panel's line and chip and the status bar's count all read this."""
    if getattr(node, "cut", False) or getattr(node, "grey", ""):
        return []
    if (kind or node.key) in NO_EARLIER:
        return []
    found: list = []
    for q in node.paths:
        own = s.block_map.session_stages(q, node.sid) if node.key == "calibration" and node.sid is not None else None
        found += [v for v in block_earlier(s, q, node.ref, own) if v not in found]
    return found


def earlier_nodes_of(s, pids) -> list:
    """What Post offers to recompute under a layer it cannot read: in each of these workflows, the last block of its
    chain whose result is of an earlier version of its method (``node_earlier``), the one whose result the layer reads;
    recomputing it computes again what is made from it, and not the blocks before it, which the layer does not read.
    In the graph's order, each block once."""
    want = set(pids)
    try:
        bm = s.block_map
        last: dict = {}
        for n in bm.nodes:
            if bm.state(n) == "done" and node_earlier(s, n):
                for q in n.paths:
                    if getattr(q, "pid", None) in want:
                        last[q.pid] = n
        return [n for n in bm.nodes if any(n is x for x in last.values())]
    except (KeyError, ValueError, AttributeError, IndexError, TypeError):
        return []


def earlier_blocks(s) -> int:
    """How many blocks of the project are up to date with a result of an earlier version of their method."""
    try:
        bm = s.block_map
        return sum(1 for n in bm.nodes if bm.state(n) == "done" and node_earlier(s, n))
    except (KeyError, ValueError, AttributeError, IndexError, TypeError):
        return 0


def _version_number(v: str) -> str:
    """A version as the user reads it: "4-9b974a78cb" (the number, then the hash of the network file a stage
    computes with) is "4"; the hash stays in the result's manifest."""
    n, _sep, rest = str(v).partition("-")
    return n if rest and all(c in "0123456789abcdef" for c in rest) else str(v)


def _version_pair(a, b) -> str:
    na, nb = _version_number(a), _version_number(b)
    if na == nb and str(a) != str(b):                   # the same number, another network file
        return _("{version}, new network file").format(version=nb)
    return f"{na} -> {nb}"


def earlier_words(earlier) -> str:
    """"Computed with an earlier version (5 -> 6)": the one line a block says of it (its tooltip, its panel)."""
    pairs = list(dict.fromkeys(_version_pair(a, b) for a, b in earlier or ()))
    return _("Computed with an earlier version ({versions})").format(versions=", ".join(pairs)) if pairs else ""


#: the command of a block whose result is of an earlier version (its menu, its panel)
RECOMPUTE = "Recompute"
RECOMPUTE_TIP = ("Computes this block again with the current version of its method, then the blocks after it. Its "
                 "result of the earlier version stays valid until then: nothing is recomputed unless you ask.")


def block_seconds(s, p, key: str) -> float:
    return sum(s.seconds(x, p) for x in stages_of(s, p, key))


def fmt_int(n) -> str:
    return f"{int(n):,}".replace(",", " ")


def drizzle_auto(s, p) -> bool:
    """Whether the Stacking's drizzle scale is the engine's automatic one and not known yet (the frames are not aligned):
    the block says "auto", never the default 1.5 the engine would then replace (GUI exploration 2: "×1,5" before the
    run, "×1" after, without any action)."""
    if "scale" in (p.params.get("stack") or {}) or not hasattr(s, "param_info"):
        return False
    info = s.param_info(p, "stack", "scale")
    return info is None or (info.origin != "user" and not info.suggestion_known)


def method_summary(s, p, key: str) -> str:
    from .model import method_of, methods_of
    m = method_of(p, key)                       # "fond~2": its own node's method (round 3)
    return _(next(x["short"] for x in methods_of(kbase(key)) if x["key"] == m))


@dataclass
class Node:
    key: str                                   # step key, or "sources" / "final"
    paths: list = field(default_factory=list)  # the workflows going through this block
    parent: Node | None = None
    children: list = field(default_factory=list)
    col: int = 0
    y: float = 0.0
    w: float = 0.0                             # its width in the graph (the column's)
    lid: int | None = None                     # a Stars and background block: its layer in Post
    sides: tuple | None = None                 # a Combine layers block: what its wires give it, (its Background's
    #                                            workflow, "starless" | "output", its Stars' workflow or None, "stars" |
    #                                            "output"): the block alone, whatever its layer of Post
    handle: bool = False                       # the Stars block of a workflow whose Output block it holds (#17)
    sid: int | None = None                     # a Session block, or a session's Calibration block: its session
    cut: bool = False                          # cut by the user in its workflows (issue #43)
    grey: str = ""                             # why it cannot run (a cut before it), translated; "" when it can
    broken: str = ""                           # why it cannot run at all (a fusion's channel gone...): circled in red
    slot: int = -1                             # an image block: its rank among its workflow's image blocks (#47); a
    #                                            combination: its rank among the combinations it reads (#165)
    h: float = 0.0                             # its height when it is not the standard one (a join with many inputs)
    after: int = -1                            # a Stars/background after a combination: that combination's rank (#165)
    waits: str = ""                            # a join with an input to wire (or inputs not on one grid): why, translated;
    #                                            the block is greyed, left out of the runs with what follows, never red
    num: int = 0                               # a Combine layers block among several, or a frame block among those
    #                                            placed in parallel: its number (control round)
    _bk: object = None

    @property
    def ref(self) -> str:
        """The key the views select the block by: its key, with its session ("calibration@2")."""
        return f"{self.key}@{self.sid}" if self.sid is not None else self.key

    @property
    def shared(self) -> bool:
        return len(self.paths) > 1


# ------------------------------------------------------------------ the blocks of a stored graph
#: the views' key of a graph block kind that is not an engine node of its own name (the others: ``ENGINE_BLOCK``)
VIEW_OF_KIND = {"session": "session", "calibration": "calibration", "image": "image", "combine": "fusion",
                "combine_layers": "composition", "post": "final"}


def view_key(kind: str, name: str = "") -> str:
    """The views' key of a graph block: from the engine's node name it compiles to ("gradient~2" -> "fond~2"), else from
    its kind."""
    if kind in VIEW_OF_KIND:
        return VIEW_OF_KIND[kind]
    base, sep, n = (name or kind).partition("~")
    return ENGINE_BLOCK.get(base, base) + (f"~{n}" if sep else "")


#: the longest settings line a block's tooltip or line carries
LINE_MAX = 120


def value_words(name: str, v) -> str | None:
    """A setting's value as a block line or a tooltip may say it, one source with the Gradient panel's header: a list,
    a dict, an array or a long string is never printed raw, it is said by its count with its own words when they exist
    ("307 samples", "exclusions"), else None (the setting is left out)."""
    if isinstance(v, (str, bytes)):
        return str(v) if len(v) <= 40 else None
    if isinstance(v, (list, tuple, dict, set)) or hasattr(v, "shape"):
        n = len(v)
        if name == "sample_points":
            return _("{n} samples").format(n=n) if n else None
        if name.startswith("exclude_"):
            return _("exclusions") if n else None
        return None
    return None


def variant_diff(g, bid) -> str:
    """The first block of a variant: the engine's settings stored on it that differ from its original's block
    ("Surface degree 3"), "" for any other block (its method is the line itself)."""
    from ..graphcore.model import Index
    try:
        ix = Index(g)
        rid = ix.row_of.get(bid)
        r = ix.row[rid] if rid else None
        if r is None or not r.fork or not r.blocks or r.blocks[0] != bid:
            return ""
        par = ix.effective(r.fork[0])
        tail = par[par.index(r.fork[1]) + 1:]
        a = g.blocks[tail[0]] if tail else None
    except (KeyError, ValueError, IndexError, AttributeError):
        return ""
    if a is None or a.kind != g.blocks[bid].kind:
        return ""
    from .. import texts
    from ..graphcore.rules import _param_default
    from .i18n import language
    from .settings import fmt
    mine, theirs = getattr(g.blocks[bid], "params", None) or {}, getattr(a, "params", None) or {}
    out = []
    for stage, kv in mine.items():
        for name, v in (kv or {}).items():
            have = theirs.get(stage) or {}
            if (have[name] != v) if name in have else (v != _param_default(stage, name, v)):
                try:
                    label = texts.param_label(stage.partition("@")[0].partition("~")[0], name, language())
                except (KeyError, ValueError, TypeError):
                    label = name.replace("_", " ")
                if isinstance(v, (list, tuple, dict, set)) or hasattr(v, "shape") or \
                        (isinstance(v, str) and len(v) > 40):
                    words = value_words(name, v)
                    if words:
                        out.append(words)           # said by its count with its own words, never raw
                    continue
                val = texts.choice_label(v, language()) if isinstance(v, str) else fmt(v)
                out.append(f"{label} {val}")
    line = ", ".join(out[:2]) + (" …" if len(out) > 2 else "")
    return line if len(line) <= LINE_MAX else line[:LINE_MAX - 2].rstrip() + " …"


class BlockMap:
    """The blocks of a stored graph as the run, Inspect, the Report and the panel know them: one ``Node`` per block id,
    over the workflows it is compiled into (``compiled.map``: {block id: [(workflow id, node name)]}, given by
    ``graphcore.compile.compile_into``). ``model`` gives the workflows (``paths``, each with its ``pid``) and, when it
    has them, the run answers (``all_stages``, ``state``); ``graph`` is the stored graph (block kinds, nights).

    ``node(block id)``, ``node_of(path, view key)``, ``nodes`` (the graph's block order), ``address(block id)`` ->
    (workflow id, view key) the selection mirrors to, ``state(node)`` (the worst over its workflows), ``summary``."""

    def __init__(self, compiled, model, graph=None):
        self.compiled, self.model, self.graph = compiled, model, graph
        paths = {getattr(p, "pid", None): p for p in getattr(model, "paths", None) or []}
        blocks = getattr(graph, "blocks", None) or {}
        separate = graph is not None and not getattr(graph, "calibrate_together", True)
        # a Calibration is a session's own block ("calibration@1") only when the model calibrates that session on its
        # own (two or more sessions in the per-session mode): its strip and its panels select it so. A project of one
        # session saved in that mode drew "calibration@1" while Inspect asked "calibration": the page stayed blank
        own = getattr(model, "separate_sessions", None)
        own = set(own() or []) if callable(own) else None
        self._nodes: dict[str, Node] = {}
        self._ids: dict[int, str] = {}
        self._by_path: dict[tuple, Node] = {}
        for bid, pairs in (getattr(compiled, "map", None) or {}).items():
            blk = blocks.get(bid)
            kind = blk.kind if blk is not None else ""
            name = pairs[0][1] if pairs else ""
            key = view_key(kind or name, name)
            sid = None
            if blk is not None and (kind == "session" or (kind == "calibration" and separate and (
                    own is None or getattr(blk, "sid", None) in own))):
                sid = getattr(blk, "sid", None)
            n = Node(key, [paths[w] for w, _n in pairs if w in paths], sid=sid, cut=bool(getattr(blk, "off", False)))
            self._nodes[bid] = n
            self._ids[id(n)] = bid
            for w, _n in pairs:
                self._by_path.setdefault((w, n.ref), n)
        self._paths = paths
        self._layers(blocks)
        self._last_nodes()
        for bid, n in self._nodes.items():
            n.grey = self._grey(bid, n)

    # ------------------------------------------------------------------ what a node says beside its key (the panel's)
    def _grey(self, bid, n) -> str:
        """Why a block cannot run (a block before it switched off or missing), in today's words: the model's reason
        over the compiled workflows, else the graph core's; "" for one that can."""
        if n.cut or not n.paths or n.key in ("session", "calibration", "image", "fusion", "composition"):
            return ""
        why = getattr(self.model, "greyed_reason", None)
        if why is not None:
            try:
                return next((w for q in n.paths if (w := why(q, n.ref))), "")
            except Exception:  # noqa: BLE001 - a workflow the model cannot judge now: the core's word
                pass
        if self.graph is None:
            return ""
        try:
            from ..graphcore import api
            return api.greyed(self.graph, bid, _) or ""
        except Exception:  # noqa: BLE001 - nothing to say rather than a wrong reason
            return ""

    def _mark(self, n):
        """The marks that follow the disk and the runs (a session's or an image's file not readable, a combination's
        input to wire, the data of the sky missing), read again each time a node is asked for."""
        if n is None or not n.paths:
            return n
        m = self.model

        def first(f, *args):
            if f is None:
                return ""
            try:
                return next((w for q in n.paths if (w := f(q, *args))), "")
            except Exception:  # noqa: BLE001 - a mark is a word of the panel: never a failure
                return ""
        try:
            if n.key == "session" and n.sid is not None and hasattr(m, "session_problem"):
                n.broken = m.session_problem(n.sid) or ""
            elif n.key == "image":
                n.broken = first(getattr(m, "image_problem", None))
            elif n.key == "fusion":
                n.broken = first(getattr(m, "fusion_problem", None))
                n.waits = first(getattr(m, "wiring_reason", None), "fusion") or \
                    first(getattr(m, "fusion_waiting", None))
            elif n.key == "align_on":
                n.waits = first(getattr(m, "wiring_reason", None), "align_on")
        except Exception:  # noqa: BLE001 - the same
            pass
        return n

    def _layers(self, blocks):
        """A node for each Combine layers block: over the workflow whose images it combines, with ITS layer of Post
        (``lid``): the layer of the shown version whose starless side and stars side are the blocks wired into it,
        each layer given to one block, in the graph's order; numbered when a workflow has several."""
        g = self.graph
        if g is None:
            return
        cmap = getattr(self.compiled, "map", None) or {}
        try:
            layers = [x for x in (self.model.post_layers() if hasattr(self.model, "post_layers") else [])
                      if x.get("kind") == "workflow" and x.get("part") == "combined"]
        except Exception:  # noqa: BLE001 - Post not readable now: the blocks without their layer
            layers = []
        taken = set()
        mine: dict = {}

        def side(w):
            if w is None:
                return set(), None
            wids = {x for x, _n in cmap.get(w.src[0], [])}
            port = str(w.src[1])
            return wids, ("starless" if port == "Starless" else "stars" if port == "Stars only" else "output")
        for bid, blk in blocks.items():
            if blk.kind != "combine_layers":
                continue
            ins = {str(w.dst[1]): w for w in getattr(g, "wires", []) if w.dst[0] == bid and getattr(w, "active", True)}
            back, star = ins.get("Background"), ins.get("Stars")
            bw, bimg = side(back)
            sw, simg = side(star)
            lay = None
            for x in layers:
                if id(x) in taken or x.get("pid") not in bw:
                    continue
                if (x.get("starless") or "starless") != ("output" if bimg == "output" else "starless"):
                    continue
                if star is not None and (x.get("stars_pid", x.get("pid")) not in sw or
                                         (x.get("stars_image") or "stars") != ("output" if simg == "output" else "stars")):
                    continue
                lay = x
                break
            if lay is not None:
                taken.add(id(lay))
            pid = lay.get("pid") if lay is not None else next(iter(sorted(bw)), None)
            q = self._paths.get(pid)
            missing = [w for w, a in (("Starless image", back), ("Stars", star)) if a is None]   # the rows' words
            spid = lay.get("stars_pid", lay.get("pid")) if lay is not None else next(iter(sorted(sw)), None)
            n = Node("composition", [q] if q is not None else [], lid=lay.get("id") if lay is not None else None,
                     waits=_("{names} to wire").format(names=", ".join(_(x) for x in missing)) if missing else "",
                     sides=(pid, "output" if bimg == "output" else "starless", spid,
                            "output" if simg == "output" else "stars") if pid is not None else None)
            self._nodes[bid] = n
            self._ids[id(n)] = bid
            if q is not None:
                mine.setdefault(q.pid, []).append((n, lay))
        for group in mine.values():                       # several of one workflow: each its layer's number
            if len(group) > 1:
                for i, (n, lay) in enumerate(group):
                    tail = str((lay or {}).get("name") or "").rpartition(" ")[2]
                    n.num = int(tail) if tail.isdigit() else 1     # the first one, unnumbered in Post

    @property
    def nodes(self) -> list:
        """Every block's node, in the graph's block order."""
        return list(self._nodes.values())

    def node(self, block: str):
        return self._mark(self._nodes.get(block))

    def align_node(self, row_id: str):
        """The Align on of a row (a setting of the row, no block of the graph: its badge on the graph opens it): over
        the workflows of the block it follows (the row's Stacking or Image); None for a row that has none."""
        g = self.graph
        row = next((r for r in getattr(g, "rows", None) or [] if r.id == row_id), None)
        if row is None or not row.align:
            return None
        head = next((b for b in row.blocks if b in g.blocks and g.blocks[b].kind in ("stacking", "image")), None)
        pairs = (getattr(self.compiled, "map", None) or {}).get(head, []) if head is not None else []
        n = Node("align_on", [self._paths[w] for w, _n in pairs if w in self._paths], cut=bool(row.align.get("off")))
        return self._mark(n)

    def block_of(self, node) -> str | None:
        """The block id of one of these nodes."""
        return self._ids.get(id(node))

    def address(self, block: str):
        """(workflow id, view key) of a block: what the Inspect strip and the run window select it by; None for a block
        no workflow goes through (a Post, a row being built)."""
        pairs = (getattr(self.compiled, "map", None) or {}).get(block)
        n = self._nodes.get(block)
        if not pairs or n is None:
            return None
        return pairs[0][0], n.ref

    # ------------------------------------------------------------------ what today's blocks.Graph answered
    @property
    def root(self) -> Node:
        """The frames of every workflow of frames ("sources"), as Inspect's strip and the panel name them."""
        if getattr(self, "_root", None) is None:
            self._root = Node("sources", [p for p in getattr(self.model, "paths", None) or []
                                         if getattr(p, "source", None) is None])
        return self._root

    @property
    def final(self) -> Node:
        """Post, over every workflow."""
        if getattr(self, "_final", None) is None:
            self._final = Node("final", list(getattr(self.model, "paths", None) or []))
        return self._final

    @property
    def sessions(self) -> list:
        """(Session node, its Calibration node) of each session calibrated on its own (per-session mode), once per
        session: Inspect's strip shows them before the chain."""
        if getattr(self, "_sessions", None) is not None:
            return self._sessions
        out, seen = [], set()
        g = self.graph
        separate = getattr(self.model, "separate_sessions", lambda: [])()
        if g is not None and separate:
            for r in getattr(g, "rows", []):
                for s, c in getattr(r, "nights", []) or []:
                    sn, cn = self._nodes.get(s), self._nodes.get(c)
                    if sn is None or cn is None or sn.sid in seen or sn.sid not in separate:
                        continue
                    seen.add(sn.sid)
                    out.append((sn, cn))
        self._sessions = out
        return out

    def _last_nodes(self) -> dict:
        """{workflow id: the node of its last block} (the block that holds its Output: today's ``node_of(p, "post")``)."""
        if getattr(self, "_last", None) is not None:
            return self._last
        out = {}
        chain_of = getattr(self.model, "_chain", None)
        for p in getattr(self.model, "paths", None) or []:
            ids = []
            if chain_of is not None:
                try:
                    ids = list(chain_of(p.pid))
                except Exception:  # noqa: BLE001 - a workflow the graph does not hold: no last block
                    ids = []
            nodes = [self._nodes[b] for b in ids if b in self._nodes and self._nodes[b].key not in ("session",)]
            if nodes:
                out[p.pid] = nodes[-1]
                if len(nodes[-1].paths) == 1:
                    nodes[-1].handle = True
        self._last = out
        return out

    def node_of(self, p, key: str, lid: int | None = None):
        """The node of a view key in one workflow ("fond~2", "calibration@3"), or None; "sources" and "final" give the
        frames' and Post's nodes, "post" the block that holds the workflow's Output (its last block), "composition"
        a Combine layers node over the workflow (its layer ``lid``)."""
        if key == "sources":
            return self.root
        if key == "final":
            return self.final
        pid = getattr(p, "pid", p)
        if key == "post":
            return self._last_nodes().get(pid)
        if key == "composition":
            mine = [n for n in self._nodes.values() if n.key == "composition" and n.paths and n.paths[0].pid == pid]
            n = next((n for n in mine if n.lid == lid), mine[0] if mine else None)
            if n is not None:
                return n
            q = self._paths.get(pid)
            return Node("composition", [q], lid=lid) if q is not None else None
        n = self._by_path.get((pid, key))
        if n is None and "@" in key:                  # a session's block drawn for another workflow of that night
            k, _at, sid = key.partition("@")
            n = next((x for x in self._nodes.values() if x.key == k and str(x.sid) == sid), None)
        return self._mark(n)

    def _post(self):
        """Post's layers as Post will have them, top first ((name, workflow id or None)), and the workflows whose Output
        image is one of them (today's ``blocks.Graph.post_layers`` and ``to_post``). Read anew each time: Post changes
        without the graph changing."""
        m = self.model
        out, to_post = [], set()
        paths = list(getattr(m, "paths", None) or [])
        layers = list(m.post_layers()) if hasattr(m, "post_layers") else []
        have = {lay.get("pid") for lay in layers if lay.get("kind") == "workflow"}
        feeds = getattr(m, "feeds_fusion", None)
        removed = getattr(m, "post_removed", lambda: set())()
        gives = getattr(m, "gives_post", lambda q: True)
        from .names import neutral
        try:
            from .model import POST_PART_NAMES
        except Exception:  # noqa: BLE001 - without the model's module: the part's own word
            POST_PART_NAMES = {"combined": "Combine layers"}
        for p in paths:                               # a workflow with no layer yet: the one Post will give it
            opts = getattr(p, "opts", None) or {}
            default = "combined" if opts.get("etoiles") == "retirer" else None
            if p.pid not in have and ((p.pid, default) not in removed or getattr(p, "end", None)) and \
                    not (feeds is not None and feeds(p)) and gives(p):
                stars = opts.get("etoiles") == "retirer" and self.node_of(p, "etoiles") is not None
                layers.insert(0, {"kind": "workflow", "pid": p.pid, "part": "combined" if stars else None, "id": None,
                                  "name": neutral(p.name) + (" · " + POST_PART_NAMES["combined"] if stars else "")})
        for lay in layers:
            if lay.get("kind") == "image":
                out.append((str(lay.get("name") or "?"), None))
            if lay.get("kind") != "workflow":
                continue
            p = next((q for q in paths if q.pid == lay.get("pid")), None)
            if p is None:
                continue
            out.append((str(lay.get("name") or p.name), p.pid))
            if lay.get("part") is None:
                to_post.add(p.pid)
        return out, to_post

    def post_line(self) -> str:
        """The Post block's line: Post's layers as Post will list them (a workflow's several layers, an image's own
        layer counted too)."""
        n = len(self.post_layers)
        return _("no layer") if n == 0 else _("1 layer") if n == 1 else _("{n} layers").format(n=n)

    @property
    def post_layers(self) -> list:
        """The layers of Post, top first: (name as saved, workflow id or None for an image sent from Inspect)."""
        return self._post()[0]

    @property
    def to_post(self) -> set:
        """The workflows whose Output image is a layer of Post."""
        return self._post()[1]

    def session_stages(self, p, sid) -> list:
        """The stages of a session's Calibration in a workflow: its instances, or the workflow's own when it stacks
        that session alone (one filter's)."""
        inst = [f"inventory@{sid}", f"calibrate@{sid}"]
        allst = self.model.all_stages(p) if hasattr(self.model, "all_stages") else []
        return inst if any(x in allst for x in inst) else ["inventory", "calibrate"]

    def state(self, node) -> str:
        """done | pending | stale | running | failed | interrupted | skipped: the worst over the workflows going through
        the block (today's ``blocks.Graph.state``); "done" for a block of no workflow without run answers. The run in
        progress (the model's ``run_track``) has the last word while it computes the block, and after a stop for a
        block the engine left no trace of (stopped before its folder was made): it says "Not computed yet" no more."""
        st = self._engine_state(node)
        if st in ("running", "interrupted", "failed", "done") or node is None or node.key in ("sources", "final",
                                                                                            "session"):
            return st
        t = getattr(self.model, "run_track", None)
        jobs = run_jobs(t, node) if t is not None else []
        if not jobs:
            return st
        if t.running and any(j.state == "running" for j in jobs):
            return "running"
        if t.finished and st in ("pending", "stale") and any(j.state == "interrupted" and self._current(j, node)
                                                             for j in jobs):
            return "interrupted"
        return st

    def _current(self, job, node) -> bool:
        """Whether a job of a run computes what the block is keyed by now (an edit since the run makes it another)."""
        info = getattr(self.model, "state_info", None)
        for p in node.paths:
            if info is not None and p.pid in job.wf:
                got = info(p, job.stage)
                if got is not None and getattr(got, "key", None) == job.key:
                    return True
        return False

    def progress(self, node) -> float | None:
        """How far a block that runs is, as its row in the run window says it (0 to 1), or None when nothing of it runs
        or the run does not say."""
        t = getattr(self.model, "run_track", None)
        if t is None or not t.running:
            return None
        jobs = run_jobs(t, node)
        if not any(j.state == "running" for j in jobs):
            return None
        try:
            return float(t.progress(jobs))
        except (AttributeError, TypeError, ValueError, ZeroDivisionError):
            return None

    def word(self, node, st: str | None = None) -> str:
        """The block's state in a word, translated: "Running · 40 %" while it runs and the run says how far."""
        st = st or self.state(node)
        if st == "running":
            f = self.progress(node)
            if f is not None:
                return _("Running · {pct} %").format(pct=int(round(100 * f)))
        return _(STATE_WORD.get(st, ""))

    def detail(self, node, st: str | None = None) -> str:
        """What follows the word, translated, "" for none: why an Outdated block is, what the next run does with a
        stopped one (the run window's words)."""
        st = st or self.state(node)
        if st == "stale":
            return self.why(node)
        if st == "interrupted":
            return self.stopped(node)
        return ""

    def stopped(self, node) -> str:
        """What the next run does with a block stopped during a run, in the run window's words: it starts again from
        its beginning, or (Calibration, Registration) goes on from the frames already done."""
        m = self.model
        stages: list[str] = []
        t = getattr(m, "run_track", None)
        stages += [j.stage for j in run_jobs(t, node) if j.state == "interrupted"] if t is not None else []
        if not stages and hasattr(m, "state"):
            for p in node.paths:
                stages += [x for x in (self.session_stages(p, node.sid) if node.key == "calibration" and
                                       node.sid is not None else run_stages(m, p, node.ref))
                           if m.state(p, x) == "interrupted"]
        try:
            name = node_title(m, node)
        except Exception:  # noqa: BLE001 - a name the model cannot give now: the block's plain one
            name = block_title(None, node.key)
        if any(x.partition("@")[0].partition("~")[0] in RESUMES for x in stages):
            return _("Stopped during {blocks}: it goes on from the frames already done").format(blocks=name)
        return _("Stopped during {blocks}: it starts again from its beginning").format(blocks=name)

    def _engine_state(self, node) -> str:
        m = self.model
        if not hasattr(m, "all_stages") or not hasattr(m, "state"):
            return "done" if not node.paths else "pending"
        if node.key == "sources":
            return "done" if getattr(m, "sources_loaded", True) else "pending"
        if node.key == "session":
            try:
                return "done" if m.session(node.sid).lights else "pending"
            except Exception:  # noqa: BLE001 - a session gone meanwhile
                return "pending"
        if node.key == "final":
            return "done" if m.paths and all(getattr(p, "rendered", False) for p in m.paths) else "pending"
        if not node.paths:
            return "pending"
        if node.key == "calibration" and node.sid is not None:
            states = {m.state(p, x) for p in node.paths for x in self.session_stages(p, node.sid)}
            return next((w for w in STATE_ORDER if w in states), "pending")
        if node.grey or (node.cut and node.key not in ("calibration", "alignement")):
            return "skipped" if node.grey else "done"
        if node.key == "composition":                 # computed in Post from the images wired into it (the Stars
            states = self._input_states(node)         # block's, a combination's Output, another workflow's stars)
            if states is None:                        # and from the Synthetic stars on its third input: it waits
                states = {block_state(m, node.paths[0], "etoiles")}   # for them as for an input still to compute
            states |= set(self._synth_states(node))
            return next((w for w in STATE_ORDER if w in states), "pending")
        states = {block_state(m, p, node.ref) for p in node.paths}
        last = self._last_nodes()
        try:
            to_post = self.to_post
        except Exception:  # noqa: BLE001 - Post not readable now: the block's own stages
            to_post = set()
        # the Output held by the last block (#49): its image to Post is this block's too, not done until it is
        states |= {st for st in (block_state(m, p, "post") for p in node.paths
                                 if p.pid in to_post and last.get(p.pid) is node) if st != "skipped"}
        return next((w for w in STATE_ORDER if w in states), "pending")

    def _input_states(self, node) -> set[str] | None:
        """The states of the blocks wired into a Combine layers' Background and Stars inputs, "pending" for an input
        not wired yet; None without the graph. Its own workflow's Stars/background was read instead: over a
        combination's Output there is none, and the block said "Up to date" before any run."""
        bid, g = self.block_of(node), self.graph
        if bid is None or g is None:
            return None
        out = set()
        for port in ("Background", "Stars"):
            src = next((w.src[0] for w in g.wires if w.dst == [bid, port] and w.active), None)
            n = self._nodes.get(src) if src is not None else None
            out.add(self.state(n) if n is not None and n.key != "composition" else "pending")
        return out

    def _synth_states(self, node) -> list[str]:
        """The states of the Synthetic stars block wired into a Combine layers' third input, in the workflows it is
        in (a colour workflow's own, a star row's, a "· Stars" combination's): [] without one."""
        from ..graphcore.model import SYNTH_PORT
        bid, g, m = self.block_of(node), self.graph, self.model
        if bid is None or g is None:
            return []
        src = next((w.src[0] for w in g.wires if w.dst == [bid, SYNTH_PORT] and w.active), None)
        if src is None or src not in g.blocks or g.blocks[src].off:
            return []
        out = []
        for wid, _name in (getattr(self.compiled, "map", None) or {}).get(src, []):
            q = next((x for x in getattr(m, "paths", []) if x.pid == wid), None)
            if q is not None:
                out.append(block_state(m, q, "synth"))
        return out

    def why(self, node) -> str:
        """Why the block is Outdated, in a few words (the model's ``outdated_why`` of its first Outdated stage: the
        setting that changed, the block upstream where the change was made, else "an input changed"); "" when it is
        not Outdated."""
        m = self.model
        if node is None or self.state(node) != "stale" or not hasattr(m, "outdated_why"):
            return ""
        key = "etoiles" if node.key == "composition" else node.ref
        for p in node.paths:
            stages = (self.session_stages(p, node.sid) if node.key == "calibration" and node.sid is not None
                      else run_stages(m, p, key))
            last = self._last_nodes().get(p.pid) is node
            if last:
                stages = list(stages) + list(run_stages(m, p, "post"))
            for x in stages:
                if m.state(p, x) == "stale":
                    why = m.outdated_why(p, x)
                    if why:
                        return why
        return _("an input changed")

    def summary(self, node, tr=None) -> str:
        """The one line under a block's name: the stored graph's own summary of the block."""
        bid = self.block_of(node)
        if bid is None or self.graph is None:
            return ""
        from ..graphcore import api
        gone = self._gone(bid)
        if gone:
            return gone
        blk = self.graph.blocks.get(bid)
        if blk is not None and blk.kind == "post":
            return self.post_line()
        if blk is not None and blk.kind == "image" and node.paths and not blk.off:
            src = getattr(node.paths[0], "source", None) or {}     # the workflow's file (the model holds it)
            if isinstance(src, dict) and "fusion" not in src:
                if not src.get("path"):
                    return _("file to choose")
                return Path(str(src["path"])).name + ("  · " + _("stretched") if src.get("stretched") else "")
        line = api.summary(self.graph, bid, tr or _)
        diff = variant_diff(self.graph, bid)
        return f"{line} · {diff}" if diff and diff not in line else line


    def _gone(self, bid) -> str:
        """The line of a Session or a Calibration one of whose folders is not found (moved or renamed outside, its
        disk unplugged: GUI exploration 4): "darks not found" where it would count them, "" when all are there."""
        m, g = self.model, self.graph
        blk = g.blocks.get(bid)
        if blk is None or blk.kind not in ("session", "calibration") or not hasattr(m, "sessions"):
            return ""
        pairs = [(s, c) for r in g.rows for s, c in (r.nights or [])]
        sids = [g.blocks[s].sid for s, c in pairs if bid in (s, c) and s in g.blocks]
        sids = [x for x in sids if x is not None]
        try:
            gone = gone_kinds(m, set(sids)) if sids else set()
            if not gone:
                return ""
            if blk.kind == "session":
                return session_summary(m, sids[0])
            if not gone & {"darks", "flats"}:
                return ""
            n ={k: sum(int(x.get(k) or 0) for x in m.sessions if x["id"] in sids) for k in ("darks", "flats")}
            return calibration_counts(n["darks"], n["flats"], gone=gone)
        except Exception:  # noqa: BLE001 - the graph's own line rather than none
            return ""


def blocks_of(model) -> BlockMap:
    """The blocks of a project model's graph (``model.block_map``): what today's ``blocks.Graph(model)`` gave its
    readers (Post's ``coming_layers`` reads its ``post_layers``)."""
    return model.block_map
