"""Rules as data (§2): what each block takes and gives, its band and column, its needs (reasons as messages), and
the derived texts: titles, summaries, greyed reasons, wire types. Nothing here is stored.

Every text is a message (see msg.py): an English source string or (template, fields). The functions that give
text to a view (title, summary, describe...) come in two forms: `x_msg` gives the message, `x` the written text
(`tr` = the client's translation function, English when None)."""
import dataclasses
from dataclasses import dataclass

from .model import (Index, topo, in_ports, out_ports, combo_type, FILE_KINDS, FRAME_KINDS, JOIN_KINDS,
                    OPTIONAL_PORTS, SYNTH_PORT)
from . import combos
from .msg import M, say, join, typed
from ..core import workflow as wfl

ORDER = ["session", "image", "calibration", "registration", "selection", "crop", "stacking", "astrometry",
         "gradient", "deconv", "denoise", "color", "stars", "synth", "combine", "combine_layers"]
LABEL = {"session": "Session", "image": "Image", "calibration": "Calibration", "registration": "Registration",
         "selection": "Selection", "crop": "Crop", "stacking": "Stacking", "astrometry": "Astrometry",
         "gradient": "Gradient", "deconv": "Deconvolution", "denoise": "Denoise", "color": "Color",
         "stars": "Stars/background", "synth": "Synthetic stars", "combine": "Combination",
         "combine_layers": "Combine layers", "post": "Post"}
GROUP = {"session": "SOURCES", "image": "SOURCES", "calibration": "LIGHTS", "registration": "LIGHTS",
         "selection": "LIGHTS", "crop": "LIGHTS", "stacking": "LIGHTS", "astrometry": "IMAGE",
         "gradient": "IMAGE", "deconv": "IMAGE", "denoise": "IMAGE", "color": "IMAGE",
         "stars": "POST", "synth": "POST", "combine": "COMPOSITION",
         "combine_layers": "COMPOSITION"}
# fixed columns of the frame band (logical); image-band blocks start at LIN
COL = {"session": 0, "image": 0, "calibration": 1, "registration": 2, "selection": 3, "crop": 4, "stacking": 5}
LIN = 6
TAKES = {"session": "nothing", "image": "nothing", "calibration": "lights", "registration": "lights",
         "selection": "lights", "crop": "lights", "stacking": "lights", "stars": "image", "synth": "pair",
         "combine": "ports", "combine_layers": "Background + Stars", "post": "layers"}
GIVES = {"session": "lights", "calibration": "lights", "registration": "lights", "selection": "lights",
         "crop": "lights", "stacking": "image", "stars": "Starless + Stars only",
         "synth": "pair", "post": "nothing"}
OFFABLE = ("calibration", "registration", "selection", "crop", "astrometry", "gradient", "deconv",
           "denoise", "color", "synth")
FILE_LABEL = {"lights": "Lights", "darks": "Darks", "flats": "Flats", "bias": "Bias", "flat_darks": "Flat darks"}


def rank(kind):
    return ORDER.index(kind) if kind in ORDER else len(ORDER)


def off_reason(kind):
    """"" when the block can be switched off, else the greyed menu text (a message)."""
    if kind in OFFABLE:
        return ""
    return M("— {takes} → {gives}, essential", takes=TAKES.get(kind, "image"), gives=GIVES.get(kind, "image"))


# ---------------------------------------------------------------------------------------------------- settings
def S(name, kind, default, options=None, expert=False):
    return (name, kind, default, options or [], expert)


SETTINGS = {
    "image": [("Source", [S("Image file", "text", "image.tif"), S("Stretched image", "bool", False)])],
    "astrometry": [("Solving", [S("Target name", "text", ""), S("Focal length", "text", "auto (header)"),
                                S("Distortion order", "int", 3), S("Blind solve", "bool", True),
                                S("Catalog", "choice", "Gaia DR3", ["Gaia DR3"])])],
    "gradient": [("Background", [S("Method", "choice", "polynomial", ["polynomial", "RBF", "automatic"]),
                                 S("Surface degree", "int", 2), S("Samples per side", "int", 16),
                                 S("Object rejection (σ)", "float", 2.5)])],
    "denoise": [("Network", [S("Method", "choice", "pretrained network",
                               ["pretrained network", "network adapted to the image"]),
                             S("Fast pass", "bool", False)])],
    "deconv": [("Sharpness", [S("Method", "choice", "measured PSF", ["measured PSF", "network (beta)"]),
                              S("Iterations", "int", 30), S("Regularization", "float", 0.002)])],
    "color": [("Calibration", [S("White reference", "choice", "Gaia stars", ["Gaia stars", "galaxies"]),
                               S("Balance", "choice", "auto balance", ["auto balance", "chosen zone"]),
                               S("Minimum stars", "int", 50)])],
    "stars": [("Star removal", [S("Method", "choice", "neural", ["neural"])])],
    "synth": [("Stars", [S("Method", "choice", "image shape", ["image shape", "instrument PSF"]),
                         S("Star width", "text", "2.5 px")])],
    "combine": [("Combination", [S("Luminosity", "choice", "noise", ["noise", "Hα"]),
                                 S("Channel balance", "text", "99.5 %")])],
    "combine_layers": [("Layers", [S("Stars mode", "choice", "Screen", ["Screen", "Linear dodge +", "Lighten"])])],
    "post": [("Output", [S("Stretch", "choice", "Statistical engine", ["Statistical engine", "Arcsinh"]),
                         S("Linked channels", "bool", True)])],
    "calibration": [
        ("Masters", [S("Darks combination", "choice", "Mean with rejection", ["Mean with rejection", "Median"]),
                     S("Darks scaling", "bool", False)]),
        ("Cosmetic correction", [S("Hot pixels", "choice", "Persistence", ["Persistence", "Frame by frame"]),
                                 S("Cold pixels", "bool", False)]),
        ("Flats", [S("Flat defects threshold", "float", 0.3), S("Flat scale", "text", "0 px", expert=True)]),
        ("Debayering", [S("Debayer method", "choice", "RCD", ["RCD", "VNG", "Bilinear"]),
                        S("CFA pattern", "text", "From header", expert=True)])],
    "registration": [
        ("Reference", [S("Reference image", "choice", "sharpest", ["sharpest", "chosen"])]),
        ("Detected stars", [S("Detection threshold", "text", "8 σ"), S("Stars per image", "int", 2500, expert=True)]),
        ("Warp", [S("Warp model", "choice", "Automatic", ["Automatic", "Homography"]),
                  S("Framing", "choice", "Reference image", ["Reference image", "Union"])])],
    "selection": [
        ("Rule", [S("Frame selection", "choice", "all · weight ≥ 5 %",
                    ["all · weight ≥ 5 %", "k × σ filters", "thresholds"]), S("Transparency filter", "bool", True)]),
        ("Other criteria", [S("Minimum roundness", "float", 0.0), S("Keep best", "text", "100 %")])],
    "crop": [("Zone", [S("Drawn zone", "text", "whole field")])],
    "stacking": [
        ("Method", [S("Method", "choice", "Drizzle", ["Drizzle", "Standard stacking"])]),
        ("Drizzle", [S("Drizzle scale", "text", "auto"), S("Drop size", "float", 0.7),
                     S("Drizzle kernel", "text", "Square", expert=True)]),
        ("Outlier rejection", [S("Rejection threshold", "text", "3 σ"), S("Separate thresholds", "bool", False)]),
        ("Half stacks", [S("Block size", "text", "20 frames", expert=True)])],
}
#: a Synthetic stars' image wired to Combine layers' Background or Stars (refused on purpose): what to do instead, in
#: Post's words (its layer "Real stars")
SYNTH_ELSEWHERE = "Synthetic stars go into the third input. To use them alone, hide Real stars in Post."
NO_COMMON = {("registration", "Reference image"): "specific to each stack: a frame chosen in its lights"}


def defaults(kind):
    return {it[0]: it[2] for _s, items in SETTINGS.get(kind, []) for it in items}


def setting_spec(kind, key):
    for _s, items in SETTINGS.get(kind, []):
        for it in items:
            if it[0] == key:
                return it
    if kind == "combine" and key == "type":
        return ("type", "choice", combos.DEFAULT, combos.offered(), False)
    if kind in GRAPH_SETTING_KINDS and key == GRAPH_SETTINGS:
        return (GRAPH_SETTINGS, "dict", None, None, False)
    return None


#: the graph's settings of a block of the combination family, set in Inspect and kept on the block (a combination's hues
#: and intensities, a Combine layers' blend, stretch and sliders): no engine setting, so no part of any result's key. A
#: layer of Post takes a copy of them when it is made, and again by its Graph settings command (client/postfusion.py)
GRAPH_SETTINGS = "graph"
GRAPH_SETTING_KINDS = ("combine", "combine_layers")
#: the most special levels Post nests (#181): Combine layers over a combination over a combination over its filters, or
#: three combinations when no Combine layers is there. Combine layers is always last (AFTER_LAYERS), so the graph itself
#: bounds the chain; the rest is a combination of combinations of combinations, which no recipe means. A combination
#: beyond it is a fixed image (graphcore/post.mix_tree), never silent.
MAX_NEST = 3


def nestable(kind: str) -> bool:
    """Whether Post can show the image of a block of ``kind`` as the mix of what it reads, nested in the layer above
    it. A property of the kind: those of the combination family, the blocks whose settings Post copies
    (GRAPH_SETTING_KINDS), each of which has its mixer in Post (client/postfusion.MIXERS; a test ties the two), so a
    new kind of the family nests by itself and a new recipe needs nothing at all."""
    return kind in GRAPH_SETTING_KINDS


def inherited(p, kind):
    """What a block of `kind` follows when it has no own value: Common, else default."""
    d = defaults(kind)
    if kind == "combine":
        d["type"] = combos.DEFAULT
    d.update(p.common["settings"].get(kind, {}))
    return d


def effective(p, b):
    if b in p.blocks:
        blk = p.blocks[b]
        d = inherited(p, blk.kind)
        d.update(blk.settings)
        return d
    return inherited(p, b)


# ---------------------------------------------------------------------------------------------------- types
@dataclass(frozen=True)
class Img:
    frames: bool = False
    stage: int = 9          # last frame step done (-1 none, 0 calibrated, 2 aligned, 3 selected, 4 cropped); 9 = an image
    stars: str = "with"     # with / without / only / pair
    solution: bool = False
    grid: str = ""
    half: bool = False
    linear: bool = True
    denoised: bool = False
    synth: bool = False

    def but(self, **kw):
        return dataclasses.replace(self, **kw)


@dataclass
class Ev:
    out: object = None      # main output Img
    reason: object = ""     # greyed reason (a message, "" = fine)
    cat: str = ""           # "need" | "port" | "wiring" | "downstream"
    root: object = None     # block causing the greying


def outs(p, b, ev, blk=None):
    t = ev.out
    if t is None:
        return {}
    blk = blk or p.blocks[b]
    if blk.kind == "stars":
        return {"Starless": t.but(stars="without"), "Stars only": t.but(stars="only")}
    if blk.kind == "synth":
        return {SYNTH_PORT: t.but(stars="only", synth=True)}
    return {port: t for port in out_ports(blk)}


def _make(kind, t):
    """The image a block gives (its type; whether it may take its input is the engine's: chain_verdict)."""
    if kind in FRAME_KINDS:
        if not t.frames:                  # a Crop after an Image: the same image, cut
            return t
        if kind == "stacking":
            return t.but(frames=False, stage=9, half=True)
        return t.but(stage=COL[kind])
    if kind == "calibration":
        return t.but(stage=0)
    if kind == "astrometry":
        return t.but(solution=True)
    if kind == "denoise":
        return t.but(denoised=True)
    if kind == "stars":
        return t.but(stars="pair", half=False)
    if kind == "synth":
        return t.but(synth=True)
    return t


class Ctx:
    """What evaluating one block needs: its inputs (chain/night/fork) and active port wires, and what the engine
    says of the compiled graph's wiring (wiring=False: not asked; the legality of a gesture does not depend on it)."""

    def __init__(self, p, ix, wiring=True):
        self.p, self.ix = p, ix
        self.head_in, self.wires_in = {}, {}
        for r in p.rows:
            if r.nights and r.blocks:
                self.head_in[r.blocks[0]] = [c if c is not None else s for s, c in r.nights]
            if r.fork and r.blocks:
                self.head_in[r.blocks[0]] = [r.fork[1]]
            for a, b in zip(r.blocks, r.blocks[1:]):
                self.head_in[b] = [a]
            for s, c in r.nights:
                if c is not None:
                    self.head_in[c] = [s]
        for w in p.wires:
            if w.active:
                self.wires_in.setdefault(w.dst[0], []).append(w)
        self.virtual = {}                       # hypothetical blocks (fast placement judge)
        self.wiring = {}
        if wiring and any(r.align or (r.blocks and p.blocks[r.blocks[0]].kind in JOIN_KINDS) for r in p.rows):
            from .compile import engine_wiring
            self.wiring = engine_wiring(p)

    def blk(self, b):
        return self.virtual.get(b) or self.p.blocks[b]


def eval_one(c, b, info):
    """The Ev of block b from its inputs' Evs in info."""
    p, ix = c.p, c.ix
    blk = c.blk(b)
    k = blk.kind
    ev = Ev()
    if k == "session":
        rid = ix.row_of[b]
        ev.out = Img(frames=True, stage=-1, grid=rid)          # its lights as they are: a Calibration calibrates them
        return ev
    if k == "image":
        ev.out = Img(grid=ix.row_of.get(b, b), linear=not effective(p, b)["Stretched image"]
                     if b in p.blocks else not inherited(p, "image")["Stretched image"])
        return ev
    if k == "post":
        return ev
    if k in JOIN_KINDS:
        _join(c, b, blk, ev, info, c.wires_in.get(b, []))
        return ev
    up = [info[s] for s in c.head_in.get(b, []) if s in info]
    bad = next((u for u in up if u.cat), None)
    if bad is not None:
        ev.cat, ev.root = "downstream", bad.root
        return ev
    t = up[0].out if up and up[0].out is not None else None
    if t is None:
        ev.cat, ev.root = "port", b
        return ev
    if b in c.wiring:                           # the engine leaves it out until what it reads is wired (store.py)
        ev.reason, ev.cat, ev.root = c.wiring[b], "wiring", b
        return ev
    ev.out = (t.but(stage=COL[k]) if k in FRAME_KINDS and t.frames else t) if blk.off else _make(k, t)
    return ev


def evaluate(p, ix=None, wiring=True):
    """{block id: Ev} in topological order (§2: type of a wire = its attributes; greyed reasons: a join's ports, the
    engine's wiring problems, downstream). wiring=False: without the engine's wiring problems (legality only)."""
    ix = ix or Index(p)
    order = topo(p, ix, active_only=True) or list(p.blocks)
    c = Ctx(p, ix, wiring)
    info = {}
    for b in order:
        info[b] = eval_one(c, b, info)
    for b, ev in info.items():                 # downstream texts
        if ev.cat == "downstream":
            ev.reason = M("downstream of {t}", t=title_msg(p, ev.root, ix))
        elif ev.cat == "port" and not ev.reason:
            ev.reason = "no image in input"
    return info


def _join(c, b, blk, ev, info, wires):
    p = c.p
    ports = in_ports(blk)
    got = {}
    for w in wires:
        si = info.get(w.src[0])
        if si is None:
            continue
        if si.cat:
            ev.cat, ev.root = "downstream", si.root
            continue
        t = outs(p, w.src[0], si, c.blk(w.src[0])).get(w.src[1])
        if t is not None:
            got[w.dst[1]] = t
    lab = combos.title(blk) if blk.kind == "combine" else LABEL[blk.kind]
    for port in ports:
        t = got.get(port)
        if t is None:
            continue
        why = ""
        if t.frames:
            why = "Stacking is needed first"
        elif blk.kind == "combine" and not t.linear:
            why = M("no {lab} from a stretched image", lab=lab)
        elif port in ("Background", "Stars") and t.synth:         # refused on purpose: said what to do instead
            why = SYNTH_ELSEWHERE
        elif port == "Background" and t.stars != "without":
            why = "the Starless image input reads a starless image"
        elif port == "Stars" and t.stars != "only":
            why = "the Stars port needs the stars only"
        elif port == SYNTH_PORT and not t.synth:
            why = "the Synthetic stars port takes the output of a Synthetic stars block"
        elif port == SYNTH_PORT and not _synth_of_stars(c, wires, b):
            why = "these Synthetic stars read other stars than those wired to Stars"
        if why:
            ev.reason, ev.cat, ev.root, ev.out = why, "need", b, None
            return
    if ev.cat == "downstream":
        return
    vals = [got[q] for q in ports if q in got]
    missing = [q for q in ports if q not in got and q not in OPTIONAL_PORTS]
    if missing:
        ev.reason, ev.cat, ev.root = (M("{names} to wire", names=typed(", ".join(missing)))
                                      if blk.kind == "combine" else "ports to wire"), "port", b
        return
    if b in c.wiring:                           # the engine's: its inputs not on one grid
        ev.reason, ev.cat, ev.root = c.wiring[b], "wiring", b
        return
    first = vals[0]
    if blk.kind == "combine":
        ev.out = first.but(solution=all(t.solution for t in vals), half=False, synth=False,
                           denoised=all(t.denoised for t in vals))
    else:
        ev.out = first.but(stars="with", half=False, synth=False)


def _synth_of_stars(c, wires, j):
    """Whether the Synthetic stars wired into Combine layers j read the stars wired into its Stars port (the block
    that gives them, just before the Synthetic stars in its chain); True while Stars is not wired."""
    act = [w for w in wires if w.active]
    syn = next((w.src[0] for w in act if w.dst == [j, SYNTH_PORT]), None)
    real = next((w.src[0] for w in act if w.dst == [j, "Stars"]), None)
    if syn is None or real is None:
        return True
    return list(c.head_in.get(syn, [])) == [real]


def need_greyed(info):
    """Blocks greyed by a failed need (the state no operation may create)."""
    return {b: ev.reason for b, ev in info.items() if ev.cat == "need"}


# ---------------------------------------------------------------------------------------------------- texts
def title_msg(p, b, ix=None):
    ix = ix or Index(p)
    blk = p.blocks[b]
    k = blk.kind
    if k == "post":
        return "Post"
    if k == "session":
        r = ix.row[ix.row_of[b]]
        return typed(r.name if len(r.nights) == 1 else blk.name)
    if k == "calibration":
        return "Calibration"
    if k == "combine":
        t = combo_type(blk)
        names = combos.titles()

        def default_named(r):               # "S-H-O", "H-O 2"...: a name the combination was given, not the user
            base = (r.name or "").strip()
            head, _sp, tail = base.rpartition(" ")
            return base in names or (tail.isdigit() and head in names)
        r = ix.row.get(ix.row_of.get(b))
        if r is not None and r.blocks and r.blocks[0] == b and (r.name or "").strip() and not default_named(r):
            # a combination is a workflow: titled by its name ("S-H-O · Stars"), the recipe's title in it its own
            # recipe's (a block whose recipe became H-O is never titled "S-H-O · Stars")
            return typed(combos.retitled(r.name, combos.title(blk)))
        same = [r.blocks[0] for r in p.rows if r.blocks and p.blocks[r.blocks[0]].kind == "combine"
                and combo_type(p.blocks[r.blocks[0]]) == t and default_named(r)]
        n = same.index(b) + 1 if b in same else 1
        lab = combos.title(blk)
        return lab if n == 1 else M("{label} {n}", label=lab, n=n)
    if k == "combine_layers":
        same = [r.blocks[0] for r in p.rows if r.blocks and p.blocks[r.blocks[0]].kind == k]
        n = same.index(b) + 1 if b in same else 1
        return LABEL[k] if n == 1 else M("{label} {n}", label=LABEL[k], n=n)
    chain = ix.effective(ix.row_of[b]) if b in ix.row_of else [b]
    n = [p.blocks[x].kind for x in chain[:chain.index(b) + 1]].count(k)
    return LABEL[k] if n == 1 else M("{label} {n}", label=LABEL[k], n=n)


def title(p, b, ix=None, tr=None):
    return say(title_msg(p, b, ix), tr)


_COUNT = {"lights": ("{n} light", "{n} lights"), "darks": ("{n} dark", "{n} darks"),
          "flats": ("{n} flat", "{n} flats"), "bias": ("{n} bias", "{n} biases"),
          "flat_darks": ("{n} flat dark", "{n} flat darks")}


def _count(n, kind):
    one, many = _COUNT[kind]
    return M(one if n == 1 else many, n=n)


#: one file of each kind, as a sentence about files names it (``files_msg``)
FILE_ONE = {"lights": "light", "darks": "dark", "flats": "flat", "bias": "bias frame", "flat_darks": "flat dark"}


def files_msg(n, kind, one, many, **fields):
    """A sentence about ``n`` files of a kind, in the singular for one file ("1 flat added", never "1 flats added"):
    ``one`` names the file by its field {one}, ``many`` the files by {kind}; both take {n} and the other fields."""
    if n == 1:
        return M(one, n=n, one=FILE_ONE[kind], **fields)
    return M(many, n=n, kind=FILE_LABEL[kind].lower(), **fields)


def files_of(p, s, kind):
    f = p.blocks[s].files
    if kind in f:
        return "own", list(f[kind])
    if p.common["files"].get(kind):
        return "common", list(p.common["files"][kind])
    return "none", []


def mother_same(p, ix, rid):
    """True when variant rid is identical to its mother (kinds, settings, off) from its fork on."""
    r = ix.row[rid]
    par = ix.effective(r.fork[0])
    tail = par[par.index(r.fork[1]) + 1:]
    if len(tail) != len(r.blocks):
        return False
    for a, b in zip(tail, r.blocks):
        A, B = p.blocks[a], p.blocks[b]
        if A.kind != B.kind or A.off != B.off or effective(p, a) != effective(p, b):
            return False
        # its method and the engine's settings stored on it too (the night test pass: a variant made with RBF said
        # "like the mother" while its panel showed RBF)
        if getattr(A, "method", None) != getattr(B, "method", None) or own_params_differ(A, B):
            return False
    return True


def own_params_differ(A, B) -> bool:
    """Whether block B holds an engine setting of its own that its original A has not: a value A stores otherwise, or
    one A does not store that is not the setting's default (a default filled in by a later block, such as the
    catalogues' a Color added after it brings, is no difference)."""
    mine, theirs = getattr(B, "params", None) or {}, getattr(A, "params", None) or {}
    for st, kv in mine.items():
        for n, v in (kv or {}).items():
            have = theirs.get(st) or {}
            if n in have:
                if have[n] != v:
                    return True
            elif v != _param_default(st, n, v):
                return True
    return False


def _param_default(stage, name, value):
    """The engine's default of a setting (``value`` itself when it is not known: no difference is invented)."""
    try:
        from .. import texts
        spec = texts._stages()[stage.partition("@")[0].partition("~")[0]]["params"][name]
    except (KeyError, ValueError, TypeError, ImportError):
        return value
    return spec.get("default", value)


def summary_msg(p, b, info=None, ix=None):
    ix = ix or Index(p)
    info = info or evaluate(p, ix)
    blk = p.blocks[b]
    k = blk.kind
    ev = info.get(b)
    if ev and ev.reason:
        return ev.reason
    if blk.off:
        return "off: its settings still apply" if k == "selection" else "off: image passed on"
    rid = ix.row_of.get(b)
    if rid and ix.row[rid].fork and ix.row[rid].blocks[0] == b and mother_same(p, ix, rid):
        return "like the mother — change a setting"
    e = effective(p, b)
    if k == "session":
        parts = []
        for f in FILE_KINDS:
            src, paths = files_of(p, b, f)
            if f == "lights" and not paths:
                parts.append("lights to add")
            elif paths:
                parts.append(_count(len(paths), f))
        txt = join(parts)
        a = ix.row[ix.root(rid)].align if rid else None
        if a and a.get("ref") in ix.row:
            txt = join([M("on the grid of {_ref}", _ref=ix.row[a["ref"]].name), txt])
        return txt
    if k == "calibration":
        changed = [key for key, v in e.items() if v != defaults(k).get(key)]
        if not changed:
            return "standard"
        if changed == ["Darks scaling"]:
            return "darks adjusted"
        return M("{n} setting adjusted" if len(changed) == 1 else "{n} settings adjusted", n=len(changed))
    if k == "registration":
        return M("reference frame: {v}", v=e["Reference image"])
    if k == "selection":
        if ((blk.params or {}).get("stack") or {}).get("selection") == "all":
            return "all frames · none left out"
        return e["Frame selection"]
    if k == "crop":                     # the zone drawn (its engine setting: the stack's, or the Image's after an Image)
        par = blk.params or {}
        zone = (par.get("stack") or {}).get("zone") or (par.get("image") or {}).get("zone")
        if zone:
            return M("zone {w} × {h} px", w=zone[2] - zone[0], h=zone[3] - zone[1])
        return e["Drawn zone"]
    if k == "stacking":
        return stacking_msg(p, b, ix=ix)
    if k == "image":
        return join([typed(e["Image file"])] + (["stretched"] if e["Stretched image"] else []))
    if k == "astrometry":
        return M("solves the field · {cat}", cat=e["Catalog"])
    if k in ("gradient", "denoise", "deconv", "stars", "synth"):
        # the block's own engine method when it has one (Gradient 2 given "rbf": "RBF"), in the order of the choices
        engine = wfl.METHODS.get(k, ())
        spec = setting_spec(k, "Method")
        if blk.method in engine and spec and len(spec[3]) == len(engine):
            return spec[3][engine.index(blk.method)]
        return e["Method"]
    if k == "color":
        return M("{ref} · {bal}", ref=e["White reference"], bal=e["Balance"])
    if k == "combine":
        return join(combos.ports(blk), ", ")
    if k == "combine_layers":
        return M("stars in {mode}", mode=e["Stars mode"])
    if k == "post":
        n = sum(1 for w in p.wires if w.dst[0] == b)
        return "no layer" if n == 0 else ("1 layer" if n == 1 else M("{n} layers", n=n))
    return ""


#: the Classic combinations that reject nothing, as the line says them (the mean, the default, keeps its rejection)
PLAIN_COMBINATIONS = {"median": "classic · median", "maximum": "classic · maximum", "minimum": "classic · minimum",
                      "sum": "classic · sum"}


def stacking_msg(p, b, used=None, ix=None):
    """The Stacking block's line: its method, the one its last result used when it is known (``used``: "classic" |
    "drizzle", the automatic choice falls back to Classic when the frames are too few for drizzle), and how it
    combines. The engine's settings stored on the block come first (the settings panel writes them there: the night
    test pass saw "drizzle auto" under a Stacking set to Classic). A Classic combination other than the mean rejects
    nothing: no rejection is named."""
    ix = ix or Index(p)
    e = effective(p, b)
    sp = (p.blocks[b].params or {}).get("stack") or {}
    if used in ("drizzle", "classic"):
        drizzle = used == "drizzle"
    else:
        drizzle = sp["method"] == "drizzle" if sp.get("method") in ("drizzle", "classic") else e["Method"] == "Drizzle"
    scale = e["Drizzle scale"] if not isinstance(sp.get("scale"), (int, float)) else f"{float(sp['scale']):g}"
    m = M("drizzle {scale}", scale=scale) if drizzle else "classic"
    if not drizzle and sp.get("classic_combination") in PLAIN_COMBINATIONS:
        m = PLAIN_COMBINATIONS[sp["classic_combination"]]
        rejection = False
    else:
        rejection = True
    thr = e["Rejection threshold"] if not isinstance(sp.get("kappa"), (int, float)) else f"{float(sp['kappa']):g} σ"
    rid = ix.row_of.get(b)
    chain = ix.effective(rid) if rid else []
    if rid and ix.row[ix.root(rid)].nights and not any(p.blocks[x].kind == "selection" for x in chain):
        return M("{m} · {why}", m=m, why="no Selection: every frame is stacked, same weight")
    return M("{m} · rejection at {thr}", m=m, thr=thr) if rejection else m


def summary(p, b, info=None, ix=None, tr=None):
    return say(summary_msg(p, b, info, ix), tr)


def greyed(p, b, info=None, tr=None):
    info = info or evaluate(p)
    ev = info.get(b)
    return say(ev.reason, tr) if ev else ""


def describe_msg(t):
    if t is None:
        return ""
    if t.frames:
        steps = {0: "calibrated", 2: "aligned", 3: "selected", 4: "cropped"}.get(t.stage, "")
        return M("lights {step}", step=steps) if steps else "lights"
    parts = ["linear image" if t.linear else "stretched image",
             {"with": "with stars", "without": "without stars", "only": "stars only",
              "pair": "without stars + stars only"}[t.stars]]
    if t.solution:
        parts.append("astrometric solution")
    if t.half:
        parts.append("half stacks")
    if t.denoised:
        parts.append("denoised")
    return join(parts)


def describe(t, tr=None):
    return say(describe_msg(t), tr)


def wire_tip_msg(p, w, info=None):
    info = info or evaluate(p)
    ws = {x.id: x for x in p.wires}
    if w in ws:
        src, port = ws[w].src
    else:
        src, port = w[2:].split(">")[0], None
    ev = info.get(src)
    if ev is None or ev.reason or ev.out is None:
        return M("No image: {t} is greyed", t=title_msg(p, src)) if ev and ev.reason else "No image"
    t = outs(p, src, ev).get(port) if port else ev.out
    return describe_msg(t)


def wire_tip(p, w, info=None, tr=None):
    return say(wire_tip_msg(p, w, info), tr)


def stacks(p):
    return [(r.id, [(p.blocks[s].name, s, c) for s, c in r.nights]) for r in p.rows if r.nights]


def chain_blocks(p):
    return [b for r in p.rows for b in [x for n in r.nights for x in n if x is not None] + r.blocks]


def differs(p, b):
    k = p.blocks[b].kind
    same = [x for x in chain_blocks(p) if p.blocks[x].kind == k]
    if len(same) < 2:
        return False
    vals = [tuple(sorted(effective(p, x).items(), key=lambda kv: kv[0])) for x in same]
    best = max(vals, key=lambda v: (vals.count(v), -vals.index(v)))
    return vals[same.index(b)] != best


def followers(p, kind):
    if kind in FILE_KINDS:
        sess = [s for r in p.rows for s, _c in r.nights]
        return ([s for s in sess if kind not in p.blocks[s].files], [s for s in sess if kind in p.blocks[s].files])
    blocks = [x for x in chain_blocks(p) if p.blocks[x].kind == kind]
    return [x for x in blocks if not p.blocks[x].settings], [x for x in blocks if p.blocks[x].settings]


def warnings(p, scope=None):
    """What the model alone decides: [(session id, kind, message, (op, kwargs) | None)]."""
    ix = Index(p)
    sess = [s for r in p.rows for s, _c in r.nights]
    if scope in ix.row:
        mine = [s for s, _c in ix.row[scope].nights]
    elif scope in p.blocks:
        mine = [scope]
    else:
        mine = sess
    out = []
    any_flats = {s for s in sess if files_of(p, s, "flats")[1]}
    where = {}
    for s in sess:
        for f in FILE_KINDS:
            if f in p.blocks[s].files:
                for path in p.blocks[s].files[f]:
                    where.setdefault(path, []).append((s, f))
    order = {s: i for i, s in enumerate(sess)}

    def double(s, f, s2, f2):
        """A file of kind f of session s also listed as (s2, f2) by mistake. The same calibration frames in two
        sessions are a sharing, never a warning; the same lights in two sessions are said once, on the later one."""
        if (s2, f2) == (s, f):
            return False
        if s2 != s and p.blocks[s].sid is not None and p.blocks[s2].sid == p.blocks[s].sid:
            return False                         # one session drawn by two stacks (a variant of the whole stack)
        if f2 == f and s2 != s:
            return f == "lights" and order.get(s2, 0) < order.get(s, 0)
        return True
    for s in mine:
        if s not in any_flats and any_flats - {s} and files_of(p, s, "lights")[1]:     # a session with lights
            out.append((s, "flats", "No flats: the other sessions have some", None))
        for f in FILE_KINDS:
            hit, first = [], None
            for path in p.blocks[s].files.get(f, []):
                other = [(s2, f2) for s2, f2 in where.get(path, []) if double(s, f, s2, f2)]
                if other:
                    hit.append(path)
                    first = first or other[0]
            if hit:
                s2, f2 = first
                out.append((s, f, M("{n} also in {kind} of “{t}”", n=len(hit), kind=FILE_LABEL[f2],
                                    t=title_msg(p, s2, ix)),
                            ("remove_files", {"session": s, "kind": f, "paths": hit})))
    return out


def stack_light_count(p, r) -> tuple[int, int]:
    """(the distinct lights of a stack's sessions, how many of them are listed in two sessions or more): the engine
    reads each file once, so the same night added to two sessions is not twice the frames."""
    import os
    seen: dict[str, int] = {}
    for s, _c in r.nights:
        for path in set(os.path.normcase(x.replace("\\", "/")) for x in files_of(p, s, "lights")[1]):
            seen[path] = seen.get(path, 0) + 1
    return len(seen), sum(1 for v in seen.values() if v > 1)


def card_summary_msg(p, rid, used=None):
    """A stack's card line; ``used``: the method its Stacking's last result used, when it is known (stacking_msg)."""
    ix = Index(p)
    r = ix.row[rid]
    if not r.nights:
        return ""
    n = len(r.nights)
    lights, twice = stack_light_count(p, r)
    stk = next((b for b in r.blocks if p.blocks[b].kind == "stacking"), None)
    parts = [M("{n} session" if n == 1 else "{n} sessions", n=n), _count(lights, "lights")]
    if twice:
        parts.append(M("{n} listed twice", n=twice))
    if stk:
        parts.append(_first_part(summary_msg(p, stk, ix=ix) if used is None else stacking_msg(p, stk, used, ix)))
    return join(parts)


def _first_part(m):
    """The part of a summary before its first " · " (the stacking card line keeps the method only)."""
    if isinstance(m, tuple) and m[0].startswith("{m} · "):
        return m[1]["m"]
    return m


def card_summary(p, rid, tr=None, used=None):
    return say(card_summary_msg(p, rid, used), tr)


def project_state_msg(p):
    """("none" | "partial" | "complete", message)."""
    sess = [s for r in p.rows for s, _c in r.nights]
    if not p.rows:
        return "none", "Empty project: add a Session or an Image"
    empty = [title(p, s) for s in sess if not files_of(p, s, "lights")[1]]
    grey = [b for b, ev in evaluate(p).items() if ev.cat]
    if empty:
        return "partial", M("Lights to add: {_names}", _names=", ".join(empty))
    if grey:
        return "partial", M("{n} block greyed" if len(grey) == 1 else "{n} blocks greyed", n=len(grey))
    return "complete", "Ready to run"


def project_state(p, tr=None):
    state, m = project_state_msg(p)
    return state, say(m, tr)


# ---------------------------------------------------------------------------------------------------- structure
#: the engine's sources of a row's root kind
SOURCE = {"stack": "frames", "image": "image", "stretched": "stretched", "join": "fusion"}
#: the core's own drawing rules (chain_verdict): the engine has no such rule, each is drawn by the layout
HEAD_ONLY = "{lab} is only placed at the head of a row"
FRAME_BAND = "{lab} belongs to a stack: between the Session and the Stacking"
FRAME_ORDER = "{lab}: the order is Registration, Selection, Crop, Stacking"
AFTER_LAYERS = "nothing follows Combine layers: its image is a layer of Post"


def chain_verdict(items, root, align=None, legacy=False):
    """Whether one effective chain may be kept: the engine's rules first (wfl.graph_problem on the chain compiled as
    the engine runs it: its Align on, its Output where with_output puts it; one name per node), then the core's own
    drawing rules, of order only (heads; the frame band: frame blocks in a stack, in their columns' order, before the
    image band, switched-off ones too; nothing after Combine layers, a layer of Post). Which blocks a chain must have
    (a Stacking before an image block, a Denoise before a Stars/background...) is the engine's alone: no drawing rule
    makes a block needed, nor keeps one from being removed.
    items: [(kind, off)] left to right; root: "stack" | "image" | "stretched" | "join" | "layers"; align: the Align
    on of the chain's holder (a dict) or None; legacy: a workflow made before the free graph (compiled from its
    options, which the engine checks). -> (message, BlockRefused | None); ("", None) when it may be kept."""
    src = SOURCE.get(root)
    if src and not legacy:
        nodes = []
        for k, off in items:
            if k in ("session", "calibration", "image", "post") + JOIN_KINDS:
                continue
            nodes.append(wfl.node(k, off=bool(off)))
            if k == "stacking" and align is not None:
                nodes.append(wfl.node("align_on", off=bool(align.get("off"))))
        if align is not None and src in ("image", "stretched"):
            # after the Image, or after the Crop that cuts it (the image cut, then aligned)
            at = 1 if nodes and nodes[0]["block"] == "crop" else 0
            nodes.insert(at, wfl.node("align_on", off=bool(align.get("off"))))
        kinds = [k for k, _o in items if k not in wfl.IMAGE_OPS and k not in ("image",) + JOIN_KINDS]
        dup = next((k for k in kinds if kinds.count(k) > 1), None)
        if dup is not None:                     # one name per node (Project2.validate): said first, as the reason is that
            live = sum(1 for k, off in items if k == dup and not off)        # one is there, not the rule the later blocks break
            e = wfl.BlockRefused(wfl.WHY_ONCE if live > 1 else wfl.WHY_ONCE_OFF, block=wfl.BLOCK_TITLES.get(dup, dup))
            e.block = dup
            return M(e.template, **e.fields), e
        e = wfl.graph_problem(wfl.with_output(nodes, src), src)
        if e is not None and e.template == wfl.WHY_STACK_FIRST and getattr(e, "block", "") == "output":
            # the Output is never a block on screen: the block that needs it does (as wfl.place_problem says it)
            k = next((n["block"] for n in nodes if not n["off"] and wfl.IO[n["block"]][0] == wfl.IMAGE), "output")
            e = wfl.BlockRefused(wfl.WHY_STACK_FIRST, block=wfl.BLOCK_TITLES.get(k, k))
            e.block = k
        if e is not None:
            return M(e.template, **e.fields), e
    last_frame, image_band = -1, False
    for i, (k, _off) in enumerate(items):
        lab = LABEL[k]
        if i > 0 and k in ("session", "calibration", "image", "post") + JOIN_KINDS:
            return M(HEAD_ONLY, lab=lab), None
        if k == "crop" and root in ("image", "stretched") and i == 1:
            continue                      # a Crop right after the Image: the image is cut as it is read
        if k in FRAME_KINDS:
            if root != "stack" or image_band:
                return M(FRAME_BAND, lab=lab), None
            if COL[k] <= last_frame:
                return M(FRAME_ORDER, lab=lab), None
            last_frame = COL[k]
        elif i > 0 or root == "stack":
            if root == "layers":
                return AFTER_LAYERS, None
            image_band = True             # (whether it needs a Stacking before it is the engine's: Stacking first)
    return "", None


def chain_problem(items, root, align=None, legacy=False):
    """The message of chain_verdict ("" = the chain may be kept)."""
    return chain_verdict(items, root, align, legacy)[0]


def root_kind(p, ix, rid):
    r = ix.row[ix.root(rid)]
    if r.nights or not r.blocks:
        return "stack"
    head = p.blocks[r.blocks[0]]
    if head.kind == "image":
        src = head.source
        st = bool(src.get("stretched")) if isinstance(src, dict) else bool(effective(p, head.id)["Stretched image"])
        return "stretched" if st else "image"
    if head.kind == "combine_layers":
        return "layers"
    return "join" if head.kind == "combine" or not r.all_nights else "stack"     # (a stack made before any night)


def holder_align(p, ix, chain):
    """The Align on a chain passes: that of the row holding its last Stacking (or its Image), None."""
    a = None
    for b in chain:
        if p.blocks[b].kind in ("stacking", "image"):
            a = ix.row[ix.row_of[b]].align
    return a


def items_of(p, chain):
    return [(p.blocks[b].kind, p.blocks[b].off) for b in chain]


def is_legacy(ix, rid):
    """A workflow compiled from its options whose chain is not that of its blocks (frozen until its first edit, which
    rebuilds it from its blocks): the engine checks its options, not its blocks."""
    def frozen(r):
        return bool(r.legacy and r.legacy.get("frozen"))
    return frozen(ix.row[rid]) or frozen(ix.row[ix.root(rid)])


def row_verdict(p, ix, rid):
    eff = ix.effective(rid)
    return chain_verdict(items_of(p, eff), root_kind(p, ix, rid), holder_align(p, ix, eff), is_legacy(ix, rid))


def structure(p, ix=None):
    """Problems of the stricter structural validator (empty = fine): every row's effective chain obeys
    chain_verdict, and nothing follows Post (Post is in no row). -> [message]."""
    ix = ix or Index(p)
    out = []
    for r in p.rows:
        why = row_verdict(p, ix, r.id)[0]
        if why:
            out.append(M("“{_row}”: {why}", _row=r.name, why=why))
    return out
