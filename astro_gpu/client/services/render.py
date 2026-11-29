"""The render worker of Post: the engine's layers, the composition and the export, off the GUI thread.

* ``LayerSource`` is the ``postengine.Provider`` on the engine: a workflow's Output block folder (or its Stars block
  folder, for the starless image, the stars alone and the two recombined) rendered by a ``LayerService``
  (render/layers.py) with a base and slider positions, on the canvas every layer covers. The release render, the 100 %
  region and the export are the engine's own renderings; nothing here changes a pixel of them. It also renders the
  image layers: a stage result's linear image (an array, a file, or a function giving one, registered under its key;
  else found from the key by ``image_resolver``), stretched by the simple rendering (render/simple.py).
* ``Renderer`` runs a request (a draft while a slider moves, the screen at 1/2 - first the 1/4 when ``refine`` -, a
  region at full resolution, the before image, the thumbnails) and an export. ``RenderWorker`` is the thread that owns
  one: requests are coalesced by lane, the newest of a lane wins, and a request being computed is abandoned at its next
  checkpoint (between two layers, or two stages of the engine) when a newer one arrives.
* The device: a GPU that no run is using, else the CPU; a GPU out-of-memory error renders again on the CPU, with a note.

    w = RenderWorker(project)
    w.rendered.connect(on_result)
    w.request(Request(kind="half", layers=snapshot(layers), level=1))
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PySide6.QtCore import QObject, Signal

from ..i18n import _
from ..postengine import (
    ALIGN,
    FUSION,
    Canvas,
    Composer,
    Provider,
    Superseded,
    Unreadable,
    crop_within,
    export_box,
    side_layers,
    has_synth,
    is_group,
    is_pixel,
    only_layer,
    source_id,
    sub_layer,
    sub_role,
    subs_of,
    thumb_of,
)

#: the stage of a workflow's layer: its Output block's image, and its Stars block's images (``postengine.source_id``:
#: the workflow's id, or ("stars", id))
OUTPUT_STAGE, STARS_STAGE, SYNTH_STAGE = "render_simple", "star_removal", "synth_stars"
#: the time budgets of a request, in seconds
BUDGET = {"draft": 0.15, "half": 1.0, "region": 2.0}
DRAFT_LEVEL, HALF_LEVEL = 2, 1
#: the screen's picture is rendered at the size it is shown (``screen_level``), on a scale of eighths of a halving:
#: at most 9 % more pixels each way than the screen shows, and the same level for small changes of the window
LEVEL_STEPS = 8
#: the draft's level on the CPU: an eighth of the image (the nebula of a 6000-pixel image in about 0.3 s)
CPU_DRAFT_LEVEL = 3


def screen_level(scale: float) -> float:
    """The level of the screen's picture for a view showing the canvas at ``scale`` (the screen's pixels per canvas
    pixel): the finest step of ``LEVEL_STEPS`` whose picture has at least the pixels shown, never finer than the half
    (zoomed in further, the visible region comes at full resolution). A 27 Mpx image fitted in a 2560 x 1440 window:
    2.9 Mpx, where the half was 6.8 Mpx."""
    if scale <= 0 or scale >= 0.5:
        return HALF_LEVEL
    lv = math.floor(math.log2(1.0 / scale) * LEVEL_STEPS + 1e-9) / LEVEL_STEPS
    return max(float(HALF_LEVEL), lv)


def _reduction(r: float, level: float) -> int:
    """The whole-number reduction a stage result is rendered at for a level's reduction ``r`` (then resized to the
    level's size): the nearest at a power of two (as always); between two, the finer one (the picture is reduced to
    its size, never enlarged)."""
    if level <= 0:
        return 1
    if float(level).is_integer():
        return max(1, int(round(r)))
    return max(1, int(r + 1e-6))
#: the main arrays of the stage results an image layer's key can name without its file (``store_image_resolver``)
STAGE_IMAGES = {"stack": "drz_full", "denoise": "n2n_full", "render_simple": "lin", "star_removal": "starless",
                "color": None}
NOTE_CPU_TEXT = "GPU memory full: rendered on the CPU"


# ---------------------------------------------------------------------------------------------- the device
def gpu_count() -> int:
    try:
        import torch
        return torch.cuda.device_count() if torch.cuda.is_available() else 0
    except Exception:  # noqa: BLE001 - no torch, no driver
        return 0


def _free(device: str) -> int | None:
    """Bytes free on the card now, None when it cannot tell."""
    try:
        from ...core import devices
        return devices.free_memory(device)
    except Exception:  # noqa: BLE001 - no torch, no driver
        return None


def _available(device: str) -> bool:
    try:
        from ...core import devices
        return devices.available(device)
    except Exception:  # noqa: BLE001
        return False


def _first_other() -> str:
    """The first card of another kind (an Intel, Apple or AMD card as the settings offer it), else the CPU."""
    try:
        from ...core import devices
        cards = [d.device for d in devices.list_devices() if not d.device.startswith("cuda")]
    except Exception:  # noqa: BLE001
        return "cpu"
    return cards[0] if cards else "cpu"


def choose_device(pref: str = "auto", busy: str | None = None, need_gb: float = 3.0) -> str:
    """Where Post renders: the GPU the settings name, else the free GPU with the most memory, else the CPU. ``busy``:
    the GPU a running job holds (never used for Post while it runs). A GPU with less than ``need_gb`` free is skipped."""
    if (pref or "auto").lower() == "cpu":
        return "cpu"
    if pref and pref != "auto" and not pref.startswith("cuda"):        # another card, named in the settings (beta)
        return pref if _available(pref) else "cpu"
    n = gpu_count()
    if n == 0:
        return _first_other()
    free = []
    order = [f"cuda:{i}" for i in range(n)]
    if pref and pref != "auto" and pref in order:
        order = [pref] + [d for d in order if d != pref]
    for d in order:
        if d == busy:
            continue
        room = _free(d)
        if room is None:
            continue
        gb = room / 2 ** 30
        if gb >= need_gb:
            free.append((d, gb))
    if not free:
        return "cpu"
    if pref and pref != "auto" and free[0][0] == pref:
        return pref
    return max(free, key=lambda t: t[1])[0]


# ---------------------------------------------------------------------------------------------- the engine's layers
#: the combinations' balanced planes kept at full resolution (a layer's tree has one per combination)
FUSIONS_KEPT = 4


@dataclass
class Folder:
    path: Path
    previous: bool = False                   # the result an Outdated stage had, not the current one
    mtime: float = 0.0


@dataclass
class Grid:
    W: int
    H: int
    crop: tuple[int, int, int, int]
    kind: str


FIT_TOLERANCE = 0.005                    # aspects agreeing within this are one grid (a drizzle's rounding), not two shapes


def fit_scale(ref: Grid, g: Grid) -> float | None:
    """The scale (reference pixels per pixel of ``g``) that fits an image of another shape inside the reference grid,
    its aspect kept, as reference editors place an image; None when the two have the same shape (``g`` then covers
    the whole grid, stretched by the ratio of the sizes: a drizzle's, a half-size copy's)."""
    if abs((g.W / g.H) / (ref.W / ref.H) - 1.0) <= FIT_TOLERANCE:
        return None
    return min(ref.W / g.W, ref.H / g.H)


def read_grid(folder: Path) -> Grid:
    """The grid and the useful frame of an Output or Stars block folder, from its small files (the arrays are not
    loaded)."""
    from ...render.layers import layer_kind
    from ...render.stars import is_stars_folder
    stars = is_stars_folder(folder)
    kind = "stars" if stars else layer_kind(folder)
    pj = json.loads((folder / ("prep_stars.json" if stars else "prep_simple.json")).read_text(encoding="utf-8"))
    with open(folder / "valid.npy", "rb") as fh:
        v = np.lib.format.read_magic(fh)
        shape = (np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0)(fh)[0]
    return Grid(int(shape[1]), int(shape[0]), tuple(int(c) for c in pj["crop"]), kind)


def api_resolver(project) -> Callable[[Any], Folder | None]:
    """A workflow's id -> the folder of its Output block; ("stars", id) -> the folder of its Stars block; ("fusion", id)
    -> the folder of the combination it starts from (a master layer's filters, client/postfusion.py): the current
    result, else the one an Outdated stage had."""
    from ... import api

    def resolve(sid) -> Folder | None:
        if isinstance(sid, tuple) and sid[0] == FUSION:
            from ...core.workflow import combine_stage
            try:
                stage = combine_stage(project.workflow(sid[1]))
                so = (api.stage_outputs(project, sid[1], stage) or api.stage_outputs(project, sid[1], stage, "previous")
                      ) if stage else None
            except (OSError, ValueError, KeyError):
                return None
            if so is None or not (Path(so.dir) / "drz_meta.json").is_file():
                return None
            try:
                mt = (Path(so.dir) / "manifest.json").stat().st_mtime
            except OSError:
                mt = 0.0
            return Folder(Path(so.dir), so.which == "previous", mt)
        pid, stage = (sid[1], SYNTH_STAGE if sid[0] == "synth" else STARS_STAGE) if isinstance(sid, tuple) else (sid, OUTPUT_STAGE)
        try:
            chain = api.chain(project, pid)
            if stage not in chain:                       # an already stretched Image stands for the Output (it
                from ...core import workflow as wfl  # writes what the Output would: workflow.PROVIDES)
                stage = next((s for s in chain if stage in wfl.PROVIDES.get(wfl.base(s), ())), None)
                if stage is None:
                    return None
            so = api.stage_outputs(project, pid, stage) or api.stage_outputs(project, pid, stage, "previous")
        except (OSError, ValueError, KeyError):
            return None
        if so is None:
            return None
        d = Path(so.dir)
        if stage not in (OUTPUT_STAGE, STARS_STAGE, SYNTH_STAGE) and not (d / "prep_simple.json").is_file():
            return None                                  # a linear image: no Output image yet
        try:
            mt = (d / "manifest.json").stat().st_mtime
        except OSError:
            mt = 0.0
        return Folder(d, so.which == "previous", mt)
    return resolve


def load_image(source) -> np.ndarray:
    """The pixels of an image layer's source: an array (numpy or torch), a file (.npy, .fits, .tif, .png, .jpg) or a
    function returning either (called here, in the render worker)."""
    if callable(source):
        source = source()
    if hasattr(source, "detach") and hasattr(source, "cpu"):
        source = source.detach().cpu().numpy()
    if isinstance(source, np.ndarray):
        return source
    path = Path(source)
    suf = path.suffix.lower()
    if suf == ".npy":
        return np.load(path)
    if suf in (".fits", ".fit", ".fts"):
        from astropy.io import fits

        from ...io.frames import picture_bottom_up
        with fits.open(path) as h:
            hdu = next(x for x in h if x.data is not None and x.data.ndim >= 2)
            a = np.asarray(hdu.data, np.float32)
            if picture_bottom_up(hdu.header):        # top row first, as everywhere (unless ROWORDER = TOP-DOWN)
                last = a.ndim == 3 and a.shape[0] not in (1, 3) and a.shape[-1] in (1, 3)
                a = a[::-1] if last else a[..., ::-1, :]
            return np.ascontiguousarray(a)
    if suf in (".tif", ".tiff"):
        import tifffile
        return tifffile.imread(path)
    from ...io import cvfile                              # any path (review 13.1)
    a = cvfile.read(path)
    return a[..., ::-1] if a.ndim == 3 else a


def store_image_resolver(root) -> Callable[[str], Any]:
    """key -> the file of a stage result in the project's store: "<stage>/<store key>[/<array>]" (the array's name with
    or without .npy; without it, the stage's main image, STAGE_IMAGES), or None when it is not there."""
    store = Path(root) / "store"

    def resolve(key: str):
        parts = [x for x in str(key).replace("\\", "/").split("/") if x]
        if len(parts) < 2 or any(x in ("..", ".") for x in parts):
            return None
        d = store / parts[0] / parts[1]
        if not (d / "manifest.json").is_file():
            return None
        name = parts[2] if len(parts) > 2 else STAGE_IMAGES.get(parts[0])
        if name is None:
            big = sorted(d.glob("*.npy"), key=lambda f: f.stat().st_size, reverse=True)
            return big[0] if big else None
        f = d / (name if name.endswith((".npy", ".fits", ".tif")) else name + ".npy")
        return f if f.is_file() else None
    return resolve


def bases_of(project) -> Callable[[Any], Any]:
    """A named rendering of the project -> its settings; anything else (a preset, settings, None) as it is."""
    def base(b):
        rb = getattr(project, "render_bases", None) or {}
        return rb[b] if isinstance(b, str) and b in rb else b
    return base


class LayerSource(Provider):
    """The layers of the workflows as the composition reads them. Used in one thread (the worker's)."""

    def __init__(self, resolver: Callable[[Any], Folder | None], service, bases: Callable[[Any], Any] | None = None):
        self.resolver = resolver
        self.service = service
        self.bases = bases or (lambda b: b)
        self._gone: set = set()                               # source ids with a file missing inside their result
        self._folders: dict[Any, Folder | None] = {}          # by source id: a workflow's, or ("stars", its id)
        self._grids: dict[str, Grid] = {}
        self._epoch: dict[Any, int] = {}
        self._notes: set[str] = set()
        self._masks: dict[tuple, dict] = {}
        self._cv: Canvas | None = None
        self._ref: Grid | None = None
        self._pids: list = []
        self.engine_ms = 0.0                                  # time the engine spent since the last reset
        # the image layers: their sources by key (set from the GUI through the worker), the images loaded
        self.image_sources: dict[str, Any] = {}
        self.image_resolver: Callable[[str], Any] | None = None
        self._img: dict[str, Any] = {}                       # key -> (SimpleRenderEngine, Grid), or None: not there
        self._img_epoch: dict[str, int] = {}
        self._fus: dict = {}                                  # a combination's balanced filters (``fusion_planes``)
        self._forms: dict = {}                                # how a combination reads its inputs (``fusion_form``)
        self._reads: dict = {}                                # what a combination reads of its inputs (``fusion_reads``)

    # ------------------------------------------------------------ the results on disk
    def folder(self, sid) -> Folder | None:
        """The folder of a workflow's Output block (``sid`` its id) or Stars block (``sid`` ("stars", its id))."""
        if sid not in self._folders:
            self._folders[sid] = self.resolver(sid)
        return self._folders[sid]

    def refresh(self) -> set:
        """The results may have changed: look again. The source ids whose result changed (a new folder, or the same
        folder written again) lose their engine and their cached images."""
        changed = set()
        self._gone.clear()                                    # looked at again: still broken, it is found out again
        for pid in list(self._folders):
            old, new = self._folders[pid], self.resolver(pid)
            self._folders[pid] = new
            same = old is not None and new is not None and old.path == new.path and old.mtime == new.mtime \
                and old.previous == new.previous
            if same or (old is None and new is None):
                continue
            changed.add(pid)
            self._epoch[pid] = self._epoch.get(pid, 0) + 1
            if old is not None:
                self.service.evict(old.path)
        for key in [k for k, ent in self._img.items() if ent is None]:   # a missing image may be there now
            del self._img[key]                        # (found, it changes the layers composed: a new canvas)
        if changed:
            self._masks.clear()
            self._fus.clear()
            self._cv = None
        return changed

    def release(self) -> None:
        """Leaving Post: what is loaded again from the files or the image sources at the next render goes (the image
        layers' engines, the stars' and masks' planes, the grids); the sources and the folders stay."""
        self._img.clear()
        self._masks.clear()
        self._grids.clear()
        self._fus.clear()
        self._cv = None

    # ------------------------------------------------------------ the image layers
    @staticmethod
    def _is_image(sid) -> bool:
        return isinstance(sid, tuple) and len(sid) == 2 and sid[0] == "image"

    def _is_workflow(self, sid) -> bool:
        return not self._is_image(sid)

    def keep_images(self, keys) -> None:
        """The image layers Post's composition holds now: the engines of the others (a layer deleted) go. Their sources
        stay: an Undo brings the layer back, its image read again."""
        for key in [k for k in self._img if k not in keys]:
            del self._img[key]

    def set_image(self, key: str, source) -> None:
        """The source of an image layer (an array, a file, a function); a new source for a key replaces its image."""
        self.image_sources[key] = source
        if key in self._img:
            self._img.pop(key)
            self._img_epoch[key] = self._img_epoch.get(key, 0) + 1     # (a new version: the canvas is measured again)

    def image(self, key: str):
        """(engine, grid) of an image layer's key, loaded once; None when its source cannot be found or read."""
        if key not in self._img:
            src = self.image_sources.get(key)
            if src is None and self.image_resolver is not None:
                try:
                    src = self.image_resolver(key)
                except Exception:  # noqa: BLE001 - a key that cannot be resolved: the layer says its image is missing
                    src = None
            ent = None
            if src is not None:
                from ...render.simple import SimpleRenderEngine
                try:
                    eng = SimpleRenderEngine.from_array(load_image(src), device="cpu")
                    ent = (eng, Grid(eng.W, eng.H, (0, eng.W, 0, eng.H), "image"))
                except Exception:  # noqa: BLE001 - an unreadable source: the same (the other layers are composed)
                    ent = None
            self._img[key] = ent
        return self._img[key]

    def version(self, pid) -> int:
        if self._is_image(pid):
            return self._img_epoch.get(pid[1], 0)
        return self._epoch.get(pid, 0)

    def available(self, pid) -> bool:
        if self._is_image(pid):
            return self.image(pid[1]) is not None
        if isinstance(pid, tuple) and pid[0] == FUSION:       # the combination's result and its Output (the grid)
            return pid not in self._gone and self.folder(pid) is not None and self.available(pid[1])
        return pid not in self._gone and self.folder(pid) is not None

    def readable(self, lay: dict) -> bool:
        return self.available(source_id(lay))

    def mark_gone(self, sid) -> None:
        """A file is missing inside the result of this source (its engine cannot be opened): it is not available, its
        layers say not computed."""
        self._gone.add(sid)
        self._cv = None

    def previous(self, pid) -> bool:
        if self._is_image(pid):
            return False
        f = self.folder(pid)
        return bool(f and f.previous)

    def grid(self, pid) -> Grid:
        if isinstance(pid, tuple) and pid[0] == FUSION:       # on its Output's grid (the combination crops nothing)
            return self.grid(pid[1])
        if self._is_image(pid):
            ent = self.image(pid[1])
            if ent is None:
                raise FileNotFoundError(f"the image {pid[1]!r} is not there")
            return ent[1]
        f = self.folder(pid)
        if f is None:
            raise FileNotFoundError(f"workflow {pid} has no result to show")
        k = str(f.path)
        if k not in self._grids:
            self._grids[k] = read_grid(f.path)
        return self._grids[k]

    def kind(self, pid) -> str:
        return self.grid(pid).kind

    # ------------------------------------------------------------ geometry
    #: the canvas starts and ends on multiples of this: ``ALIGN`` for Post's view (its levels), 1 for an export at
    #: full resolution (``Composer.exact_canvas``: the picture is the whole zone, to the pixel)
    align = ALIGN

    def canvas(self, pids: list[int]) -> Canvas:
        """The area every layer covers, in the pixels of the first one's grid, on multiples of ``align``."""
        grids = [self.grid(p) for p in pids]
        ref = grids[0]
        x0, x1, y0, y1 = (float(c) for c in ref.crop)
        for g in grids[1:]:
            if fit_scale(ref, g) is not None:                    # an image of another shape is fitted in: no area of its own
                continue
            rx, ry = ref.W / g.W, ref.H / g.H                    # a pixel of g is this many pixels of the reference
            x0, x1 = max(x0, g.crop[0] * rx), min(x1, g.crop[1] * rx)
            y0, y1 = max(y0, g.crop[2] * ry), min(y1, g.crop[3] * ry)
        fx, fy, fe, ff = int(np.ceil(x0)), int(np.ceil(y0)), int(np.floor(x1)), int(np.floor(y1))
        a = self.align
        ox, oy = -(-fx // a) * a, -(-fy // a) * a
        ex, ey = fe // a * a, ff // a * a
        if ex - ox < ALIGN or ey - oy < ALIGN:
            raise ValueError("the layers of these workflows share no area")
        self._cv = Canvas(ex - ox, ey - oy, (ox, oy), full=(fe - fx, ff - fy, (fx, fy)))
        self._ref, self._pids = ref, list(pids)
        return self._cv

    def _window(self, pid: int, level: int, box) -> tuple[int, tuple, tuple[int, int]]:
        """How a layer of grid g covers a box of the canvas at a level: the reduction ``fi`` to render it with, the
        region of g's full-resolution grid the box covers, and the size the box has at the level."""
        cv, ref, g = self._cv, self._ref, self.grid(pid)
        rx, ry = g.W / ref.W, g.H / ref.H
        f = 2 ** level
        x0, y0, x1, y1 = box
        fi = _reduction(f * rx, level)
        ox, oy = cv.origin
        region = ((ox + x0 * f) * rx, (ox + x1 * f) * rx, (oy + y0 * f) * ry, (oy + y1 * f) * ry)
        return fi, region, (x1 - x0, y1 - y0)

    def _placed(self, pid, level: int, box):
        """For a layer fitted inside the canvas (another shape than the first layer's): (the part of ``box`` it covers,
        the reduction, its region in its own grid, the size of that part), or ``False`` when it covers none of the box;
        None for a layer that covers the whole canvas (``_window``)."""
        cv, ref, g = self._cv, self._ref, self.grid(pid)
        sc = fit_scale(ref, g)
        if sc is None:
            return None
        f = 2 ** level
        ox, oy = cv.origin
        lx0, ly0 = (ref.W - g.W * sc) / 2, (ref.H - g.H * sc) / 2
        x0, y0, x1, y1 = box
        sx0, sx1 = max(x0, int(np.ceil((lx0 - ox) / f))), min(x1, int(np.floor((lx0 + g.W * sc - ox) / f)))
        sy0, sy1 = max(y0, int(np.ceil((ly0 - oy) / f))), min(y1, int(np.floor((ly0 + g.H * sc - oy) / f)))
        if sx1 <= sx0 or sy1 <= sy0:
            return False
        region = tuple(float(np.clip(v, 0, m)) for v, m in (
            ((ox + sx0 * f - lx0) / sc, g.W), ((ox + sx1 * f - lx0) / sc, g.W),
            ((oy + sy0 * f - ly0) / sc, g.H), ((oy + sy1 * f - ly0) / sc, g.H)))
        fi = _reduction(f / sc, level)
        return (sx0, sy0, sx1, sy1), fi, region, (sx1 - sx0, sy1 - sy0)

    def cover(self, lay: dict, level: int, box) -> np.ndarray | None:
        """What a layer fitted inside the canvas covers of the box, (h, w) float32 (1 inside, 0 around: transparent);
        None for a layer that covers all of it."""
        if self._cv is None or lay["kind"] not in ("image", "workflow") or lay.get("part") == "combined":
            return None
        try:
            put = self._placed(source_id(lay), level, box)
        except (FileNotFoundError, KeyError):
            return None
        if put is None:
            return None
        x0, y0, x1, y1 = box
        m = np.zeros((y1 - y0, x1 - x0), np.float32)
        if put:
            (a, b, c, d) = put[0]
            m[b - y0:d - y0, a - x0:c - x0] = 1.0
        return m

    def _paste(self, put, box, arr: np.ndarray) -> np.ndarray:
        """The part of the box a fitted layer covers, (h, w, 3), put at its place in a transparent (black) box."""
        x0, y0, x1, y1 = box
        out = np.zeros((y1 - y0, x1 - x0, 3), np.float32)
        a, b, c, d = put[0]
        out[b - y0:d - y0, a - x0:c - x0] = arr
        return out

    def _cut(self, arr: np.ndarray, fi: int, region, size: tuple[int, int], whole_grid: bool) -> np.ndarray:
        """A rendering (C, h, w) or (h, w) of the whole grid at 1/fi (or of the region at full resolution), cut to the
        region and resized to the size the box has at the level."""
        x0, x1, y0, y1 = region
        if whole_grid:
            sx0, sx1, sy0, sy1 = (int(round(v / fi)) for v in (x0, x1, y0, y1))
            arr = arr[..., sy0:sy1, sx0:sx1]
        w, h = size
        if arr.shape[-2:] != (h, w):
            a = np.moveaxis(arr, 0, -1) if arr.ndim == 3 else arr
            a = cv2.resize(np.ascontiguousarray(a), (w, h),
                           interpolation=cv2.INTER_AREA if a.shape[0] > h else cv2.INTER_LINEAR)
            arr = np.moveaxis(a, -1, 0) if arr.ndim == 3 else a
        return arr

    # ------------------------------------------------------------ images
    def layer(self, lay: dict, level: int, box, draft: bool = False, stop=None) -> np.ndarray:
        if lay["kind"] == "image":
            return self._image_layer(lay, level, box)
        sid = source_id(lay)
        f = self.folder(sid)
        cv = self._cv
        whole = cv.size(level)
        put = self._placed(sid, level, box)
        if put is False:
            return np.zeros((box[3] - box[1], box[2] - box[0], 3), np.float32)
        if put is None:
            fi, region, size = self._window(sid, level, box)
        else:
            fi, region, size = put[1:]
        base = self.bases(lay.get("base"))
        kw = {"part": "stars" if lay.get("part") == "synth" else lay.get("part"), "blend": lay.get("blend"),
              "stretch": lay.get("stretch")}              # its base stretch (absent: the automatic one)
        if lay.get("stars_over") is not None:           # the Output of a combination of stars, on a starless combination
            over = self.folder(lay["stars_over"])
            if over is None:
                raise FileNotFoundError("the starless combination this one's stars go onto is not computed")
            kw = {"stats_from": over.path, "blend": lay.get("blend")}
        if stop is not None:                            # a Stars block's image is long at full resolution: abandoned
            def abandon():                              # between its steps when the composition is superseded
                if stop():
                    raise Superseded()
            kw["stop"] = abandon
        def one(part):
            kw["part"] = part
            if level == 0 and self._partial(sid, put, box, region, whole):
                li = self.service.render(f.path, base, lay.get("sliders"), 1.0,
                                         region=tuple(int(round(v)) for v in region), **kw)
                got = self._cut(li.rgb, 1, region, size, False)
            else:                                               # the whole grid at 1/fi, cut to the canvas
                li = self.service.render(f.path, base, lay.get("sliders"), 1.0 / fi, **kw)
                got = self._cut(li.rgb, fi, region, size, True)
            if li.info.get("note"):
                self._notes.add(li.info["note"])
            self.engine_ms += float(li.info.get("render_ms") or 0.0)
            return got
        try:
            arr = one(kw.get("part"))
            if lay.get("part") == "synth" and lay.get("stars_over") is None and (Path(f.path) / "carried.npy").is_file():
                # the light the block carried that is not a star's: added unchanged, the star settings do not act on it
                arr = arr + one("carried")
        except (KeyError, OSError) as e:                        # a file of the result is not there (the folder is)
            self.mark_gone(sid)
            raise Unreadable(sid) from e
        out = np.ascontiguousarray(np.moveaxis(arr, 0, -1), np.float32)
        return out if put is None else self._paste(put, box, out)

    search_apart = True                                  # (postengine.Provider.search_apart)

    def stars_id(self, lay: dict) -> str | None:
        """A stars side's result: its folder and its time, and those of the starless combination its stars go onto."""
        out = []
        for sid in (source_id(lay), lay.get("stars_over")):
            if sid is None:
                continue
            f = self.folder(sid)
            if f is None:
                return None
            out.append(f"{Path(f.path).as_posix()}@{f.mtime:.3f}")
        return "|".join(out) or None

    def linear_stars(self, lay: dict, level: int, box) -> np.ndarray:
        """(h, w, 3): a stars side's stars alone as its block computed them (linear, none of Post's star settings),
        placed on the canvas as ``layer`` places the layer's image: what the Stars mask part finds its stars in."""
        sid = source_id(lay)
        f = self.folder(sid)
        put = self._placed(sid, level, box)
        if put is False:
            return np.zeros((box[3] - box[1], box[2] - box[0], 3), np.float32)
        fi, region, size = self._window(sid, level, box) if put is None else put[1:]
        over = self.folder(lay["stars_over"]) if lay.get("stars_over") is not None else None
        stats = over.path if over is not None else None
        try:
            li = self.service.linear_stars(f.path, 1.0 / fi, None, stats)
            arr = self._cut(li.rgb, fi, region, size, True)
        except (KeyError, OSError) as e:                        # a file of the result is not there (the folder is)
            self.mark_gone(sid)
            raise Unreadable(sid) from e
        out = np.ascontiguousarray(np.moveaxis(arr, 0, -1), np.float32)
        return out if put is None else self._paste(put, box, out)

    # ------------------------------------------------------------ a combination's master layer
    def _fusion_full(self, sid, balance: str):
        """(balanced filters, covered pixels, gains) of a combination's result at full resolution, kept for the last
        result and balance asked (client/postfusion.balanced_planes)."""
        from ..postfusion import balanced_planes
        f = self.folder(sid)
        if f is None:
            raise Unreadable(sid)
        key = (str(f.path), f.mtime, balance)
        if key not in self._fus:
            try:
                planes, valid, gains = balanced_planes(f.path, balance)
            except (KeyError, OSError, ValueError) as e:
                self.mark_gone(sid)
                raise Unreadable(sid) from e
            while len(self._fus) >= FUSIONS_KEPT:             # (a layer's tree has several: the oldest goes)
                self._fus.pop(next(iter(self._fus)))
            self._fus[key] = {"planes": planes, "valid": valid, "gains": gains, "reduced": {}}
        return self._fus[key]

    def fusion_gains(self, lay: dict) -> dict:
        """{role: (gain, why)} of a master layer's filters, as balanced now."""
        return dict(self._fusion_full((FUSION, lay["pid"]), (lay.get("fusion") or {}).get("balance", "sky"))["gains"])

    def fusion_planes(self, lay: dict, level: int, box):
        sid = (FUSION, lay["pid"])
        full = self._fusion_full(sid, (lay.get("fusion") or {}).get("balance", "sky"))
        fi, region, size = self._window(sid, level, box)
        whole = self._cv.size(level)
        if level == 0 and tuple(box) != (0, 0, *whole):          # a region at full resolution: its pixels only
            x0, x1, y0, y1 = (int(round(v)) for v in region)
            cut = {r: a[y0:y1, x0:x1] for r, a in full["planes"].items()}
            v = full["valid"][y0:y1, x0:x1]
            out = {r: self._cut(a, 1, region, size, False) for r, a in cut.items()}
            return out, self._cut(v.astype(np.float32), 1, region, size, False) > 0.99
        red = full["reduced"].get(fi)
        if red is None:                                          # the whole grid at 1/fi, by block means
            def down(a):
                if fi == 1:
                    return np.asarray(a, np.float32)
                h, w = a.shape[0] // fi, a.shape[1] // fi
                return a[:h * fi, :w * fi].reshape(h, fi, w, fi).mean(axis=(1, 3), dtype=np.float32)
            red = full["reduced"][fi] = ({r: down(a) for r, a in full["planes"].items()},
                                         down(full["valid"].astype(np.float32)))
        out = {r: self._cut(a, fi, region, size, True) for r, a in red[0].items()}
        return out, self._cut(red[1], fi, region, size, True) > 0.99

    def fusion_form(self, lay: dict) -> dict:
        """How the roles of a combination read its inputs (postfusion.node_form), kept for the last result and balance."""
        from ..postfusion import node_form
        sid = (FUSION, lay["pid"])
        f = self.folder(sid)
        if f is None:
            raise Unreadable(sid)
        bal = (lay.get("fusion") or {}).get("balance", "sky")
        key = (str(f.path), f.mtime, bal)
        hit = self._forms.get(key)
        if hit is None:
            try:
                hit = self._forms[key] = node_form(f.path, bal)
            except (KeyError, OSError, ValueError) as e:
                self.mark_gone(sid)
                raise Unreadable(sid) from e
        return hit

    def fusion_reads(self, lay: dict, level: int, box):
        """{role: (h, w)}: the channels a combination reads of its inputs (postfusion.read_planes), windowed as
        ``fusion_planes`` is."""
        from ..postfusion import read_planes
        sid = (FUSION, lay["pid"])
        f = self.folder(sid)
        if f is None:
            raise Unreadable(sid)
        key = (str(f.path), f.mtime)
        if key not in self._reads:
            try:
                raw, _valid = read_planes(f.path)
            except (KeyError, OSError, ValueError) as e:
                self.mark_gone(sid)
                raise Unreadable(sid) from e
            while len(self._reads) >= FUSIONS_KEPT:
                self._reads.pop(next(iter(self._reads)))
            self._reads[key] = {"planes": raw, "reduced": {}}
        full = self._reads[key]
        fi, region, size = self._window(sid, level, box)
        whole = self._cv.size(level)
        if level == 0 and tuple(box) != (0, 0, *whole):
            x0, x1, y0, y1 = (int(round(v)) for v in region)
            return {r: self._cut(a[y0:y1, x0:x1], 1, region, size, False) for r, a in full["planes"].items()}
        red = full["reduced"].get(fi)
        if red is None:
            def down(a):
                if fi == 1:
                    return np.asarray(a, np.float32)
                h, w = a.shape[0] // fi, a.shape[1] // fi
                return a[:h * fi, :w * fi].reshape(h, fi, w, fi).mean(axis=(1, 3), dtype=np.float32)
            red = full["reduced"][fi] = {r: down(a) for r, a in full["planes"].items()}
        return {r: self._cut(a, fi, region, size, True) for r, a in red.items()}

    def fusion_settings(self, lay: dict):
        f = self.folder(lay["pid"])
        if f is None:
            return super().fusion_settings(lay)
        return self.service.settings(f.path, self.bases(lay.get("base")), lay.get("sliders"), None, None,
                                     lay.get("stretch"))

    def _partial(self, sid, put, box, region, whole) -> bool:
        """Whether a rendering at full resolution covers only a part of the layer's grid (a region of it)."""
        if put is None:
            return tuple(box) != (0, 0, *whole)
        g = self.grid(sid)
        return tuple(int(round(v)) for v in region) != (0, g.W, 0, g.H)

    def _image_layer(self, lay: dict, level: int, box) -> np.ndarray:
        """An image layer: the stage result stretched like a simple layer (Sky, Contrast, Saturation), linked or each
        channel apart, cut to the canvas."""
        from ...render.sliders import settings_at
        sid = source_id(lay)
        eng = self.image(lay["key"])[0]
        eng.prep["linked"] = bool(lay.get("linked", True))
        s = settings_at("simple", None, lay.get("sliders"), has_denoise=False)
        put = self._placed(sid, level, box)
        if put is False:
            return np.zeros((box[3] - box[1], box[2] - box[0], 3), np.float32)
        if put is None:
            fi, region, size = self._window(sid, level, box)
        else:
            fi, region, size = put[1:]
        t0 = time.perf_counter()
        if level == 0 and self._partial(sid, put, box, region, self._cv.size(0)):
            reg = tuple(int(round(v)) for v in region)
            arr = self._cut(eng.render(s, 1.0, region=reg).final.cpu().numpy(), 1, region, size, False)
        else:
            arr = self._cut(eng.render(s, 1.0 / fi).final.cpu().numpy(), fi, region, size, True)
        self.engine_ms += 1000 * (time.perf_counter() - t0)
        out = np.ascontiguousarray(np.moveaxis(arr, 0, -1), np.float32)
        return out if put is None else self._paste(put, box, out)

    def has(self, name: str) -> bool:
        return any(self.available(p) for p in self._pids if self._is_workflow(p))

    def _mask_pid(self, name: str):
        for p in self._pids:                                  # bottom first (the workflows: the images have no map)
            if self._is_workflow(p) and self.available(p):
                return p
        return None

    def data_mask(self, name: str, level: int, box) -> np.ndarray | None:
        pid = self._mask_pid(name)
        if pid is None or self._cv is None:
            return None
        f = self.folder(pid)
        fi, region, size = self._window(pid, level, box)
        whole = self._cv.size(level)
        full = tuple(box) == (0, 0, *whole)
        if level == 0 and not full:
            m = self.service.masks(f.path, 1.0, region=tuple(int(round(v)) for v in region))[name]
            return None if m is None else self._cut(m, 1, region, size, False)
        key = (pid, fi, str(f.path), self.version(pid))
        if key not in self._masks:
            if len(self._masks) >= 4:
                self._masks.pop(next(iter(self._masks)))
            self._masks[key] = self.service.masks(f.path, 1.0 / fi)
        m = self._masks[key][name]
        return None if m is None else self._cut(m, fi, region, size, True)

    def notes(self) -> set[str]:
        n, self._notes = self._notes, set()
        return n


# ---------------------------------------------------------------------------------------------- requests
@dataclass
class Request:
    """What the view asks for. ``kind``: draft (quarter, while something moves), half (the screen, on release), region
    (full resolution, the visible part), before (the bottom layer alone, at its suggestion, or another version's layers;
    before_region: its full resolution, the visible part), thumbs (the layers'
    thumbnails), inspect (a workflow's final image for Inspect: the same rendering as half, on a lane of its own so that
    it never replaces or stops what Post asked for), exact (after the release, the half image made from the full
    resolution: what the export writes, reduced)."""
    kind: str = "half"
    layers: list = field(default_factory=list)          # a snapshot (postengine.snapshot)
    level: int = HALF_LEVEL
    box: tuple | None = None                            # at the level, in canvas pixels (None: all of it)
    want: tuple = ()                                    # ids of the layers whose mask is returned
    thumbs: bool = False                                # also the mask thumbnails
    overlay: bool = False                               # a red overlay of the first wanted mask
    need_thumbs: tuple = ()                             # (thumbs kind) the ids of the workflow layers to thumbnail
    refine: bool = False                                # (half) first the exact 1/4, shown at once ("refine")
    plain: bool = False                                 # (before) these layers as they are: another version's
    canvas: Any = None                                  # (before) the canvas to render on: the composition shown's, so that
                                                        # both sides of a compare share one grid
    hists: tuple = ()                                   # ids of filters whose input's histograms come back (not drafts)
    seq: int = 0
    tag: Any = None


@dataclass
class Result:
    seq: int
    kind: str
    level: int
    box: tuple | None
    rgb: np.ndarray | None                              # uint8 (h, w, 3)
    canvas: Canvas | None
    masks: dict = field(default_factory=dict)           # id -> (h, w) float32
    overlay: np.ndarray | None = None                   # uint8 (h, w, 4): red where the wanted mask hides the layer
    mask_thumbs: dict = field(default_factory=dict)     # id -> (36, 54) uint8
    layer_thumbs: dict = field(default_factory=dict)    # id -> (36, 54, 3) uint8
    previews: set = field(default_factory=set)          # pids whose layer comes from an outdated result
    ms: float = 0.0                                     # the whole request
    layer_ms: float = 0.0                               # spent in the engine
    drawn: int = 0                                      # workflow layers the engine rendered (the others were cached)
    notes: set = field(default_factory=set)
    device: str = "cpu"
    tag: Any = None
    missing: tuple = ()                                 # image layers' keys whose image was not found
    hists: dict = field(default_factory=dict)           # filter id -> {channel: counts}: the Curves editor's histograms
    costs: dict = field(default_factory=dict)           # filter id -> seconds it took on the screen, last time
    applied: frozenset = frozenset()                    # the filters this composition applied


_RETIRED: list = []                    # workers asked to stop that were still busy: kept until their thread ends
#: the full resolution after a release ("exact") in a lane of its own: in the background, abandoned for any change
#: (a draft, the next release) and taken up again after a request of another lane (a region, Inspect's)
#: the compared side of Compare has its own ("before_exact"), after the shown side's: the two halves are made the same way
LANES = {"draft": "main", "half": "main", "refine": "main", "exact": "full", "region": "region", "before": "before",
         "before_region": "before_region", "before_exact": "before_exact", "inspect": "inspect", "thumbs": "thumbs"}
PRIORITY = ("main", "region", "before", "before_region", "inspect", "full", "before_exact", "thumbs")


def to_u8(a: np.ndarray) -> np.ndarray:
    """A float image in [0, 1] as 8-bit (rounded, clipped)."""
    a = np.ascontiguousarray(a, np.float32)
    return cv2.convertScaleAbs(np.clip(a, 0, 1) if a.min() < 0 else a, alpha=255.0)


def red_overlay(mask: np.ndarray) -> np.ndarray:
    """Where the layer is hidden, in red at about half strength (the mask being edited): the reference image editor's
    quick mask, the red on the black of the mask's thumbnail, so that the picture and the thumbnail say the same (the
    red on where it shows read as the opposite of the thumbnail)."""
    m = np.clip(mask, 0, 1)
    a = np.empty(m.shape + (4,), np.uint8)
    a[..., 0], a[..., 1], a[..., 2] = 255, 70, 60
    a[..., 3] = ((1 - m) * 120).astype(np.uint8)
    return a


class Renderer:
    """Runs the requests with a composer. No Qt: the worker's thread uses it, and so do the tests and the export."""

    def __init__(self, source: LayerSource, composer: Composer | None = None, device: str = "cpu"):
        self.source = source
        self.composer = composer or Composer(source)
        self.device = device
        self.wcs_of: Callable[[int], Any] | None = None      # pid -> the wcs.fits of the workflow (the FITS export)
        self.writer: Callable | None = None                  # (rgb, folder, ExportOptions, meta) -> files

    def run(self, req: Request, stop: Callable[[], bool] | None = None,
            emit: Callable[[Result], None] | None = None) -> Result:
        """The request's image; a source found unreadable on the way (a file of its result is missing) is left out and
        the request made again without it, so the layers that can be read are shown."""
        for _try in range(8):
            try:
                return self._run(req, stop, emit)
            except Unreadable:
                continue                                  # (the source is marked: not available any more)
        return self._run(req, stop, emit)

    def _run(self, req: Request, stop: Callable[[], bool] | None = None,
             emit: Callable[[Result], None] | None = None) -> Result:
        """The request's image. ``emit``: where a "refine" result goes before the half image (the exact 1/4, when
        ``req.refine``)."""
        t0 = time.perf_counter()
        cp = self.composer
        self.source.engine_ms = 0.0
        if req.kind in ("draft", "half") and hasattr(self.source, "keep_images"):   # Post's whole composition
            self.source.keep_images({lay["key"] for lay in req.layers if lay.get("kind") == "image"})
        if req.kind == "thumbs":
            return self._thumbs(req, stop, t0)
        layers = req.layers
        if req.kind in ("before", "before_region", "before_exact") and not req.plain:
            layers = self._before_layers(layers)
        if req.kind in ("exact", "before_exact"):
            return self._exact(req, stop, t0, layers)
        if req.kind == "half" and req.refine and req.box is None and emit is not None:
            first = Request(kind="refine", layers=layers, level=req.level + 1, want=req.want, overlay=req.overlay,
                            hists=req.hists, seq=req.seq, tag=req.tag)
            emit(self.run(first, stop))
            t0 = time.perf_counter()
            self.source.engine_ms = 0.0
        if req.kind == "half" and req.box is None and req.level > 0:
            cp.screen_at(req.level)                           # (a new size: the former one's images go)
        comp = cp.compose(layers, req.level, req.box, want=req.want, thumbs=req.thumbs, stop=stop, canvas=req.canvas,
                          draft=req.kind == "draft", hists=() if req.kind == "draft" else req.hists,
                          track=req.kind in ("draft", "half", "refine"))
        if stop is not None and stop():                       # a newer request came meanwhile: this answer is stale
            raise Superseded()
        if comp is None:
            return Result(req.seq, req.kind, req.level, req.box, None, None, device=self.device, tag=req.tag)
        res = Result(req.seq, req.kind, req.level, comp.box, to_u8(comp.rgb), req.canvas or cp.canvas_of(layers), comp.masks,
                     None, comp.mask_thumbs, {}, set(), 0.0, self.source.engine_ms, comp.drawn, comp.notes,
                     self.device, req.tag)
        res.hists = comp.hists
        res.costs, res.applied = dict(cp.costs), frozenset(cp.applied)
        if req.overlay and req.want and req.want[0] in comp.masks:
            res.overlay = red_overlay(comp.masks[req.want[0]])
        res.previews = {lay["pid"] for lay in layers if lay["kind"] == "workflow" and
                        self.source.available(source_id(lay)) and self.source.previous(source_id(lay))}
        res.missing = tuple(sorted({lay["key"] for lay in layers if lay["kind"] == "image"
                                    and not self.source.available(source_id(lay))}
                                   | {f"layer:{x['id']}" for x in self.unreadable(layers)
                                      if x["id"] is not None and x["whole"]}
                                   | {f"side:{x['id']}:{sub}" for x in self.unreadable(layers)
                                      if x["id"] is not None for sub in x["sides"]}))
        if req.kind in ("half", "refine") and req.box is None:        # thumbnails of what was just drawn, for free
            res.layer_thumbs = self._visible_thumbs(layers, cp.canvas_of(layers))
        res.ms = 1000 * (time.perf_counter() - t0)
        return res

    def _exact(self, req: Request, stop, t0, layers) -> Result:
        """The half image made from the full resolution (GUI exploration 4, Q1): the composition at level 0, clipped as
        the export writes it, then reduced. A filter run on the reduced image sees its colour noise already averaged
        (a strong Saturation turned the sky another colour on screen than in the file); this one shows the file.
        "before_exact": the compared side's, on the shown side's canvas (``req.canvas``), so that both halves of a
        compare are made the same way (the reduced one beside the exact one read as another version)."""
        cp = self.composer
        mine = req.kind == "exact"
        comp = cp.compose(layers, 0, stop=stop, track=mine, canvas=None if mine else req.canvas)
        if stop is not None and stop():
            raise Superseded()
        canvas = cp.canvas_of(layers) if mine or req.canvas is None else req.canvas
        if comp is None or canvas is None:
            return Result(req.seq, req.kind, req.level, None, None, None, device=self.device, tag=req.tag)
        w, h = canvas.size(req.level)
        small = cv2.resize(np.clip(comp.rgb, 0, 1), (w, h), interpolation=cv2.INTER_AREA)
        res = Result(req.seq, req.kind, req.level, None, to_u8(small), canvas, device=self.device, tag=req.tag)
        res.layer_ms, res.drawn, res.notes = self.source.engine_ms, comp.drawn, comp.notes
        res.ms = 1000 * (time.perf_counter() - t0)
        return res

    def _before_layers(self, layers: list[dict]) -> list[dict]:
        """The bottom pixel layer alone: its base, every slider at the suggestion, no filter, no mask. The others stay
        in the list, hidden, so that the canvas is the same as the composition's. Its id is its own (negative), so that
        its image is cached beside the composition's, not instead of it."""
        wl = [lay for lay in layers if is_pixel(lay) and self._ready(lay)]
        if not wl:
            return []
        bottom = wl[-1]
        out = [dict(lay, visible=False) for lay in layers if is_pixel(lay) and lay is not bottom]
        return out + [dict(bottom, id=-abs(bottom["id"]), visible=True, opacity=100.0, mode="Normal", sliders={},
                           mask=None, part=None)]

    def _visible_thumbs(self, layers, canvas) -> dict:
        """The thumbnails of the pixel layers whose quarter-resolution image is in the cache (the refine's)."""
        out = {}
        if canvas is None:
            return out
        for lay in layers:
            if not is_pixel(lay) or not self._ready(lay):
                continue
            a = self.composer.cached(lay, 2, canvas)
            if a is not None:
                out[lay["id"]] = thumb_of(a)
            for sub in self._thumb_subs(layers, lay):     # its two images, each its own (issue #70)
                b = self.composer.cached(sub_layer(lay, sub), 2, canvas)
                if b is not None:
                    out[(lay["id"], sub)] = thumb_of(b)
        return out

    def _ready(self, lay) -> bool:
        """Whether everything a layer reads is there: a Combine layers layer reads two workflows (issue #165), its starless
        side's and its stars side's (when it has one)."""
        return any(self.source.readable(x) for _s, x in side_layers(lay))

    def unreadable(self, layers: list[dict]) -> list[dict]:
        """The visible pixel layers whose result cannot be read ({"layer": name, "id", "what": the images that are not
        there}): the composition leaves such a layer out, so a picture made without them is not the picture."""
        out = []
        for lay in layers:
            if not is_pixel(lay) or not lay.get("visible", True):
                continue
            sides = side_layers(lay)
            gone = [x for x, sl in sides if not self.source.readable(sl)]
            if not gone:
                continue
            if is_group(lay):
                what = [(_("starless image") if x == "starless" else _("stars")) for x in gone if sub_role(x) is None]
                names = list(gone)
            else:
                what, names = [_("image")], []
            out.append({"layer": lay["name"], "id": lay["id"], "what": what, "sides": names,
                        "whole": len(gone) == len(sides)})
        return out

    def _thumb_subs(self, layers, lay) -> tuple:
        """The images of a Combine layers layer that have a thumbnail of their own: its two, and the synthetic stars of
        its Stars group once computed (#93)."""
        if not is_group(lay):
            return ()
        synth = has_synth(layers, lay["id"]) and self.source.available(source_id(sub_layer(lay, "synth")))
        subs = tuple(x for x in subs_of(lay) if not (x == "stars" and lay.get("stars_pid", lay["pid"]) is None)
                     and self.source.readable(sub_layer(lay, x)))
        return subs + (("synth",) if synth else ())

    def _thumbs(self, req: Request, stop, t0) -> Result:
        res = Result(req.seq, "thumbs", 2, None, None, None, device=self.device, tag=req.tag)
        cv = self.composer.canvas_of(req.layers)
        if cv is None:
            return res
        res.canvas = cv
        W, H = cv.size(2)
        for lay in req.layers:
            if stop and stop():
                raise Superseded()
            if lay["id"] in req.need_thumbs and is_pixel(lay) and self._ready(lay):
                res.layer_thumbs[lay["id"]] = thumb_of(self.composer.layer_rgb(lay, 2, (0, 0, W, H), cv))
                for sub in self._thumb_subs(req.layers, lay):
                    res.layer_thumbs[(lay["id"], sub)] = thumb_of(
                        self.composer.layer_rgb(sub_layer(lay, sub), 2, (0, 0, W, H), cv))
        res.notes = self.source.notes()
        res.ms = 1000 * (time.perf_counter() - t0)
        return res

    # ------------------------------------------------------------ the export
    def export(self, job: ExportJob, progress: Callable[[float, str], None] = lambda f, m: None,
               stop: Callable[[], bool] | None = None) -> list[Path]:
        return run_export(self, job, progress, stop)


# ---------------------------------------------------------------------------------------------- the export
@dataclass
class ExportJob:
    layers: list
    folder: str                                          # the one folder the files go into
    name: str = "image"
    format: str | list = "tiff16"                        # tiff16 | tiff32f | png16 | jpeg | fits32f (or several, one render)
    size: int = 0                                        # long side in pixels, 0 = full resolution
    wcs: bool = True
    history: bool = True
    each_layer: bool = False
    masks: bool = False
    project_name: str = ""
    jpeg_quality: int = 93
    #: burned into the PNG / JPEG / TIFF (never the FITS): {"grid": bool, "objects": bool}, or None
    annotations: dict | None = None
    #: the crop of the composition (x0, y0, x1, y1), canvas pixels, or None: what is written, never what is rendered
    crop: tuple | None = None
    #: what the FITS header says of the shot ({"target", "date_obs", "exposure_s"}, each when known), or None
    facts: dict | None = None


def _slug(name: str) -> str:
    import re
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") or "layer"


def history_of(job: ExportJob, renderer: Renderer, canvas: Canvas | None) -> dict:
    """The sidecar of an export: the composition and what rendered it. ``canvas``: the picture written (the crop's,
    when there is one; the box in the whole composition is ``crop``)."""
    from datetime import datetime
    src = renderer.source
    return {"project": job.project_name, "created": datetime.now().isoformat(timespec="seconds"),
            "layers": job.layers, "format": job.format, "size": job.size, "device": renderer.device,
            "canvas": None if canvas is None else {"width": canvas.W, "height": canvas.H, "origin": list(canvas.origin)},
            "crop": [int(v) for v in job.crop] if job.crop else None,
            "workflows": {str(lay["pid"]) + (f" {lay['part']}" if lay.get("part") else ""):
                          {"folder": str(src.folder(source_id(lay)).path), "outdated": src.previous(source_id(lay))}
                          for lay in job.layers if lay["kind"] == "workflow" and src.available(source_id(lay))},
            "images": {lay["key"]: lay["name"] for lay in job.layers if lay["kind"] == "image"}}


def _solution(sol):
    """An astropy WCS from what the render worker gives (a wcs.fits path, a header or a WCS)."""
    if sol is None or hasattr(sol, "all_world2pix"):
        return sol
    from ...core.wcsread import wcs_of
    return wcs_of(sol, naxis=2)


def export_header(sol):
    """The solution as the export writes it: the header of the workflow's wcs.fits without its empty image axes (that
    file holds a header only, NAXIS = 0, which astropy notes with a warning on every FITS export when it builds the
    WCS of the exported image). A header or a WCS goes through as it is."""
    if not isinstance(sol, str | Path):
        return sol
    from astropy.io import fits
    try:
        h = fits.getheader(sol)
    except OSError:
        return sol
    for key in [k for k in h if k == "NAXIS" or (k.startswith("NAXIS") and k[5:].isdigit())]:
        del h[key]
    return h


def canvas_annotations(sol, canvas, show: dict):
    """The sky grid and the named objects of Post's canvas (``annotate.field_annotations`` on the solution of the
    bottom workflow's grid, moved to the canvas's origin)."""
    from ..annotate import crop_wcs, field_annotations
    w = crop_wcs(_solution(sol), canvas.origin)
    return field_annotations(w, canvas.W, canvas.H, grid=bool(show.get("grid")), names=bool(show.get("objects")))


def _burned(rgb: np.ndarray, ann, show: dict) -> np.ndarray:
    from ..annotate import burn
    return np.ascontiguousarray(burn(np.clip(rgb, 0.0, 1.0), ann, show), dtype=np.float32)


class ExportRefused(Exception):
    """An export that cannot be made as the picture is: the sentence for the user is its text."""


def run_export(renderer: Renderer, job: ExportJob, progress, stop=None,
               writer: Callable | None = None) -> list[Path]:
    """The final image at full resolution (the engine's whole-grid rendering of each layer, composed), written into
    ``job.folder`` and nowhere else; with ``each_layer`` and ``masks`` the layers and masks in its subfolders. It is the
    whole area the layers share, to the pixel: composed on the exact canvas (``Composer.exact_canvas``), not on Post's,
    whose ends are rounded to its levels' multiples; Post's crop, drawn on Post's canvas, is taken onto it
    (``export_box``: what the Crop panel says)."""
    from dataclasses import replace
    cp = renderer.composer
    shown = cp.canvas_of(job.layers)
    exact = getattr(cp, "exact_canvas", None)
    if shown is None or exact is None or shown.full is None:
        return _export(renderer, job, progress, stop, writer)
    job = replace(job, crop=export_box(job.crop, shown))
    with exact():
        return _export(renderer, job, progress, stop, writer)


def _export(renderer: Renderer, job: ExportJob, progress, stop=None, writer: Callable | None = None) -> list[Path]:
    """``run_export`` on the composer's canvas as it is."""
    from ...render.layers import ExportOptions, export_rgb
    cp = renderer.composer
    layers = job.layers
    canvas = cp.canvas_of(layers)
    if canvas is None:
        raise ExportRefused(_("No layer has a result to export"))

    def refuse(lost):             # never a picture made without a layer (or a side of one) it should show
        return ExportRefused(" ".join(_("“{name}” cannot be read ({what}): compute it again, nothing was written.")
                                      .format(name=x["layer"], what=", ".join(x["what"])) for x in lost))
    lost = renderer.unreadable(layers)
    if lost:
        raise refuse(lost)
    # the crop inside the image (a box kept from a larger image goes past its edge): the picture written, and what its
    # history says of it, are that part (the history said the whole box, 5 px more than the picture)
    crop = crop_within(job.crop, canvas.W, canvas.H)
    if job.crop and crop != tuple(int(v) for v in job.crop):
        from dataclasses import replace
        job = replace(job, crop=crop)
    cut = (lambda a: a[..., crop[1]:crop[3], crop[0]:crop[2]]) if crop else (lambda a: a)
    shown = Canvas(crop[2] - crop[0], crop[3] - crop[1], (canvas.origin[0] + crop[0], canvas.origin[1] + crop[1])) \
        if crop else canvas
    folder = Path(job.folder)
    write = writer or getattr(renderer, "writer", None) or (lambda rgb, out, opts, meta: export_rgb(
        rgb, out, opts, meta.get("wcs"), tuple(meta.get("origin") or (0, 0)), meta.get("history"),
        facts=meta.get("facts")))
    formats = [job.format] if isinstance(job.format, str) else list(job.format)
    opts = {"name": job.name, "formats": formats, "size": job.size, "jpeg_quality": job.jpeg_quality}
    ids_with_mask = [lay["id"] for lay in layers if lay.get("mask") is not None]
    stop = stop or (lambda: False)
    n_steps = 1 + (sum(1 for lay in layers if is_pixel(lay)) if job.each_layer else 0) \
        + (len(ids_with_mask) if job.masks else 0)
    done = 0

    def step(msg):
        progress(0.9 * done / n_steps, msg)

    step("composing the image")
    try:
        comp = cp.compose(layers, 0, want=(), stop=stop, cache=False)
    except Unreadable:            # a file missing inside a result: found out here, the source is marked
        raise refuse(renderer.unreadable(layers)) from None
    files: list[Path] = []
    # the solution of the bottom layer's grid (the canvas is in its pixels): a workflow's astrometry; an image layer of
    # the stack grid has none of its own, the first workflow's then (the same grid when the drizzle scales agree)
    pids = [lay["pid"] for lay in reversed(layers) if lay["kind"] == "workflow"
            and renderer._ready(lay)]
    bottom = next((lay for lay in reversed(layers) if is_pixel(lay) and renderer._ready(lay)), None)
    ref_pid = pids[0] if pids else None
    if bottom is not None and bottom["kind"] == "image" and ref_pid is not None:
        ga = renderer.source.grid(next(source_id(x) for x in reversed(layers) if x["kind"] == "workflow"
                                       and x["pid"] == ref_pid))
        gb = renderer.source.grid(source_id(bottom))
        if (ga.W, ga.H) != (gb.W, gb.H):
            ref_pid = None
    sol = renderer.wcs_of(ref_pid) if ref_pid is not None and getattr(renderer, "wcs_of", None) else None
    wcs = export_header(sol) if job.wcs else None
    meta = {"wcs": wcs, "facts": job.facts, "origin": shown.origin, "wf": ref_pid if job.wcs else None,
            "history": history_of(job, renderer, shown) if job.history else None}
    rgb = np.ascontiguousarray(cut(np.moveaxis(comp.rgb, -1, 0)))
    show = dict(job.annotations or {})
    pictures = [f for f in formats if f != "fits32f"]
    if (show.get("grid") or show.get("objects")) and pictures and sol is not None:
        # the annotations (sky grid, named objects) burned into the pictures; the FITS file stays clean, with its WCS
        step("annotations")
        ann = canvas_annotations(sol, shown, show)
        files += write(_burned(rgb, ann, show), folder, ExportOptions(**dict(opts, formats=pictures)), meta)
        rest = [f for f in formats if f not in pictures]
        if rest:
            files += write(rgb, folder, ExportOptions(**dict(opts, formats=rest)), meta)
    else:
        files += write(rgb, folder, ExportOptions(**opts), meta)
    del rgb
    done += 1
    del comp
    if job.each_layer:
        for lay in [x for x in layers if is_pixel(x)]:
            step(f"layer {lay['name']}")
            try:
                c = cp.compose(only_layer(layers, lay["id"]), 0, cache=False, stop=stop)
            except Unreadable:
                raise refuse(renderer.unreadable(layers)) from None
            o = dict(opts, name=f"{job.name}_layer_{_slug(lay['name'])}")
            files += write(np.ascontiguousarray(cut(np.moveaxis(c.rgb, -1, 0))), folder / "layers", ExportOptions(**o),
                           {"wcs": wcs, "origin": shown.origin})
            done += 1
    if job.masks:
        for lid in ids_with_mask:
            step("masks")
            c = cp.compose(layers, 0, want=(lid,), cache=False, stop=stop)
            m = c.masks.get(lid)
            if m is None:
                done += 1
                continue
            lay = next(x for x in layers if x["id"] == lid)
            o = dict(opts, name=f"{job.name}_mask_{_slug(lay['name'])}", formats=["png16"])
            files += write(cut(np.repeat(m[None], 3, 0)).astype(np.float32), folder / "masks", ExportOptions(**o),
                           {"origin": shown.origin})
            done += 1
    progress(1.0, "done")
    return files


# ---------------------------------------------------------------------------------------------- the thread
class RenderWorker(QObject):
    """The thread that renders for Post. Requests are kept by lane (main: draft and half, region, before, thumbs): a
    newer request replaces the one waiting in its lane, and abandons the one being computed in it; a request of a lane
    that comes first in ``PRIORITY`` abandons the others. Results come back as signals, in the GUI thread.

    Its thread is a Python thread, not a QThread: when the program quits, the Qt bindings destroy every Qt object
    Python holds, and Qt aborts the program when a QThread is destroyed while it runs (an engine still opening when the
    wait at stopping ended). This object only carries the signals (queued to the GUI thread); destroyed at exit, it
    refuses them and the thread ends."""

    rendered = Signal(object)                    # Result
    working = Signal(int, object)                # seq, (filter id, its layer's id, its image): the filter being made
    failed = Signal(int, str, str)               # seq, kind, text
    progress = Signal(float, str)                # export
    exported = Signal(object, str)               # the files written (list of paths), or [] and the error text
    deviceChanged = Signal(str)

    def __init__(self, project=None, *, resolver=None, device: str = "auto", bases=None, service=None,
                 parent=None):
        super().__init__(parent)
        self.project = project
        self.pref = device
        self._resolver = resolver
        self._bases = bases
        self._service = service
        self._cond = threading.Condition()
        self._slots: dict[str, Request] = {}
        self._export: ExportJob | None = None
        self._seq = 0
        self._running: tuple[str, int] | None = None        # (lane, seq) being computed
        self._stopping = False
        self._refresh = False
        self._release = False
        self._cancel_export = False
        self.renderer: Renderer | None = None
        self.device = ""
        self._busy_at = 0.0
        self._last_busy: str | None = None
        self._images: dict[str, Any] = {}                     # image sources to hand to the source (GUI -> worker)
        self._resolver_img: Callable[[str], Any] | None = None
        self.stats: list[tuple[str, float, float]] = []     # (kind, total ms, engine ms), the last ones
        self._t = threading.Thread(target=self.run, name="post-render", daemon=True)
        self.start()

    def start(self):
        self._t.start()

    def isRunning(self) -> bool:                          # noqa: N802 - as QThread's, which callers know
        return self._t.is_alive()

    def wait(self, timeout_ms: int = 8000) -> bool:
        self._t.join(timeout_ms / 1000)
        return not self._t.is_alive()

    # ------------------------------------------------------------ GUI thread
    def request(self, req: Request) -> int:
        lane = LANES[req.kind]
        with self._cond:
            self._seq += 1
            req.seq = self._seq
            self._slots[lane] = req
            self._release = False                        # (coming back to Post: nothing to release behind the request)
            self._cond.notify()
        return req.seq

    def cancel(self, lane: str):
        with self._cond:
            self._slots.pop(lane, None)

    def refresh(self):
        """The results on disk may have changed (a run ended): look again before the next request."""
        with self._cond:
            self._refresh = True

    def release(self):
        """Leaving Post: the engines, the caches and the freed pages go, in the worker's thread, after the request being
        computed (a request that comes later opens what it needs again)."""
        with self._cond:
            self._release = True
            self._cond.notify()

    def set_image(self, key: str, source) -> None:
        """The source of an image layer (an array, a file, a function returning one): given to the worker's source
        before its next request; the pixels are read there, never in the GUI thread."""
        with self._cond:
            self._images[key] = source

    def set_image_resolver(self, fn: Callable[[str], Any] | None) -> None:
        """key -> source for the image layers whose source was not given (a composition opened again)."""
        with self._cond:
            self._resolver_img = fn
            self._images.setdefault("", None)                 # (an empty key: the resolver is applied at the next turn)

    def export(self, job: ExportJob):
        with self._cond:
            self._export = job
            self._cancel_export = False
            self._cond.notify()

    def cancel_export(self):
        """Stop the export at its next step (the files already written stay)."""
        self._cancel_export = True

    def busy(self) -> bool:
        with self._cond:
            return bool(self._slots) or self._running is not None or self._export is not None

    def settle(self, timeout: float = 60.0) -> bool:
        """Process events until everything asked is delivered (tests and scripted walkthroughs)."""
        from PySide6.QtCore import QCoreApplication
        end = time.monotonic() + timeout
        app = QCoreApplication.instance()
        while self.busy() and time.monotonic() < end:
            app.processEvents()
            time.sleep(0.005)
        for _ in range(3):
            app.processEvents()
            time.sleep(0.01)
        return not self.busy()

    def stop(self, timeout_ms: int = 8000):
        """End the thread after the request it is running (an engine opening cannot be interrupted: a worker that is
        still busy when the wait ends is kept alive, a stopped Qt thread must not be destroyed while it runs)."""
        with self._cond:
            self._stopping = True
            self._slots.clear()
            self._cond.notify()
        if self.isRunning() and threading.current_thread() is not self._t:
            if not self.wait(timeout_ms):
                _RETIRED.append(self)
        _RETIRED[:] = [w for w in _RETIRED if w.isRunning()]

    # ------------------------------------------------------------ the thread
    def _make(self):
        from ...render.layers import LayerService
        dev = self._pick_device()
        self.device = dev
        service = self._service or LayerService(dev)
        resolver = self._resolver or api_resolver(self.project)
        bases = self._bases or (bases_of(self.project) if self.project is not None else None)
        self.renderer = Renderer(LayerSource(resolver, service, bases), device=dev)
        self.renderer.composer.progress = self._working        # the banner names the filter being made
        root = getattr(self.project, "root", None)
        self.renderer.source.image_resolver = store_image_resolver(root) if root else None
        self.renderer.source.stars_dir = Path(root) / "cache" / "stars" if root else None   # (the Stars mask part's)
        if self.project is not None:
            self.renderer.wcs_of = self._wcs_of
            self.renderer.writer = self._write
        self.deviceChanged.emit(dev)

    def _write(self, rgb, out_dir, opts, meta):
        """The export through the engine API (api.export_image), into the folder chosen and nowhere else."""
        from ... import api
        m = {"origin": meta.get("origin"), "history": meta.get("history"), "out_dir": str(out_dir),
             "facts": meta.get("facts")}
        if meta.get("wcs") is not None:              # the solution's header as run_export read it (export_header)
            m["wcs"] = meta["wcs"]
        elif meta.get("wf") is not None:
            m["wf"] = meta["wf"]
        return api.export_image(self.project, rgb, m, opts)

    def _wcs_of(self, pid: int):
        from ... import api
        try:                                         # an Outdated workflow's layer shows its previous result: its solution
            out = api.stage_outputs(self.project, pid, "astrometry") or \
                api.stage_outputs(self.project, pid, "astrometry", "previous")
            f = Path(out.dir) / "wcs.fits"
        except (AttributeError, OSError, ValueError, KeyError):
            return None
        return f if f.is_file() else None

    def _working(self, fl: dict):
        """The composer applies ``fl``: said to the GUI (the banner: "Rendering: Noise reduction · Starless image"),
        with the request's number."""
        run = self._running
        self.working.emit(run[1] if run else 0, (fl.get("id"), fl.get("target"), fl.get("sub")))

    def _pick_device(self) -> str:
        self._last_busy = self._busy_device()
        return choose_device(self.pref, self._last_busy)

    def _busy_device(self) -> str | None:
        if self.project is None:
            return None
        try:
            from ... import api
            r = api.running(self.project)
            return r.device if r is not None else None
        except Exception:  # noqa: BLE001 - no run information: no busy GPU
            return None

    def _recheck_device(self):
        """A run may have started or ended since the engines were opened: when the GPU a run holds changes, pick the
        device again between two requests (never otherwise: reopening the engines takes seconds)."""
        if self.renderer is None or time.monotonic() - self._busy_at < 3.0:
            return
        self._busy_at = time.monotonic()
        busy = self._busy_device()
        if busy == self._last_busy:
            return
        self._last_busy = busy
        want = choose_device(self.pref, busy)
        if want != self.device:
            svc = self.renderer.source.service
            svc.evict("all")
            svc.device = want
            svc._on_cpu.clear()
            self.renderer.device = want
            self.renderer.composer.forget()
            self.device = want
            self.deviceChanged.emit(want)

    def _superseded(self, lane: str, seq: int, kind: str = "") -> bool:
        """Whether the request being computed should be abandoned. A newer request of its lane replaces it, a request of
        a more urgent lane too; but a draft is only abandoned by the release (the half image), never by another draft:
        while a slider moves, each draft that finishes is shown and the newest waiting one comes next."""
        with self._cond:
            if self._stopping:
                return True
            if lane == "export":
                return False
            mine = PRIORITY.index(lane)
            for other, r in self._slots.items():
                if other == lane and r.seq > seq and (kind != "draft" or r.kind != "draft"):
                    return True
                if other in PRIORITY and PRIORITY.index(other) < mine:
                    return True
        return False

    def _next(self):
        with self._cond:
            while not self._stopping and not self._slots and self._export is None and not self._release:
                self._cond.wait()
            if self._stopping:
                return None
            if self._release and not self._slots and self._export is None:
                self._release = False
                self._running = ("release", 0)
                return "release", None
            if self._export is not None:
                job, self._export = self._export, None
                self._running = ("export", 0)
                return "export", job
            for lane in PRIORITY:
                if lane in self._slots:
                    req = self._slots.pop(lane)
                    self._running = (lane, req.seq)
                    return lane, req
        return None

    def run(self):
        try:
            try:
                self._make()
            except Exception as e:  # noqa: BLE001
                self.failed.emit(0, "start", f"{type(e).__name__}: {e}")
                self.renderer = None
            self._loop()
        except RuntimeError as e:                       # the program is quitting: the signals' object is gone
            if "already deleted" not in str(e):
                raise
        finally:
            if self.renderer is not None:                       # the engines (gigabytes) go with the page
                self.renderer.source.service.evict("all")
                self.renderer = None

    def _loop(self):
        while True:
            item = self._next()
            if item is None:
                return
            lane, work = item
            try:
                if self.renderer is None:
                    self._make()
                if self._refresh:
                    self._refresh = False
                    if self.renderer.source.refresh():
                        self.renderer.composer.forget()
                self._take_images()
                if lane == "release":
                    self._release_now()
                elif lane == "export":
                    self._run_export(work)
                else:
                    if work.kind in ("half", "inspect"):
                        self._recheck_device()
                    res = self.renderer.run(work, lambda l=lane, s=work.seq, k=work.kind: self._superseded(l, s, k),
                                            self.rendered.emit)
                    self.stats = (self.stats + [(work.kind, res.ms, res.layer_ms)])[-50:]
                    self.rendered.emit(res)
            except Superseded:
                with self._cond:
                    # abandoned for a more urgent lane: kept (the full resolution: not for a change, it is stale)
                    keep = lane in ("region", "before", "before_region", "before_exact", "inspect", "thumbs") or (lane == "full" and "main" not in
                                                                                  self._slots)
                    if keep and lane not in self._slots and not self._stopping:
                        self._slots[lane] = work
            except Exception as e:  # noqa: BLE001 - every failure goes back to the GUI as text
                import traceback
                if lane == "export":
                    self.exported.emit([], f"{type(e).__name__}: {e}")
                elif work is not None:                  # (the release has no request: nothing to answer)
                    self.failed.emit(work.seq, work.kind, f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=5)}")
            finally:
                with self._cond:
                    self._running = None

    def _release_now(self):
        from ...core import devices
        r = self.renderer
        if r is None:
            return
        try:
            r.composer.release()
            r.source.release()
            r.source.service.evict("all")             # (gc and the device's cache)
            devices.release_memory()
        except Exception:  # noqa: BLE001 - memory handed back is a courtesy: never a failure shown
            pass

    def _take_images(self):
        """The image sources and resolver the GUI gave since the last request, into the source (worker thread)."""
        with self._cond:
            images, self._images = self._images, {}
            fn = self._resolver_img
        if not images:
            return
        src = self.renderer.source
        if fn is not None:
            store = src.image_resolver
            src.image_resolver = (lambda key, a=fn, b=store: a(key) or (b(key) if b else None))
            self._resolver_img = None
            for key in [k for k, ent in src._img.items() if ent is None]:   # looked for before: look again
                del src._img[key]
        for key, source in images.items():
            if key:
                src.set_image(key, source)

    def _run_export(self, job: ExportJob):
        from ...render.layers import WriteFailed
        try:
            files = self.renderer.export(job, lambda f, m: self.progress.emit(f, m),
                                         lambda: self._stopping or self._cancel_export)
            self.exported.emit([str(p) for p in files], "")
        except Superseded:
            self.exported.emit([], "stopped")
        except ExportRefused as e:
            self.exported.emit([], str(e))
        except WriteFailed as e:                         # a sentence that names the file; its second line goes to the Log
            self.exported.emit([], _("“{name}” could not be written").format(name=e.name) + chr(10) + e.why)
        except Exception as e:  # noqa: BLE001
            self.exported.emit([], f"{type(e).__name__}: {e}")


def default_device_pref() -> str:
    """The device of Settings > Compute for Post's renders ('auto', 'cpu', 'cuda:N'): the CPU when the card test sent
    Post there."""
    try:
        from ...core import selftest
        from .. import prefs
        dev = str(prefs.get("device") or "auto")
        return "cpu" if selftest.stage_on_cpu(prefs.get("compute_profiles"), dev, "post") else dev
    except Exception:  # noqa: BLE001
        return os.environ.get("ASTRO_GPU_DEVICE", "auto")
