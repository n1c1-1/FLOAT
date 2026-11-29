"""Workflow layers for Post: render a workflow's output folder with a base and slider positions, its masks, and export
the composed image.

* ``LayerService.render(folder, base, sliders, scale, region, part, blend)`` -> ``LayerImage(rgb, crop, info)``: the
  layer on the whole stack grid (or the asked region), uncropped, with the useful frame (``crop``). The folder is the
  Output block's result (render_simple: ``SimpleRenderEngine``) or, for the Stars block's images (``part`` starless,
  stars or combined), its result (star_removal: ``StarsRenderEngine``).
* The service keeps the engines it opened and drops the least recently used one when host memory runs short (or a
  byte budget is reached). A GPU out-of-memory error renders again on the CPU, with a note.
* ``masks(folder, scale, region)``: the H-alpha map of Post's mask parts.
* ``export_rgb(rgb, out_dir, options, wcs, origin, history)``: TIFF 16 / 32f, PNG 16, JPEG, FITS 32f with the WCS and
  the history in its header (rows stored bottom up, ROWORDER BOTTOM-UP: the reference program shows it the right way
  up, and FLOAT reads it back so), in sRGB, at full size or reduced, in
  a quarter turn or a mirror (never resampled), with a history file.
"""
from __future__ import annotations

import gc
import json
import os
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ..core import devices
from ..core.params import P, StageParams
from . import ops
from .simple import SimpleRenderEngine
from .sliders import availability, settings_at
from .stars import PARTS, CombinedStarsEngine, StarsRenderEngine, is_stars_folder

NOTE_CPU = "GPU memory full: rendered on the CPU"


@dataclass
class LayerImage:
    rgb: np.ndarray                      # (3, h, w) float32 display sRGB in [0, 1]: the grid (or region) at the scale
    crop: tuple[int, int, int, int]      # the useful frame (x0, x1, y0, y1), full-resolution pixels of the grid
    info: dict = field(default_factory=dict)


def layer_kind(folder: str | Path, part: str | None = None) -> str:
    """The slider kind of a layer (render/sliders.KINDS): its part for the Stars block's images, else simple
    (render_simple) or stacking (render_simple pulled from Stacking: no Color)."""
    d = Path(folder)
    if part is not None:
        if part not in PARTS:
            raise ValueError(f"unknown layer part {part!r} (allowed: {PARTS})")
        return part
    if (d / "prep_simple.json").exists():
        prep = json.loads((d / "prep_simple.json").read_text(encoding="utf-8"))
        return "stacking" if prep.get("exit") == "stacking" else "simple"
    raise FileNotFoundError(f"{d} holds no rendering preparation (prep_simple.json)")


def has_denoise(folder: str | Path) -> bool:
    """Whether the layer's workflow has Denoise (the noise slider)."""
    d = Path(folder)
    if (d / "prep_simple.json").exists():
        return bool(json.loads((d / "prep_simple.json").read_text(encoding="utf-8")).get("denoised"))
    return True


def origin_of(folder: str | Path) -> str:
    """Where the layer's image comes from (render/sliders.ORIGINS), as render_simple wrote it, or a fusion's Split
    stars block after it ("" for a folder made before they did)."""
    d = Path(folder)
    for name in ("prep_simple.json", "prep_stars.json"):
        if (d / name).exists():
            return str(json.loads((d / name).read_text(encoding="utf-8")).get("origin") or "")
    return ""


def open_engine(folder: str | Path, device: str = "cpu") -> SimpleRenderEngine:
    d = Path(folder)
    if is_stars_folder(d):
        return StarsRenderEngine(d, device=device)
    return SimpleRenderEngine(d, device=device)


def folder_bytes(folder: str | Path) -> int:
    """Host memory an engine on this folder takes, about: its arrays."""
    return sum(p.stat().st_size for p in Path(folder).iterdir() if p.suffix in (".npy", ".npz"))


def _smoothstep(x: torch.Tensor, a: float, b: float) -> torch.Tensor:
    t = ((x - a) / max(b - a, 1e-12)).clamp(0, 1)
    return t * t * (3 - 2 * t)


class LayerService:
    """The rendering engines of the workflow layers, by folder, the least recently used dropped first.

    ``device``: where engines render ('cpu', 'cuda:N'); ``budget_bytes``: the most host memory the engines may take
    (None: no limit); ``reserve_bytes``: host memory left free when an engine is opened."""

    def __init__(self, device: str = "cpu", budget_bytes: int | None = None, reserve_bytes: int = 2 << 30):
        self.device = device
        self.budget = budget_bytes
        self.reserve = reserve_bytes
        self._eng: OrderedDict[str, SimpleRenderEngine] = OrderedDict()
        self._size: dict[str, int] = {}
        self._on_cpu: set[str] = set()                     # folders that fell back to the CPU

    # ------------------------------------------------------------------ engines
    @staticmethod
    def _key(folder) -> str:
        return str(Path(folder).resolve())

    def loaded(self) -> list[str]:
        """The folders of the engines kept, least recently used first."""
        return list(self._eng)

    def engine(self, folder) -> SimpleRenderEngine:
        k = self._key(folder)
        if k in self._eng:
            self._eng.move_to_end(k)
            return self._eng[k]
        need = folder_bytes(k)
        self._make_room(need)
        eng = open_engine(k, "cpu" if k in self._on_cpu else self.device)
        self._eng[k], self._size[k] = eng, need
        return eng

    def combined_stars_engine(self, folder, stats_folder) -> CombinedStarsEngine:
        """The engine of a combination of stars' Output (``folder``) stretched with the statistics of the starless
        combination's Output (``stats_folder``); kept by the pair."""
        k = self._key(folder) + "|" + self._key(stats_folder)
        if k in self._eng:
            self._eng.move_to_end(k)
            return self._eng[k]
        need = folder_bytes(folder)
        self._make_room(need)
        eng = CombinedStarsEngine(folder, stats_folder, device=self.device)
        self._eng[k], self._size[k] = eng, need
        return eng

    def _make_room(self, need: int) -> None:
        import psutil
        while self._eng:
            over = self.budget is not None and sum(self._size.values()) + need > self.budget
            short = psutil.virtual_memory().available - need < self.reserve
            if not (over or short):
                break
            self.evict(next(iter(self._eng)))

    def evict(self, folder=None) -> None:
        """Drop one engine (the least recently used one by default), or all with folder='all'. A folder's engine goes
        with the combined stars' engines that read it (kept by the pair "stars|starless": review 10.2, the old
        combined stars showed after a new computation)."""
        if folder == "all":
            keys = list(self._eng)
        elif folder:
            k = self._key(folder)
            keys = [x for x in self._eng if x == k or k in x.split("|")]
        else:
            keys = [next(iter(self._eng), None)]
        for k in keys:
            if k in self._eng:
                del self._eng[k]
                self._size.pop(k, None)
        gc.collect()
        devices.empty_cache()

    def kind(self, folder, part: str | None = None) -> str:
        return layer_kind(folder, part)

    def sliders_of(self, folder, part: str | None = None) -> dict[str, str]:
        """Per slider, '' when the layer offers it, else the reason it is greyed."""
        return availability(layer_kind(folder, part), has_denoise(folder), origin_of(folder))

    # ------------------------------------------------------------------ rendering
    def _render(self, folder, s, scale, region=None, **kw):
        """(Layers, note): rendered on the service's device; on a GPU out-of-memory error, again on the CPU."""
        eng = self.engine(folder)
        try:
            return eng.render(s, scale, region, **kw), ""
        except Exception as e:  # noqa: BLE001 - a memory error, in each backend's own words
            if eng.dev.type == "cpu" or not devices.is_out_of_memory(e):
                raise
        k = self._key(folder)
        self.evict(k)
        self._on_cpu.add(k)
        return self.engine(k).render(s, scale, region, **kw), NOTE_CPU

    def settings(self, folder, base: Any = None, sliders: dict[str, float] | None = None, part: str | None = None,
                 blend: str | None = None, stretch: str | None = None):
        """The render settings of a layer: its base moved by its slider positions (and, recombined, the stars'
        blend); ``stretch``: its base stretch when it is not the automatic one (render/sliders.settings_at)."""
        s = settings_at(layer_kind(folder, part), base, sliders, has_denoise(folder), origin_of(folder), stretch)
        if blend and "blend" in type(s).model_fields:
            s = s.model_copy(update={"blend": type(s)(blend=blend).blend})
        return s

    def render(self, folder, base: Any = None, sliders: dict[str, float] | None = None, scale: float = 0.25,
               region=None, part: str | None = None, blend: str | None = None, stats_from=None,
               stretch: str | None = None, stop=None, **_kw) -> LayerImage:
        """A workflow layer at a scale (1, 1/2, 1/4...), or a region (x0, x1, y0, y1) of the full-resolution grid.
        ``part``: None (the Output block's image), or one of the Stars block's (from its folder): 'starless', 'stars',
        'combined'; ``blend``: how a combined layer puts its stars back (render/stars.BLENDS). ``stats_from``: the folder
        of a starless combination's Output, when ``folder`` is the Output of the combination of the stars (its stars
        alone, stretched with that image's statistics). ``stretch``: the layer's base stretch when it is not the
        automatic one ("arcsinh"), for the image that is not the stars alone. ``stop``: called between the long steps
        of a Stars block's image; it raises to abandon the rendering (Post's composition superseded)."""
        if stats_from is not None:
            return self._render_combined_stars(folder, stats_from, base, sliders, scale, region, blend)
        sp = "stars" if part == "carried" else part      # the light a Synthetic stars block carries: set as its stars
        kind = layer_kind(folder, sp)
        if (part is None) == is_stars_folder(folder):
            raise ValueError("the Stars block's images come from its folder, the others from the Output block's")
        s = self.settings(folder, base, sliders, sp, blend, stretch)
        t0 = time.perf_counter()
        kw = {"part": part} if part is not None else {}
        if stop is not None and is_stars_folder(folder):
            kw["stop"] = stop
        lay, note = self._render(folder, s, scale, region, **kw)
        rgb = lay.final.float().cpu().numpy()
        eng = self.engine(folder)
        info = {"kind": kind, "scale": lay.scale, "region": lay.info.get("region"), "part": part,
                "grid": [int(eng.W), int(eng.H)], "drizzle_scale": float(eng.SC), "device": str(eng.dev),
                "render_ms": round(1000 * (time.perf_counter() - t0), 1), "note": note,
                "settings": s.model_dump(mode="json")}
        return LayerImage(rgb, tuple(int(v) for v in eng.crop), info)

    def linear_stars(self, folder, scale: float = 1.0, region=None, stats_from=None) -> LayerImage:
        """The stars alone of a Stars block's folder (or of a combination of stars' Output, ``stats_from`` its starless
        combination's), linear, as the block computed them (render/stars.StarsRenderEngine.linear_stars)."""
        eng = self.combined_stars_engine(folder, stats_from) if stats_from is not None else self.engine(folder)
        lay = eng.linear_stars(scale, region)
        return LayerImage(lay.final.float().cpu().numpy(), tuple(int(v) for v in eng.crop),
                          {"part": "linear", "scale": lay.scale, "region": lay.info.get("region")})

    def _render_combined_stars(self, folder, stats_from, base, sliders, scale, region, blend) -> LayerImage:
        s = settings_at("stars", base, sliders, False, origin_of(folder))
        if blend:
            s = s.model_copy(update={"blend": type(s)(blend=blend).blend})
        t0 = time.perf_counter()
        eng = self.combined_stars_engine(folder, stats_from)
        lay = eng.render(s, scale, region, part="stars")
        rgb = lay.final.float().cpu().numpy()
        info = {"kind": "stars", "scale": lay.scale, "region": lay.info.get("region"), "part": "stars",
                "grid": [int(eng.W), int(eng.H)], "drizzle_scale": float(eng.SC), "device": str(eng.dev),
                "render_ms": round(1000 * (time.perf_counter() - t0), 1), "note": "",
                "settings": s.model_dump(mode="json")}
        return LayerImage(rgb, tuple(int(v) for v in eng.crop), info)

    # ------------------------------------------------------------------ masks
    def masks(self, folder, scale: float = 0.25, region=None) -> dict[str, np.ndarray | None]:
        """Post's data masks, float32 in [0, 1] on the grid at the scale (or the region): 'halpha', the H-alpha
        emission (0 at its median, 1 at its 97th percentile, smoothed)."""
        eng = self.engine(folder)
        f = max(1, int(round(1 / scale)))
        with torch.no_grad():
            return {"halpha": self._halpha(eng, f, region)}

    @staticmethod
    def _emission(eng, f: int, box) -> torch.Tensor:
        """The emission map on a box (x0, x1, y0, y1) of the grid, reduced by f: the red excess of the image (of the
        starless image for the Stars block's)."""
        x0, x1, y0, y1 = box
        a = eng._host["starless" if isinstance(eng, StarsRenderEngine) else "lin"][:, y0:y1, x0:x1].to(eng.dev).float()
        E = a[0] - a[1]
        if f > 1:
            h, w = E.shape[0] // f * f, E.shape[1] // f * f
            E = F.avg_pool2d(E[None, None, :h, :w], f)[0, 0]
        return ops.gaussian_blur(E, 6 / f)

    def _halpha(self, eng, f: int, region) -> np.ndarray:
        # the thresholds come from the whole field at 1/4, so that a region is the crop of the whole map
        E4 = self._emission(eng, 4, (0, eng.W, 0, eng.H))
        v4 = F.avg_pool2d(eng.valid_host[None, None, :E4.shape[0] * 4, :E4.shape[1] * 4].float(), 4)[0, 0] > 0.99
        q0, q1 = ops.percentile(E4, [50, 97], v4.to(E4.device))
        if region is None:
            E = self._emission(eng, f, (0, eng.W // f * f, 0, eng.H // f * f))
        else:
            x0, x1, y0, y1 = (int(v) // f * f for v in region)
            pad = 32 * f
            bx0, by0 = max(0, x0 - pad), max(0, y0 - pad)
            box = (bx0, min(eng.W // f * f, x1 + pad), by0, min(eng.H // f * f, y1 + pad))
            E = self._emission(eng, f, box)[(y0 - by0) // f:(y1 - by0) // f, (x0 - bx0) // f:(x1 - bx0) // f]
        return _smoothstep(E, q0, q1).cpu().numpy()


# ---------------------------------------------------------------------- export
FORMATS = ("tiff16", "tiff32f", "png16", "jpeg", "fits32f")
SIZES = (0, 2048, 4096)                  # long side in pixels; 0 = full resolution


class ExportOptions(StageParams):
    name: str = P("image", label="Name", help="Base name of the exported files.")
    formats: list[str] = P(["tiff16"], label="Formats", choices=list(FORMATS),
                           help="TIFF 16-bit, TIFF 32-bit float, PNG 16-bit, JPEG, FITS 32-bit float (with the "
                                "astrometric solution).")
    size: int = P(0, label="Size", choices=[str(v) for v in SIZES], unit="px",
                  help="Long side of the image; 0 = full resolution (the drizzled grid).")
    rot90: int = P(0, label="Rotation", ge=0, le=3, help="Quarter turns, counter-clockwise (never resampled).")
    flip: bool = P(False, label="Mirror", help="Vertical mirror, before the rotation.")
    jpeg_quality: int = P(93, label="JPEG quality", ge=50, le=100, help="Quality of the JPEG file (93 as in v1).")


def _icc() -> bytes:
    from PIL import ImageCms
    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


def _png_with_icc(path, icc: bytes) -> None:
    """Embed the profile in a written PNG as an iCCP chunk (right after IHDR; OpenCV writes none)."""
    import struct
    import zlib
    data = Path(path).read_bytes()
    body = b"sRGB" + bytes(2) + zlib.compress(icc)       # the name, its end, the compression method, the profile
    chunk = struct.pack(">I", len(body)) + b"iCCP" + body + struct.pack(">I", zlib.crc32(b"iCCP" + body) & 0xFFFFFFFF)
    cut = 8 + 8 + 13 + 4                                 # signature, IHDR's length and type, its data, its CRC
    Path(path).write_bytes(data[:cut] + chunk + data[cut:])


def _write_png16(path, hwc, icc: bytes) -> None:
    from ..io import cvfile                               # any path (review 13.1)
    cvfile.write(path, (hwc * 65535 + 0.5).astype(np.uint16)[:, :, ::-1])
    _png_with_icc(path, icc)


def _pixel_map(H: int, W: int, origin, k: int, flip: bool, zoom: float) -> np.ndarray:
    """3 x 3 matrix taking an exported pixel (x, y, 1), 0-based, to the grid pixel it shows."""
    T = np.array([[1.0, 0, origin[0]], [0, 1.0, origin[1]], [0, 0, 1]])
    if flip:
        T = T @ np.array([[1.0, 0, 0], [0, -1.0, H - 1], [0, 0, 1]])
    w = W
    for i in range(k % 4):                  # each quarter turn: rotated (x, y) <- (w - 1 - y, x) before it
        T = T @ np.array([[0, -1.0, w - 1], [1.0, 0, 0], [0, 0, 1]])
        w = H if i % 2 == 0 else W
    if zoom != 1:
        T = T @ np.array([[1 / zoom, 0, 0.5 / zoom - 0.5], [0, 1 / zoom, 0.5 / zoom - 0.5], [0, 0, 1]])
    return T


def oriented_wcs(header, H: int, W: int, origin=(0, 0), k: int = 0, flip: bool = False, zoom: float = 1.0):
    """The WCS header of an exported image: the grid's (``header``) for an image taken at ``origin`` of the grid
    (H x W before orientation), turned k quarter turns, mirrored, resized by ``zoom``. The distortion terms (SIP) are
    kept for a plain crop and dropped otherwise (noted in the header)."""
    from astropy.io import fits

    from ..core.wcsread import wcs_of
    w = wcs_of(header)
    T = _pixel_map(H, W, origin, k, flip, zoom)
    A, t = T[:2, :2], T[:2, 2]
    cd = w.wcs.cd if w.wcs.has_cd() else w.pixel_scale_matrix
    crpix = np.linalg.solve(A, np.asarray(w.wcs.crpix, float) - t - 1 + A @ np.ones(2))
    h = w.to_header(relax=True)
    for key in [c for c in h if c.startswith(("PC", "CD", "CDELT"))]:
        del h[key]
    pure_shift = np.allclose(A, np.eye(2))
    if not pure_shift:
        for key in [c for c in h if c[:2] in ("A_", "B_") or c[:3] in ("AP_", "BP_")]:
            del h[key]
        for i in (1, 2):
            h[f"CTYPE{i}"] = str(h[f"CTYPE{i}"]).replace("-SIP", "")
        if w.sip is not None:
            h["COMMENT"] = "distortion terms (SIP) left out: the image was turned or resized"
    newcd = cd @ A
    for i in range(2):
        h[f"CRPIX{i + 1}"] = float(crpix[i])
        for j in range(2):
            h[f"CD{i + 1}_{j + 1}"] = float(newcd[i, j])
    return fits.Header(h)


class WriteFailed(Exception):
    """A file of an export could not be written; the file there before, if any, is intact."""

    def __init__(self, name: str, why: str):
        super().__init__(f"{name}: {why}")
        self.name, self.why = name, why


#: the replacement of the file, when the system refuses it for a moment (another program reading it)
REPLACE_TRIES, REPLACE_WAIT = 6, 0.25


def _safely(p: Path, write) -> None:
    """``write(a temporary path)`` in the same folder (its suffix says the format), which then takes the final name in
    one step: a failure leaves the file there before as it was (issue #85)."""
    tmp = p.with_name(f"{p.stem}.writing{p.suffix}")
    try:
        write(tmp)
        for attempt in range(REPLACE_TRIES):
            try:
                os.replace(tmp, p)
                break
            except OSError:
                if attempt == REPLACE_TRIES - 1:
                    raise
                time.sleep(REPLACE_WAIT)
    except OSError as e:
        raise WriteFailed(p.name, f"{type(e).__name__}: {e}") from e
    finally:
        tmp.unlink(missing_ok=True)


def export_rgb(rgb: np.ndarray, out_dir: str | Path, options: ExportOptions | dict | None = None, wcs=None,
               origin=(0, 0), history: dict | None = None, progress=lambda f, m: None,
               facts: dict | None = None) -> list[Path]:
    """Write a composed image (3, H, W), display sRGB in [0, 1]. ``wcs``: the grid's astrometric solution (a FITS
    header, a WCS or a wcs.fits path) for the FITS file; ``origin``: the grid pixel of rgb[:, 0, 0] (the crop);
    ``history``: written beside the images as <name>_history.json (<file>.history.json when one file is written). ``facts``: what the FITS header says of the shot
    (``target``, ``date_obs``, ``exposure_s``: the total), each written when known. Returns the files written."""
    import cv2
    import tifffile
    from PIL import Image

    o = options if isinstance(options, ExportOptions) else ExportOptions(**(options or {}))
    bad = [f for f in o.formats if f not in FORMATS]
    if bad:
        raise ValueError(f"unknown export format(s) {bad} (allowed: {FORMATS})")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    img = np.asarray(rgb, np.float32)
    if img.ndim != 3 or img.shape[0] != 3:
        raise ValueError(f"expected a (3, H, W) image, got {img.shape}")
    H, W = img.shape[1:]
    if o.flip:
        img = img[:, ::-1]
    img = np.ascontiguousarray(np.rot90(img, o.rot90, axes=(1, 2)))
    zoom = 1.0
    if o.size and max(img.shape[1:]) > o.size:
        zoom = o.size / max(img.shape[1:])
        size = (max(1, round(img.shape[2] * zoom)), max(1, round(img.shape[1] * zoom)))
        img = np.stack([cv2.resize(c, size, interpolation=cv2.INTER_AREA) for c in img])
    img = np.clip(img, 0, 1)
    hwc = np.ascontiguousarray(img.transpose(1, 2, 0))
    icc = _icc()
    files = []
    for i, fmt in enumerate(o.formats):
        progress(0.1 + 0.8 * i / len(o.formats), f"writing {fmt}")
        if fmt == "tiff16":
            p = out_dir / f"{o.name}_16bit.tif"
            _safely(p, lambda t: tifffile.imwrite(t, (hwc * 65535 + 0.5).astype(np.uint16), photometric="rgb",
                                                  iccprofile=icc, compression="zlib"))
        elif fmt == "tiff32f":
            p = out_dir / f"{o.name}_32bit_float.tif"
            _safely(p, lambda t: tifffile.imwrite(t, hwc, photometric="rgb", iccprofile=icc, compression="zlib"))
        elif fmt == "png16":
            p = out_dir / f"{o.name}.png"
            _safely(p, lambda t: _write_png16(t, hwc, icc))
        elif fmt == "jpeg":
            p = out_dir / f"{o.name}.jpg"
            _safely(p, lambda t: Image.fromarray((hwc * 255 + 0.5).astype(np.uint8)).save(t, quality=o.jpeg_quality,
                                                                                          subsampling=0,      # 4:4:4: the colour of a star is not smeared
                                                                                          icc_profile=icc))
        else:
            from astropy.io import fits
            p = out_dir / f"{o.name}.fits"
            hdr = fits.Header()
            if wcs is not None:
                hdr = oriented_wcs(_wcs_header(wcs), H, W, origin, o.rot90, o.flip, zoom)
            # the rows bottom up, as FITS has them (the reference program shows the first row at the bottom and ignores ROWORDER for
            # display): the solution follows, exactly (the SIP distortion terms too)
            hdr = flip_rows_wcs(hdr, img.shape[1]) if wcs is not None else hdr
            hdr["COLORSPC"] = ("sRGB", "display-referred, non-linear")
            hdr["ROWORDER"] = ("BOTTOM-UP", "first row is the bottom of the image")
            hdr["PROGRAM"] = ("FLOAT", "Post export")
            f = facts or {}
            if f.get("target"):
                hdr["OBJECT"] = (_ascii(f["target"]), "target")
            if f.get("date_obs"):
                hdr["DATE-OBS"] = (_ascii(f["date_obs"]), "first frame's date")
            if f.get("date_end"):
                hdr["DATE-END"] = (_ascii(f["date_end"]), "end of the last frame's exposure")
            if f.get("exposure_s"):                     # the sum of the exposures of the frames stacked (as Siril's LIVETIME)
                hdr["EXPTIME"] = (float(f["exposure_s"]), "[s] total exposure of the frames stacked")
                hdr["LIVETIME"] = (float(f["exposure_s"]), "[s] sum of the frames' exposures")
            if f.get("stackcnt"):
                hdr["STACKCNT"] = (int(f["stackcnt"]), "frames stacked")
            for part in f.get("parts") or []:
                shared = f", {part['shared']} also in an earlier row" if part.get("shared") else ""
                hdr.add_history(_ascii(f"exposure {part['name']}: {part['frames']} frames, {float(part['seconds']):g} s"
                                       f"{shared}"))
            if history is not None:
                hdr["DATE"] = (str(history.get("created") or "")[:19], "export date")
                for line in history_lines(history):
                    hdr.add_history(line)
            _safely(p, lambda t: fits.PrimaryHDU(np.ascontiguousarray(img[:, ::-1], np.float32),
                                                 header=hdr).writeto(t, overwrite=True))
        files.append(p)
    if history is not None:
        # one file written: its history carries its full name (a JPEG export does not overwrite the FITS's); several
        # files: the one history of the export, named after the version
        p = out_dir / (f"{files[0].name}.history.json" if len(files) == 1 else f"{o.name}_history.json")
        p.write_text(json.dumps(history, indent=1, default=str), encoding="utf-8")
        files.append(p)
    progress(1.0, "done")
    return files


def flip_rows_wcs(header, H: int):
    """The WCS header of an image whose H rows are put in the reverse order (row y becomes H - 1 - y): CRPIX2 mirrored,
    the second column of CD negated and each SIP term multiplied by the sign its power of v takes (v becomes -v'), so
    that every pixel keeps its exact sky position."""
    import re

    from astropy.io import fits
    h = fits.Header(header, copy=True)
    h["CRPIX2"] = H + 1 - float(h["CRPIX2"])
    form = "CD" if any(f"CD{i}_{j}" in h for i in (1, 2) for j in (1, 2)) else "PC"
    for i in (1, 2):                                     # (a PC matrix left out is the identity)
        h[f"{form}{i}_2"] = -float(h.get(f"{form}{i}_2", 1.0 if form == "PC" and i == 2 else 0.0))
    for key in list(h.keys()):
        m = re.fullmatch(r"(A|B|AP|BP)_(\d+)_(\d+)", key)
        if not m:
            continue
        q = int(m.group(3))
        sign = (-1) ** q * (-1 if m.group(1) in ("B", "BP") else 1)   # B and BP are corrections of v: one sign more
        h[key] = sign * float(h[key])
    return h


def _ascii(text) -> str:
    """A FITS header holds ASCII only: accents dropped, the rest replaced."""
    import unicodedata
    t = unicodedata.normalize("NFKD", str(text).replace("·", "-")).encode("ascii", "ignore").decode("ascii")
    return t if t.strip() else "?"


def history_lines(history: dict) -> list[str]:
    """The processing history of an export as the HISTORY lines of a FITS header: the project, the canvas, then the
    composition from the bottom up (each layer, its settings, its own filters, the filters on everything below)."""
    def curves(c) -> str:                                  # {'RGB/K': {'pts': [...], 'interp': 'Akima'}} -> "RGB/K: 2 points, Akima"
        parts = []
        for ch, v in (c.items() if isinstance(c, dict) else []):
            n = len(v.get("pts") or []) if isinstance(v, dict) else 0
            parts.append(f"{ch}: {n} point{'' if n == 1 else 's'}" + (f", {v['interp']}" if isinstance(v, dict) and v.get("interp") else ""))
        return " / ".join(parts)

    def fmt(d: dict) -> str:
        return ", ".join(f"curves {curves(v)}" if k == "curves" and isinstance(v, dict) else
                         f"{k}={v:g}" if isinstance(v, (int, float)) and not isinstance(v, bool) else f"{k}={v}"
                         for k, v in sorted((d or {}).items()))

    lines = [f"FLOAT Post export, {history.get('created', '')}", f"project: {history.get('project', '')}"]
    cv = history.get("canvas")
    if cv:
        lines.append(f"canvas {cv['width']} x {cv['height']} px at {tuple(cv['origin'])} of the stack grid")
    wf = history.get("workflow")
    if isinstance(wf, dict):                              # one workflow's export (api.export_workflow)
        sl = fmt({k: round(float(v) - 2, 2) for k, v in (history.get("sliders") or {}).items()})
        lines.append(f"workflow {wf.get('id')} {wf.get('name', '')}; base {history.get('base')}"
                     + (f"; sliders {sl}" if sl else ""))
    layers = list(history.get("layers") or [])
    wfs = history.get("workflows") or {}
    for lay in reversed(layers):                          # bottom first: the order of the composition
        if not isinstance(lay, dict):
            lines.append(f"layer {lay}")
            continue
        if lay.get("kind") == "filter" and lay.get("target"):
            continue
        state = "" if lay.get("visible", True) else " (hidden)"
        blend = f"{lay.get('mode', 'Normal')} {float(lay.get('opacity', 100)):g}%"
        mask = ", masked" if lay.get("mask") else ""
        if lay.get("side_masks"):
            mask += ", side masks: " + ", ".join(sorted(lay["side_masks"]))
        if lay.get("kind") == "filter":
            lines.append(f"filter on everything below: {lay.get('name')}{state}, {blend}{mask}; {fmt(lay.get('params'))}")
            continue
        if lay.get("kind") == "workflow":
            w = wfs.get(str(lay.get("pid"))) or {}
            src = f"workflow {lay.get('pid')}" + (f" ({w['folder']})" if w.get("folder") else "")
            extra = f"; base {lay['base']}" if lay.get("base") else ""
            extra += f"; part {lay['part']}" if lay.get("part") else ""
            extra += f"; stretch {lay['stretch']}" if lay.get("stretch") else ""
        else:
            src = f"stage image {lay.get('key')}"
            extra = "" if lay.get("linked", True) else "; channels stretched apart"
        sl = fmt({k: round(v - 2, 2) for k, v in (lay.get("sliders") or {}).items()})
        lines.append(f"layer {lay.get('name')}{state}: {src}, {blend}{mask}{extra}" + (f"; sliders {sl}" if sl else ""))
        for f in [x for x in layers if x.get("kind") == "filter" and x.get("target") == lay.get("id")][::-1]:
            fs = "" if f.get("visible", True) else " (hidden)"
            side = {"stars": "stars only", "starless": "starless image only", "real": "real stars only"}.get(f.get("sub"), "")
            lines.append(f"  its filter {f.get('name')}{fs}{', ' + side if side else ''}, {f.get('mode', 'Normal')} "
                         f"{float(f.get('opacity', 100)):g}%{', masked' if f.get('mask') else ''}; {fmt(f.get('params'))}")
    return [part for x in lines for part in _cards(_ascii(x))]


_CARD = 70                                                    # a HISTORY card holds 72 characters


def _cards(line: str, width: int = _CARD) -> list[str]:
    """One history line as whole statements that fit a FITS card: cut at its clause boundaries ("; " first, then ", "),
    never inside a phrase; the continuation cards are indented two spaces."""
    if len(line) <= width:
        return [line]
    return [c for x in _clauses(line, width) for c in _words(x, width)]


def _words(card: str, width: int) -> list[str]:
    """A card still too long (no clause boundary left to cut at): cut at word boundaries, continuation cards indented
    two spaces like the others."""
    if len(card) <= width:
        return [card]
    import textwrap
    lead = "  " if card.startswith("  ") else ""
    return textwrap.wrap(card.strip(), width, initial_indent=lead, subsequent_indent="  ", break_long_words=True, break_on_hyphens=False)


def _clauses(line: str, width: int) -> list[str]:
    out: list[str] = []
    for sep in ("; ", ", "):
        clauses = line.split(sep)
        if len(clauses) > 1:
            break
    else:
        return [line]
    cur = ""
    for i, c in enumerate(clauses):
        piece = c + (sep.strip() if i < len(clauses) - 1 else "")
        trial = piece if not cur else cur + " " + piece
        if cur and len(trial) > width:
            out.append(cur)
            cur = "  " + piece
        else:
            cur = trial
    out.append(cur)
    # a clause still too long on its own is cut again at the next boundary kind
    return [c for x in out for c in (_clauses(x, width) if len(x) > width and sep == "; " else [x])]


def _wcs_header(wcs):
    from astropy.io import fits
    from astropy.wcs import WCS
    if isinstance(wcs, WCS):
        return wcs.to_header(relax=True)
    if isinstance(wcs, (str, Path)):
        return fits.getheader(wcs)
    return wcs
