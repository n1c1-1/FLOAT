"""An image source (issue #43): a workflow that starts from an image file instead of the sessions' frames.

The image (FITS or TIFF, linear: straight out of a stack) is written as a stack result, which the later stages read
as "stack" (core/workflow.PROVIDES): drz_full.npy (3, H, W), drz_weight.npy (all ones: every pixel covered),
drz_meta.json (scale 1: the image is at its own scale). It has no half-stacks: Denoise is greyed, and Stars takes its
noise unit from the image itself (stages/star_removal.py).

An image already stretched (issue #174; stages/unstretch.py): when its FITS header lists the stretches applied and every
one can be inverted exactly, it is brought back to linear automatically (one line of the log); otherwise it is read as
it is, said by a warning on the block, and "Estimated" (``unstretch``) can bring it back by an estimated inverse.

A monochrome image is given its one channel three times. Values in [0, 1] are brought to the range of a 16-bit
sensor's (x 65535), so that the levels the later stages measure are of the size they meet in a stack.
"""
from __future__ import annotations

import functools
from pathlib import Path

import numpy as np

from pydantic import field_validator

from ..core.params import P, StageParams
from ..core.stage import Context, Stage, StageError
from ..io.frames import picture_bottom_up, picture_top_first

FORMATS = (".fits", ".fit", ".fts", ".tif", ".tiff", ".png", ".jpg", ".jpeg")
#: the first bytes of each format (GUI exploration 7.3: a text file or a missing one is refused with its reason)
MAGIC = {".fits": (b"SIMPLE",), ".fit": (b"SIMPLE",), ".fts": (b"SIMPLE",),
         ".tif": (b"II*\0", b"MM\0*", b"II+\0", b"MM\0+"), ".tiff": (b"II*\0", b"MM\0*", b"II+\0", b"MM\0+"),
         ".png": (b"\x89PNG",), ".jpg": (b"\xff\xd8\xff",), ".jpeg": (b"\xff\xd8\xff",)}
#: an 8 or 16-bit picture: stretched by nature (GUI exploration 1.7)
STRETCHED_FORMATS = (".png", ".jpg", ".jpeg")


def stretched_by_nature(path: str | Path) -> bool:
    """Whether a file can only be a stretched picture: a PNG or JPEG, or an 8-bit TIFF (a stack is never stored on 8
    bits; GUI exploration round 3: an 8-bit TIFF stayed "Linear" where the same photo in PNG was "Stretched"). Reads
    the TIFF's first page header only."""
    p = Path(str(path or ""))
    suf = p.suffix.lower()
    if suf in STRETCHED_FORMATS:
        return True
    if suf not in (".tif", ".tiff"):
        return False
    try:
        import tifffile
        with tifffile.TiffFile(p) as t:
            return t.pages[0].bitspersample <= 8
    except Exception:  # noqa: BLE001 - a TIFF that cannot be read: its problem is said elsewhere (image_problem)
        return False


def image_problem(path: str | Path) -> str:
    """Why a file cannot be an Image block's image, in plain English ("{name}" to fill in), or "" when it can: none
    chosen, not found, not a format read here, or its content not of its format (a text file renamed)."""
    if not str(path or "").strip():
        return "No image file chosen yet."
    p = Path(str(path).strip())
    if not p.is_file():
        return "File not found: {name}"
    suf = p.suffix.lower()
    if suf not in FORMATS:
        return "{name} is not an image this version reads (FITS, TIFF, PNG or JPEG)."
    try:
        with open(p, "rb") as f:
            head = f.read(8)
        if any(head.startswith(m) for m in MAGIC[suf]) and suf in (".fits", ".fit", ".fts") and _fits_damaged(p):
            return "{name} cannot be read: the file is damaged."
    except OSError:
        return "{name} cannot be read."
    if not any(head.startswith(m) for m in MAGIC[suf]):
        return "{name} is not an image: its content is not that of its format."
    return ""


def _fits_damaged(p: Path) -> bool:
    """Whether a FITS file is cut or damaged (GUI exploration round 2: said before the run, as a missing file is): its
    header has no END card, or the file is shorter than the data its header declares. Reads only the header."""
    size = p.stat().st_size
    cards: dict[str, str] = {}
    n = 0
    with open(p, "rb") as f:
        while True:
            block = f.read(2880)
            if len(block) < 2880 or n >= 1000:           # no END in what there is (or an absurd header)
                return True
            n += 1
            for i in range(0, 2880, 80):
                card = block[i:i + 80].decode("ascii", "replace")
                key = card[:8].strip()
                if key == "END":
                    try:
                        bitpix = abs(int(cards.get("BITPIX", "0")))
                        dims = [int(cards.get(f"NAXIS{k}", "0")) for k in range(1, int(cards.get("NAXIS", "0")) + 1)]
                    except ValueError:
                        return True
                    data = bitpix // 8 * int(np.prod(dims)) if dims else 0
                    return size < n * 2880 + data
                if card[8:10] == "= ":
                    cards[key] = card[10:].split("/")[0].strip()


class ImageParams(StageParams):
    path: str = P("", label="Image file", help="The image this workflow starts from (FITS or TIFF).")
    stretched: bool = P(False, label="Already stretched", level="internal",
                        help="The image is already stretched (not linear): it goes to Post, or to Split stars, as "
                             "it is.")
    unstretch: str = P("", label="Undo stretch", level="internal",
                       help="\"estimated\": the image is brought back to linear by an estimated inverse of its stretch "
                            "(issue #174). Left empty, a stretch the file's header lists exactly is still undone.")
    zone: list[int] | None = P(None, label="Crop zone", level="internal",
                               help="The part of the image kept, in its pixels (left, top, right, bottom, top row "
                                    "first): set by a Crop block right after the Image. None: the whole image.")

    @field_validator("zone")
    @classmethod
    def _zone(cls, v):
        if v is not None and (len(v) != 4 or v[2] <= v[0] or v[3] <= v[1] or min(v) < 0):
            raise ValueError(f"zone: left, top, right, bottom expected, not {v}")
        return v


#: the plate solution of the file's header, in the pixels of the image as it is read (top row first, after its Crop),
#: written beside the image: what Astrometry starts from and what Align on's plate method reads
FILE_WCS = "file_wcs.fits"


def _image_header(path: str | Path):
    """The header of a FITS file's image (its first HDU with two axes or more), None for any other file."""
    p = Path(str(path or "").strip())
    if p.suffix.lower() not in (".fits", ".fit", ".fts"):
        return None
    from astropy.io import fits
    with fits.open(p, memmap=True, lazy_load_hdus=True) as h:
        hd = next((x.header for x in h if int(x.header.get("NAXIS", 0)) >= 2), None)
    return hd.copy() if hd is not None else None


def flux_calibration(path: str | Path) -> dict | None:
    """The flux calibration a FITS image's header carries, None when it has none: the inverse sensitivity PHOTFLAM
    (the flux density F_lambda, erg/s/cm2/Angstrom, of one unit of the image's values: a count rate for a space
    telescope's drizzled image) and the filter's pivot wavelength PHOTPLAM (Angstrom), the keywords of the Hubble
    Space Telescope's calibrated products (STScI, ACS and WFC3 Data Handbooks, "Photometric calibration"); PHOTBW, the
    filter's width, kept when there. ``to_fnu``: what one unit of the values is in F_nu up to a constant (PHOTFLAM x
    PHOTPLAM^2; F_nu = F_lambda lambda^2 / c), the AB system: a source of flat F_nu has the same value in every filter
    so scaled, as in the SDSS calibrated fluxes the colour images of Lupton et al. 2004 (PASP 116, 133) are made from."""
    try:
        hd = _image_header(path)
    except Exception:  # noqa: BLE001 - a header that cannot be read carries no calibration
        return None
    if hd is None:
        return None
    try:
        flam, plam = float(hd.get("PHOTFLAM") or 0.0), float(hd.get("PHOTPLAM") or 0.0)
        bw = float(hd.get("PHOTBW") or 0.0)
    except (TypeError, ValueError):
        return None
    if not (flam > 0 and plam > 0 and np.isfinite(flam) and np.isfinite(plam)):
        return None
    return {"photflam": flam, "photplam": plam, "photbw": bw, "to_fnu": flam * plam ** 2}


def image_plate(path: str | Path, zone: list[int] | None = None):
    """The plate solution in an image file's header (astropy WCS, read by core.wcsread), in the pixels of the image as
    FLOAT reads it: top row first (read_image turns a file stored bottom up), then cut to ``zone`` (left, top, right,
    bottom) with its reference pixel moved by the zone's corner (astropy's WCS.slice). None when the header has none.
    A file stored bottom up has its second axis reversed (its reference pixel H + 1 - CRPIX2, the matrix's second
    column negated); with a distortion polynomial, the solution is fitted again on a grid of the image's pixels."""
    from ..core.wcsread import wcs_of
    try:
        hd = _image_header(path)
        if hd is None:
            return None
        w = wcs_of(hd, celestial=True)
    except Exception:  # noqa: BLE001 - a header astropy cannot read as a solution: none
        return None
    if not w.has_celestial or not w.wcs.ctype[0].strip():
        return None
    W, H = int(hd["NAXIS1"]), int(hd["NAXIS2"])
    x0, y0, x1, y1 = zone if zone else (0, 0, W, H)
    if picture_bottom_up(hd):
        if w.sip is not None:
            from astropy.wcs.utils import fit_wcs_from_points
            u, v = np.meshgrid(np.linspace(0, x1 - x0 - 1, 24), np.linspace(0, y1 - y0 - 1, 24))
            sky = w.pixel_to_world(u.ravel() + x0, (H - 1) - (v.ravel() + y0))
            return fit_wcs_from_points((u.ravel(), v.ravel()), sky, projection="TAN", sip_degree=w.sip.a_order)
        w = w.deepcopy()
        if w.wcs.has_cd():
            cd = w.wcs.cd.copy()
            cd[:, 1] *= -1
            w.wcs.cd = cd
        else:
            pc = w.wcs.get_pc().copy()
            pc[:, 1] *= -1
            w.wcs.pc = pc
        w.wcs.crpix = [w.wcs.crpix[0], H + 1 - w.wcs.crpix[1]]
    return w.slice((slice(y0, y1), slice(x0, x1))) if zone else w


def bottom_up(path: str | Path) -> bool:
    """Whether a FITS file's image is stored bottom up (io/frames.picture_bottom_up: unless ROWORDER = TOP-DOWN in the
    header of its first image), read once per file state (its headers only)."""
    p = Path(str(path or "").strip())
    if p.suffix.lower() not in (".fits", ".fit", ".fts"):
        return False
    try:
        st = p.stat()
    except OSError:
        return False
    return _bottom_up(str(p), st.st_mtime_ns, st.st_size)


@functools.lru_cache(maxsize=64)
def _bottom_up(path: str, _mtime: int, _size: int) -> bool:
    try:
        from astropy.io import fits
        with fits.open(path, memmap=True, lazy_load_hdus=True) as h:
            hd = next((x.header for x in h if int(x.header.get("NAXIS", 0)) >= 2), None)
    except Exception:  # noqa: BLE001 - a file that cannot be read fails in the run, with its reason
        return False
    return hd is not None and picture_bottom_up(hd)


def sky_grid(path: str | Path, zone: list[int] | None = None) -> list | None:
    """The pixel grid of an image file read from its plate solution, after its Crop (``zone``): ["sky", width,
    height, [[ra, dec] of its four corners and its centre, as the image is read: top row first], its pixel size in
    degrees]; None when the file is not a FITS with a celestial solution in the header of its image. Two images whose
    grids agree within a fraction of a pixel (``same_sky_grid``) are on one grid: already registered images (a
    mosaic's filters drizzled onto one frame) are combined as they are. Reads the header only, once per file state."""
    p = Path(str(path or "").strip())
    if p.suffix.lower() not in (".fits", ".fit", ".fts"):
        return None
    try:
        st = p.stat()
    except OSError:
        return None
    return _sky_grid(str(p), st.st_mtime_ns, st.st_size, tuple(zone) if zone else None)


@functools.lru_cache(maxsize=64)
def _sky_grid(path: str, _mtime: int, _size: int, zone: tuple | None) -> list | None:
    try:
        from astropy.io import fits

        from ..core.wcsread import wcs_of
        with fits.open(path, memmap=True, lazy_load_hdus=True) as h:
            hd = next((x.header.copy() for x in h if int(x.header.get("NAXIS", 0)) >= 2), None)
        if hd is None:
            return None
        w = wcs_of(hd, celestial=True)
        if not w.has_celestial or not w.wcs.ctype[0].strip():
            return None
        W, H = int(hd["NAXIS1"]), int(hd["NAXIS2"])
        x0, y0, x1, y1 = zone if zone else (0, 0, W, H)      # the part kept, top row first
        xs = np.array([x0, x1 - 1, x0, x1 - 1, (x0 + x1 - 1) / 2], np.float64)
        ys = np.array([y0, y0, y1 - 1, y1 - 1, (y0 + y1 - 1) / 2], np.float64)
        if picture_bottom_up(hd):                      # read top row first (read_image): the file's row H-1-y
            ys = (H - 1) - ys
        ra, dec = w.all_pix2world(xs, ys, 0)
        # degrees per pixel (a Quantity in degrees with recent astropy, a plain number before)
        scale = float(np.mean([abs(float(getattr(s, "value", s))) for s in w.proj_plane_pixel_scales()]))
        if not (np.all(np.isfinite(ra)) and np.all(np.isfinite(dec)) and scale > 0):
            return None
    except Exception:  # noqa: BLE001 - a header that gives no usable solution: the file is its own grid
        return None
    return ["sky", x1 - x0, y1 - y0, [[float(a), float(d)] for a, d in zip(ra, dec)], scale]


#: two images' plate solutions agree when their corners and centre fall within this share of a pixel
SKY_GRID_TOLERANCE = 0.1


def same_sky_grid(a, b) -> bool:
    """Whether two grids of ``sky_grid`` are one: the same size, and the corners and centre of one within
    SKY_GRID_TOLERANCE pixel of the other's on the sky."""
    if not (isinstance(a, list) and isinstance(b, list) and len(a) == len(b) == 5 and a[0] == b[0] == "sky"):
        return False
    if a[1:3] != b[1:3]:
        return False
    pa, pb = np.radians(np.asarray(a[3], np.float64)), np.radians(np.asarray(b[3], np.float64))
    # the angle between the points (haversine), in pixels of the finer grid
    h = np.sin((pb[:, 1] - pa[:, 1]) / 2) ** 2 + np.cos(pa[:, 1]) * np.cos(pb[:, 1]) * np.sin((pb[:, 0] - pa[:, 0]) / 2) ** 2
    sep = np.degrees(2 * np.arcsin(np.sqrt(np.clip(h, 0, 1))))
    return bool(np.all(sep <= SKY_GRID_TOLERANCE * min(float(a[4]), float(b[4]))))


def read_image(path: str | Path) -> np.ndarray:
    """(3, H, W) float32 of an image file: FITS (its first image) or TIFF; a monochrome image on three channels."""
    path = Path(path)
    suf = path.suffix.lower()
    if suf in (".fits", ".fit", ".fts"):
        from astropy.io import fits
        with fits.open(path, memmap=False) as h:
            hdu = next((x for x in h if x.data is not None and x.data.ndim >= 2), None)
            if hdu is None:
                raise StageError(f"no image in {path.name}")
            a = np.asarray(hdu.data, np.float32)
            hd = hdu.header
        if a.ndim == 3 and a.shape[0] not in (1, 3) and a.shape[-1] in (1, 3):
            a = np.moveaxis(a, -1, 0)
        a = picture_top_first(a, hd)            # stored bottom up unless ROWORDER = TOP-DOWN (the FITS standard)
    elif suf in (".tif", ".tiff"):
        import tifffile
        a = np.asarray(tifffile.imread(path), np.float32)
        if a.ndim == 3 and a.shape[-1] in (1, 3, 4):
            a = np.moveaxis(a[..., :3], -1, 0)
    elif suf in (".png", ".jpg", ".jpeg"):            # a stretched image (8 or 16 bits)
        from ..io import cvfile                           # any path (review 13.1)
        try:
            a = cvfile.read(path)
        except OSError as e:
            raise StageError(f"{path.name}: the image cannot be read") from e
        a = a.astype(np.float32)
        a = np.moveaxis(a[..., :3][..., ::-1], -1, 0) if a.ndim == 3 else a
    else:
        raise StageError(f"{path.name}: not an image this version reads (FITS, TIFF, PNG or JPEG)")
    if a.ndim == 2:
        a = a[None]
    if a.ndim != 3 or a.shape[0] not in (1, 3):
        raise StageError(f"{path.name}: an image of shape {a.shape} is neither monochrome nor colour")
    if a.shape[0] == 1:
        a = np.repeat(a, 3, axis=0)
    return a


class ImageSource(Stage):
    name = "image"
    title = "Image"
    description = ("Starts the workflow from an image file (a linear stack): the blocks after it read it as they read "
                   "a stack.")
    Params = ImageParams
    # a FITS stored bottom up is read top row first (it was read upside down): its key says so (core/store.source_part,
    # "rows-up-1"), no other key moves; since issue #174 a FITS without ROWORDER counts as stored bottom up (the FITS
    # standard, the reference program's stacks), so its key takes the mark too and it is read again
    # 2: the file's plate solution is written beside the image, in its pixels (FILE_WCS): Astrometry starts from it
    # 3: its full scale is written with it ("full_scale": 65535 for values brought from 0-1, else its brightest value)
    # 4: the flux calibration of its header is written with it ("flux", ``flux_calibration``): a combination puts its
    # filters in one flux system by it
    version = "4"
    key_label = "1"     # the keys' label, frozen (core/stage.Stage.key_label): never change it

    def run(self, ctx: Context, p: ImageParams) -> None:
        if not p.path:
            raise StageError("no image file: choose the image this workflow starts from")
        if not Path(p.path).is_file():
            raise StageError(f"the image file is not there: {p.path}")
        a = read_image(p.path)
        a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
        if p.zone is not None:                          # a Crop block after the Image: only its zone is read on
            a = self.cut(ctx, p, a)
        self.plate(ctx, p)
        if p.stretched:
            self.stretched(ctx, p, a)
            return
        undone = self.unstretched(ctx, p, a)
        if undone is not None:
            a = undone                                  # back in 0-1, like a linear float image
        top = float(np.percentile(a, 99.99)) if a.size else 0.0
        factor = 65535.0 if undone is not None or 0 < top <= 1.5 else 1.0
        if factor != 1.0:
            a = a * np.float32(factor)
        _c, H, W = a.shape
        # the image's full scale, the unit of its values for the steps that read them as a share of it (a
        # combination's linear match and saturation, stages/combine.py): 65535 for values brought from 0-1; for an
        # image of other units (a space telescope's electrons per second), its brightest value, as a float image whose
        # values exceed 1 is read by its maximum
        full = 65535.0 if factor != 1.0 else max(float(a.max()) if a.size else 1.0, 1e-12)
        ctx.save("drz_full.npy", a.astype(np.float32))
        ctx.save("drz_weight.npy", np.ones((3, H, W), np.float32))
        from .unstretch import colour_line
        said = colour_line(p.path)                     # the colours the header says were calibrated (the Output keeps them)
        flux = flux_calibration(p.path)
        if flux is not None:                            # one unit of the values as read (after the factor) in F_nu
            flux["to_fnu"] /= factor
            ctx.metric("flux_calibration", True)
            ctx.log(f"flux calibration in the header: PHOTFLAM {flux['photflam']:.5g}, pivot wavelength "
                    f"{flux['photplam']:.1f} A")
        ctx.save_json("drz_meta.json", {"scale": 1.0, "source": "image", "file": Path(p.path).name,
                                        "factor": factor, "full_scale": full, "height": H, "width": W} | (
                                           {"colour_calibrated": said} if said else {}) | (
                                           {"flux": flux} if flux is not None else {}) | (
                                           {"zone": list(p.zone)} if p.zone is not None else {}))
        if said:
            ctx.metric("colour_calibrated", True)
            ctx.log(f"colours calibrated, from the header ({said}): the Output does not balance them again")
        ctx.metric("width", W)
        ctx.metric("height", H)
        ctx.metric("factor", factor)
        ctx.log(f"image {Path(p.path).name}: {W} x {H}")
        v = np.moveaxis(a, 0, -1)
        lo, hi = np.percentile(v, 1), np.percentile(v, 99.5)
        ctx.preview("image", np.clip((v - lo) / max(hi - lo, 1e-6), 0, 1) ** 0.5)

    def cut(self, ctx: Context, p: ImageParams, a: np.ndarray) -> np.ndarray:
        """The image's zone (a Crop block after the Image)."""
        _c, H, W = a.shape
        x0, y0, x1, y1 = p.zone
        if x1 > W or y1 > H:
            raise StageError(f"the crop zone {list(p.zone)} goes beyond the image ({W} x {H})")
        ctx.log(f"cropped to x {x0}-{x1}, y {y0}-{y1} of {W} x {H}")
        return np.ascontiguousarray(a[:, y0:y1, x0:x1])

    @staticmethod
    def plate(ctx: Context, p: ImageParams) -> None:
        """The file's plate solution, when its header has one, written beside the image in its pixels (FILE_WCS: top
        row first, its reference pixel moved by the crop's corner): a solution read from the file stays true of the
        image as the later blocks read it."""
        w = image_plate(p.path, p.zone)
        if w is None:
            return
        from astropy.io import fits
        fits.PrimaryHDU(header=w.to_header(relax=True)).writeto(ctx.out(FILE_WCS), overwrite=True)
        ctx.log("plate solution in the file's header" + (", moved with the crop" if p.zone else ""))

    def unstretched(self, ctx: Context, p: ImageParams, a: np.ndarray) -> np.ndarray | None:
        """The image brought back to linear (issue #174), or None when it is read as it is: from its header when the
        stretches it lists can be inverted exactly (automatic, said in one line of the log), or by the estimate when the
        block asks for it. The values come back in 0-1."""
        from . import unstretch as U
        an = U.analyse(p.path)
        if p.unstretch == "estimated":
            scale = U.scale_of(a)
            try:
                lin, info = U.estimate(a.astype(np.float64) / scale, mono=an.mono)
            except ValueError as e:
                raise StageError(f"the stretch cannot be estimated: {e}") from e
            ctx.metric("unstretch", "estimated")
            ctx.log("stretch undone by estimate (mid-tones m = " + ", ".join(f"{m:.4f}" for m, _u in info) + ")")
            return lin.astype(np.float32)
        if not an.exact:
            return None
        scale = U.scale_of(a)
        y = a.astype(np.float64) / scale
        lin = U.undo(y, an.ops, an.mono)
        ctx.metric("unstretch", "header")
        ctx.log(f"stretch undone from the header ({len(an.ops)} step(s); "
                f"{U.clipped(y)} pixels clipped by the stretch stay as they are)")
        return np.nan_to_num(lin, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    def stretched(self, ctx: Context, p: ImageParams, a: np.ndarray) -> None:
        """An image already stretched: its values in 0-1 (an integer file by its type's range, a float one by its
        maximum when above 1), written as the Output block writes (``save_stretched``)."""
        top = float(a.max()) if a.size else 1.0
        scale = 65535.0 if top > 255.5 else (255.0 if top > 1.5 else 1.0)
        a = np.clip(a / np.float32(scale), 0, 1).astype(np.float32)
        save_stretched(ctx, a, None, Path(p.path).name, scale)


def save_stretched(ctx: Context, a: np.ndarray, valid: np.ndarray | None, source: str, scale: float,
                   meta: dict | None = None) -> None:
    """The files of a stretched image (values 0-1, (3, H, W)) as the Output block writes them (lin.npy, valid.npy,
    prep_simple.json, flagged stretched: Post shows it as it is) and as a stack (for Stars/background, which reads its
    noise there). ``meta``: the stack metadata to write (the Align on block's, with its grid); ``scale`` is the factor
    the file's values were divided by."""
    from ..render.simple import image_stats
    _c, H, W = a.shape
    valid = np.ones((H, W), bool) if valid is None else valid
    stats = image_stats(a, valid)
    stats["stretched"] = True
    ctx.save("lin.npy", a)
    np.save(ctx.out("valid.npy"), valid)
    for name in ("drz_full.npy", "drz_A.npy", "drz_B.npy"):
        ctx.save(name, a)
    ctx.save("drz_weight.npy", np.repeat(valid[None].astype(np.float32), 3, axis=0))
    ctx.save_json("drz_meta.json", meta or {"scale": 1.0, "source": "image", "stretched": True, "width": W, "height": H})
    ctx.save_json("prep_simple.json", {
        "M": np.eye(3).tolist(), "crop": [0, W, 0, H], "median": stats["lum"]["median"], "mad": stats["lum"]["mad"],
        "p99995": stats["lum"]["p99995"], "stats": stats, "stretch": "auto", "linked": True, "denoised": False,
        "color": True, "sky": "as stretched", "source": source, "gains": [1.0, 1.0, 1.0], "exit": None,
        "width": W, "height": H, "drizzle_scale": 1.0, "stretched": True})
    ctx.metric("width", W)
    ctx.metric("height", H)
    ctx.metric("factor", scale)
    ctx.log(f"image {source}: {W} x {H}, already stretched (values / {scale:g})")
    ctx.preview("image", np.moveaxis(a, 0, -1))
