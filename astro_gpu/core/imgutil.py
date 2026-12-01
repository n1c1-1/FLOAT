"""Small numerical helpers shared by several stages (CPU, numpy / OpenCV)."""
from __future__ import annotations

import threading
from contextlib import contextmanager

import cv2
import numpy as np

SEP_PIXSTACK = 300_000         # sep's (and SExtractor's MEMORY_PIXSTACK) default: pixels over the threshold held at once
# the most sep may hold: its buffer takes some 20 to 32 bytes a pixel, filled at every extraction, so 8 million pixels
# keep one extraction under about 250 MB, whatever the image
PIXSTACK_MAX = 8_000_000
_stack_lock = threading.Lock()
_stack_users = 0


@contextmanager
def _pixstack(n: int):
    """sep's pixel buffer (a global of the library) at ``n`` pixels at least for the extraction inside: lowered only
    when no other thread is extracting, so that a thread never runs with less than it asked for."""
    import sep
    global _stack_users
    with _stack_lock:
        if n > sep.get_extract_pixstack() or _stack_users == 0:
            sep.set_extract_pixstack(int(n))
        _stack_users += 1
    try:
        yield
    finally:
        with _stack_lock:
            _stack_users -= 1


def sep_extract(data: np.ndarray, thresh: float, log=None, **kw) -> np.ndarray:
    """sep.extract sized for the image, as sep's documentation and message advise ("internal pixel buffer full":
    raise the limit with set_extract_pixstack, or check that the image is background subtracted and the threshold not
    too low). The callers subtract the background and give the threshold in units of its noise (``err``). sep holds
    the pixels over the threshold of the objects it is building at once: the dense star clouds of the Milky Way merge
    into objects of hundreds of thousands of pixels, more than its 300000 by default. The buffer is sized from the
    image: twice its pixels over the threshold, at least sep's default, at most ``PIXSTACK_MAX`` (memory stays
    bounded); still full, it grows four times up to that bound, then the threshold is doubled until the frame is
    extracted, and ``log`` (when given) is told. A crowded object of more pieces than sep can deblend ("deblending
    overflow": a bright star in nebulosity) has the threshold doubled (sep's own advice) up to three times, and at
    last is not deblended. A frame that sep extracts at once gives the same result as before."""
    import sep
    sep.set_sub_object_limit(8192)
    err = kw.get("err")
    level = thresh * (np.asarray(err, np.float32) if err is not None else 1.0)
    over = int(np.count_nonzero(np.asarray(data) > level))
    stack = int(min(max(2 * over, SEP_PIXSTACK), PIXSTACK_MAX))
    thresh0, why, tries = thresh, "", 0
    while True:
        try:
            with _pixstack(stack):
                o = sep.extract(data, thresh, **kw) if tries < 4 else \
                    sep.extract(data, thresh, **{**kw, "deblend_nthresh": 1})
            break
        except Exception as e:  # noqa: BLE001 - sep raises a bare Exception
            if "pixel buffer full" in str(e):
                if stack < PIXSTACK_MAX:
                    stack = min(4 * stack, PIXSTACK_MAX)
                    continue
                if thresh > 1000 * thresh0:          # nothing a background-subtracted frame can reach
                    raise
                why = (f"more pixels over it than the detection holds at once ({PIXSTACK_MAX:,}): a field crowded "
                       f"with stars, whose objects merge")
            elif "deblending overflow" in str(e) and tries < 4:
                why = "an object too crowded to be split into its stars"
                tries += 1
            else:
                raise
            thresh *= 2.0
    if log is not None and thresh != thresh0:
        unit = " times the background's noise" if err is not None else ""
        log(f"star detection: threshold raised from {thresh0:g} to {thresh:g}{unit}, {why}", "warning")
    return o


def robust_sigma(x: np.ndarray) -> tuple[float, float]:
    """Median and MAD-based sigma of the finite values of x."""
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    m = float(np.median(x))
    return m, float(1.4826 * np.median(np.abs(x - m)))


def hp_noise(img: np.ndarray, sub: int = 7, sigma: float = 2.0) -> float:
    """Pixel noise estimated on a high-pass version of a 2-D image (robust to structures and stars)."""
    a = np.asarray(img, np.float32)
    hp = a - cv2.GaussianBlur(a, (0, 0), sigma)
    v = hp[::sub, ::sub]
    v = v[np.isfinite(v)]
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


def poly_terms(x: np.ndarray, y: np.ndarray, width: float, height: float, deg: int) -> np.ndarray:
    """2-D monomials u^i v^j (i + j <= deg) on coordinates normalised to [-1, 1]."""
    u = np.asarray(x, np.float64) / (width / 2) - 1
    v = np.asarray(y, np.float64) / (height / 2) - 1
    return np.stack([u ** i * v ** j for i in range(deg + 1) for j in range(deg + 1 - i)], -1)


def robust_lstsq(T: np.ndarray, r: np.ndarray, iters: int = 5, k: float = 3.0):
    """Least squares with iterative k-sigma rejection. Returns (coefficients, sigma, kept mask)."""
    ok = np.isfinite(r)
    q, s = None, 0.0
    for _ in range(iters):
        q = np.linalg.lstsq(T[ok], r[ok], rcond=None)[0]
        e = r - T @ q
        s = 1.4826 * np.median(np.abs(e[ok]))
        ok = np.isfinite(r) & (np.abs(e) < k * s + 1e-12)
    return q, float(s), ok


def membrane_fill(img: np.ndarray, hole: np.ndarray, iters=(2000, 1500, 1000, 800)) -> np.ndarray:
    """Smooth interpolation of img over ``hole`` matching its edge exactly (Laplace equation, solved coarse to fine).

    Unlike a multi-scale average, the level inside a large hole follows its edge: no darker or brighter disc."""
    if not hole.any():
        return img.astype(np.float32)
    levels = [(img.astype(np.float32), hole.copy())]
    while min(levels[-1][0].shape) > 16 and levels[-1][1].any():
        a, h = levels[-1]
        H2, W2 = a.shape[0] // 2, a.shape[1] // 2
        v = (~h).astype(np.float32)
        num = cv2.resize((a * v)[:H2 * 2, :W2 * 2], (W2, H2), interpolation=cv2.INTER_AREA)
        den = cv2.resize(v[:H2 * 2, :W2 * 2], (W2, H2), interpolation=cv2.INTER_AREA)
        levels.append((num / np.maximum(den, 1e-6), den < 0.5))
    k = np.array([[0, .25, 0], [.25, 0, .25], [0, .25, 0]], np.float32)
    u = None
    for lev, (a, h) in enumerate(reversed(levels)):
        cur = a.copy()
        if u is None:
            cur[h] = float(np.mean(a[~h])) if (~h).any() else 0.0
        else:
            cur[h] = cv2.resize(u, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR)[h]
        for _ in range(iters[min(lev, len(iters) - 1)] if h.any() else 0):
            cur[h] = cv2.filter2D(cur, -1, k, borderType=cv2.BORDER_REPLICATE)[h]
        u = cur
    return u


def fill_holes(img: np.ndarray, mask: np.ndarray, scales=(2, 4, 8, 16, 32, 64, 128)) -> np.ndarray:
    """Fill masked pixels by multi-scale normalised convolution of the surrounding valid pixels.

    Each hole takes the value of the nearest valid neighbourhood; large holes (saturated stars at the frame edge)
    use the coarse scales, and anything still unfilled gets the image median - a raw value is never left in a hole.
    """
    out = img.astype(np.float32).copy()
    keep = (~mask).astype(np.float32)
    todo = mask.copy()
    src = img.astype(np.float32) * keep
    for s in scales:
        num = cv2.GaussianBlur(src, (0, 0), s)
        den = cv2.GaussianBlur(keep, (0, 0), s)
        ok = todo & (den > (0.05 if s <= 32 else 1e-4))
        out[ok] = num[ok] / den[ok]
        todo &= ~ok
        if not todo.any():
            break
    if todo.any():
        out[todo] = np.median(img[keep > 0][::50])
    return out


def starlet(img: np.ndarray, nj: int):
    """Isotropic undecimated wavelet transform (B3 spline, a trous). Returns (details[0..nj-1], coarse)."""
    k1 = np.array([1, 4, 6, 4, 1], np.float32) / 16
    c = img.astype(np.float32)
    out = []
    for j in range(nj):
        step = 2 ** j
        k = np.zeros(4 * step + 1, np.float32)
        k[::step] = k1
        c2 = cv2.sepFilter2D(c, -1, k, k, borderType=cv2.BORDER_REFLECT)
        out.append(c - c2)
        c = c2
    return out, c


def bin_median(a: np.ndarray, b: int) -> np.ndarray:
    a = np.asarray(a, np.float32)
    hb, wb = a.shape[0] // b, a.shape[1] // b
    return np.nanmedian(a[: hb * b, : wb * b].reshape(hb, b, wb, b), axis=(1, 3))


def normalized_blur(a: np.ndarray, m: np.ndarray, sigma: float, scale: float = 0.125) -> np.ndarray:
    """Gaussian blur ignoring pixels where m == 0, computed on a reduced grid (for very large sigmas)."""
    small = cv2.resize(a * m, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    sm = cv2.resize(m.astype(np.float32), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    num = cv2.GaussianBlur(small, (0, 0), sigma * scale)
    den = cv2.GaussianBlur(sm, (0, 0), sigma * scale)
    out = num / np.maximum(den, 1e-3)
    return cv2.resize(out, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_CUBIC)


def safe_world2pix(w, ra, dec, width: int, height: int, margin: int = 400):
    """World -> pixel with a SIP WCS, robust far from the frame (the SIP polynomial diverges there).

    Stars are pre-selected with the linear WCS; only those near the frame get the full projection. Others get
    -1e6 so that any "inside the frame" test rejects them.
    """
    ra = np.asarray(ra, float)
    dec = np.asarray(dec, float)
    x0, y0 = w.wcs_world2pix(ra, dec, 0)
    near = (np.isfinite(x0) & np.isfinite(y0) & (x0 > -margin) & (x0 < width + margin)
            & (y0 > -margin) & (y0 < height + margin))
    x = np.full(ra.shape, -1e6)
    y = np.full(ra.shape, -1e6)
    if near.any():
        x[near], y[near] = w.all_world2pix(ra[near], dec[near], 0, quiet=True)
    return x, y


def luminance(rgb: np.ndarray) -> np.ndarray:
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


def asinh_preview(img: np.ndarray, M: np.ndarray | None = None, k: float = 60.0) -> np.ndarray:
    """Quick colour preview of a linear (3, H, W) image: optional colour matrix, background at 5 %, asinh."""
    a = np.asarray(img, np.float32)
    if M is not None:
        a = np.tensordot(M, a, 1)
    sub = a[:, ::4, ::4]
    bk = np.percentile(sub, 5, axis=(1, 2))[:, None, None]
    hi = np.percentile(sub - bk, 99.7)
    v = np.clip((a - bk) / max(hi, 1e-6), 0, None)
    return np.clip(np.arcsinh(v * k) / np.arcsinh(k), 0, 1)


def read_wcs(path):
    """The WCS of a solution file (a header with no image, as Astrometry writes it). astropy notes that the transformation
    has two axes against an image of none: expected here, so only that note is silenced, for this read."""
    from .wcsread import wcs_of
    return wcs_of(path)
