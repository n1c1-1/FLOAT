"""The one reader of a plate solution in a FITS header: every WCS read from a header goes through ``wcs_of``.

A header's SIP distortion coefficients (A_ORDER, A_p_q, B_...) apply only when its CTYPE1/2 carry the "-SIP" suffix
(the SIP convention: Shupe, Moshir, Li et al. 2005, "The SIP Convention for Representing Distortion in FITS Image
Headers", ASP Conf. Ser. 347, 491). astropy applies them anyway when they are present, with a warning. Drizzled images
(a space telescope's mosaics) are already free of distortion and keep the coefficients of their exposures with a plain
"RA---TAN": read with them, two filters of one mosaic fell 75 to 331 px apart instead of 0.02 px. So the coefficients
are dropped when the suffix is absent.
"""
from __future__ import annotations

import re
from pathlib import Path


def wcs_of(header, naxis=None, celestial: bool = False):
    """The astropy WCS of a header (or of a FITS file's primary header, given its path), its SIP distortion only when
    CTYPE1/2 say "-SIP" (module docstring). ``naxis``: as astropy's; ``celestial``: its celestial part."""
    import warnings

    from astropy.io import fits
    from astropy.wcs import WCS, FITSFixedWarning
    if isinstance(header, (str, Path)):
        header = fits.getheader(header)
    if isinstance(header, fits.Header) and "A_ORDER" in header and not any(
            str(header.get(f"CTYPE{i}", "")).strip().upper().endswith("-SIP") for i in (1, 2)):
        header = header.copy()                       # the coefficients without the suffix: not part of the solution
        for k in [k for k in header if SIP_KEY.match(k)]:
            del header[k]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FITSFixedWarning)
        w = WCS(header, naxis=naxis) if naxis is not None else WCS(header)
    return w.celestial if celestial else w


#: the keywords of the SIP distortion (Shupe et al. 2005): A_ORDER, A_2_0, BP_1_1, A_DMAX...
SIP_KEY = re.compile(r"^(A|B|AP|BP)_(ORDER|DMAX|\d+_\d+)$")
