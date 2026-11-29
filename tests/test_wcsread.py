"""A header's SIP distortion applies only with the "-SIP" suffix of its CTYPE (Shupe et al. 2005): a drizzled mosaic's
plain "RA---TAN" with its exposures' A_ORDER coefficients is read as the plain tangent plane it is."""
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from astro_gpu.core.wcsread import wcs_of


def header(ctype=("RA---TAN", "DEC--TAN")):
    h = fits.Header()
    for k, v in dict(NAXIS=2, NAXIS1=100, NAXIS2=100, CTYPE1=ctype[0], CTYPE2=ctype[1], CRPIX1=50.0, CRPIX2=50.0,
                     CRVAL1=148.97, CRVAL2=69.68, CD1_1=-1.4e-5, CD1_2=0.0, CD2_1=0.0, CD2_2=1.4e-5, A_ORDER=2,
                     B_ORDER=2, A_2_0=1e-3, B_0_2=1e-3).items():
        h[k] = v
    return h


def test_sip_coefficients_without_the_suffix_are_not_applied_and_with_it_they_are(tmp_path):
    plain = header()
    for k in ("A_ORDER", "B_ORDER", "A_2_0", "B_0_2"):
        del plain[k]
    corners = [[0, 0], [99, 99]]
    w = wcs_of(header())
    assert w.sip is None and np.allclose(w.all_pix2world(corners, 0), WCS(plain).all_pix2world(corners, 0))
    sip = wcs_of(header(("RA---TAN-SIP", "DEC--TAN-SIP")))
    assert sip.sip is not None and sip.sip.a_order == 2
    f = tmp_path / "m.fits"
    fits.PrimaryHDU(np.zeros((100, 100), np.float32), header=header()).writeto(f)
    from astro_gpu.stages.align_on import plate_solution
    from astro_gpu.stages.image import sky_grid
    assert plate_solution(f).sip is None and wcs_of(f).sip is None
    g = sky_grid(f)
    assert np.allclose(g[3][0], WCS(plain).all_pix2world([[0, 99]], 0)[0])        # read top row first (bottom up)
