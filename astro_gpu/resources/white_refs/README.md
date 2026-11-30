# White references of the Color block

The spectra the Color block renders white (`stages/color.py`, its White reference setting), as Siril's
spectrophotometric colour calibration (SPCC) offers them.

- Origin: Siril's SPCC database, https://gitlab.com/free-astro/siril-spcc-database, folder `wb_refs/`, files copied
  unchanged (database at commit 304efb29, 31 October 2026):
  - `Average_spiral_galaxy.json` ("Average Spiral Galaxy", Siril's default white reference; last changed in commit
    bf9a90b8, 16 January 2024), sha256 `ae9528453c313e87b6be520dfd3386d2d4b8acce72381b6ff69e2833a79d401a`;
  - `Star_g2v.json` ("Star, type G2(v)", the Sun's spectral type; last changed in commit 6b232571, 16 January 2024),
    sha256 `b48b20f41eab3347e205a8be2e53b034eb1094c985fa478e3440b07722628c08`.
- Format: the database's JSON (`spcc-database-schema.json` there): `wavelength.value` in angstroms, `values.value`
  the relative flux per wavelength (Siril multiplies it by the wavelength on reading, `src/io/spcc_json.c`, as it does
  the Gaia XP fluxes of the stars, `src/algos/spcc.c` `flux_to_relcount`, to count photons).
- Licence: the database is under the GNU GPL v3 (its `LICENSE.md`), as FLOAT is.
- Read offline: nothing is fetched while FLOAT runs.

## Citation

- Average spiral galaxy: the SWIRE template library, Polletta, M. et al. 2007, ApJ 663, 81
  (http://www.iasf-milano.inaf.it/~polletta/templates/swire_templates.html).
- G2V star: Pickles, A. J. 1998, PASP 110, 863, "A Stellar Spectral Flux Library: 1150-25000 Å".
