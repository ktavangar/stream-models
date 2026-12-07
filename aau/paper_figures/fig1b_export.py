"""Export the arrays drawn in Fig. 1(b) (model sky density of the stream + off-track
components, base full-DES run) to data/fig1b_density.npz and data/fig1b_density.fits.

Fig. 1(b) is NOT a histogram of stars: it is the Stage 4 mixture model evaluated on a
0.1 x 0.05 deg (phi1 x phi2) grid at the posterior-median SVI parameters (guide median),
in expected stars per deg^2: exp(ln p(phi1, phi2)) x (mixture weight x N_stars in the run).
No selection function or footprint mask is applied to the image (cache_model_products.py)."""
import numpy as np
from astropy.io import fits

import paper_style as ps

DESC = ("AAU Fig.1(b): Stage 4 mixture model sky density (Gaia DR4 + DES, base full-DES run, 977 off-track nodes), "
        "evaluated on a 0.1 x 0.05 deg phi1 x phi2 grid at the posterior-median SVI parameters; not a histogram. "
        "dens_total = dens_stream + dens_offtrack is the greyscale image (PowerNorm gamma 0.5, vmin 0, vmax = vmax_plot); "
        "red contours are dens_offtrack at contour_levels; dashed line is track_phi2(track_phi1), posterior median. "
        "Images are [phi2, phi1] (rows phi2). No selection function or footprint mask applied.")
UNITS = "expected stars per deg^2"


def main():
    M = ps.load_model("base")
    e1, e2 = np.asarray(M["phi1_edges"]), np.asarray(M["phi2_edges"])
    S, O = np.asarray(M["dens_stream"]), np.asarray(M["dens_offtrack"])
    T = S + O
    out = dict(phi1_edges=e1, phi2_edges=e2, phi1_centers=0.5 * (e1[1:] + e1[:-1]),
               phi2_centers=0.5 * (e2[1:] + e2[:-1]), dens_total=T, dens_stream=S, dens_offtrack=O,
               track_phi1=np.asarray(M["track_phi1"]), track_phi2=np.asarray(M["track_phi2_med"]),
               contour_levels=np.array([0.25, 0.6]) * O.max(), vmax_plot=np.percentile(T[T > 0], 99.7),
               units=UNITS, description=DESC)
    d = ps.OUT / "data"
    d.mkdir(exist_ok=True)
    np.savez_compressed(d / "fig1b_density.npz", **out)

    def img(a, name):
        h = fits.ImageHDU(a.astype("f4"), name=name)
        for ax, e in ((1, e1), (2, e2)):  # FITS axis 1 = columns = phi1, axis 2 = phi2
            h.header[f"CTYPE{ax}"] = ("PHI1", "PHI2")[ax - 1]
            h.header[f"CUNIT{ax}"] = "deg"
            h.header[f"CRPIX{ax}"] = 1.0
            h.header[f"CRVAL{ax}"] = float(0.5 * (e[0] + e[1]))
            h.header[f"CDELT{ax}"] = float(e[1] - e[0])
        h.header["BUNIT"] = "stars/deg2"
        return h

    p = fits.PrimaryHDU()
    p.header["UNITS"] = UNITS
    p.header["CLEV1"], p.header["CLEV2"] = map(float, out["contour_levels"])
    p.header["VMAXPLT"] = float(out["vmax_plot"])
    for i in range(0, len(DESC), 68):
        p.header.add_comment(DESC[i:i + 68])
    hl = fits.HDUList([p, img(T, "DENS_TOTAL"), img(S, "DENS_STREAM"), img(O, "DENS_OFFTRACK"),
                       fits.BinTableHDU.from_columns([fits.Column("phi1_edges", "D", array=e1)], name="PHI1_EDGES"),
                       fits.BinTableHDU.from_columns([fits.Column("phi2_edges", "D", array=e2)], name="PHI2_EDGES"),
                       fits.BinTableHDU.from_columns([fits.Column("phi1", "D", array=out["track_phi1"]),
                                                      fits.Column("phi2", "D", array=out["track_phi2"])], name="TRACK")])
    hl.writeto(d / "fig1b_density.fits", overwrite=True)
    print(f"fig1b: image {T.shape} [phi2, phi1]; dphi1 {e1[1]-e1[0]:.2f}, dphi2 {e2[1]-e2[0]:.2f}; "
          f"phi1 {e1[0]:.1f}..{e1[-1]:.1f}, phi2 {e2[0]:.1f}..{e2[-1]:.1f}; contour levels {out['contour_levels']}; "
          f"vmax {out['vmax_plot']:.1f}; N stream {np.sum(S)*0.005:.0f}, N off {np.sum(O)*0.005:.0f}")


if __name__ == "__main__":
    main()
