#!/usr/bin/env python3
"""
Emulazione ortocromatica da raw: mix lineare vs upsampling spettrale per pixel.

Pipeline:
  raw -> RGB lineare (WB camera) -> [A] mix lineare dei canali  -> curva H&D
                                  -> [B] LUT spettrale (Jakob 2019, fit locale)
                                         E = integrale r(l) * I(l) * S_film(l)  -> curva H&D
Output: A, B, mappa della differenza e trittico affiancato.

Il mix lineare A di default NON e' ingenuo: i pesi sono quelli che meglio
approssimano E_spettrale su tutta la gamut sRGB (minimi quadrati). Quindi la
differenza A-B mostra solo cio' che un mix lineare, anche ottimale, non puo' fare.

Dipendenze: numpy scipy rawpy colour-science pillow
Uso:
  python ortho_compare.py foto.NEF
  python ortho_compare.py foto.NEF --half --N 17 --contrast 3 --mid -0.8
  python ortho_compare.py foto.jpg            # anche immagini normali (sRGB)
"""
import argparse, os, sys, time
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy.ndimage import map_coordinates
from PIL import Image

WL = np.arange(360.0, 701.0, 5.0)

# --- sensibilita' film digitalizzata dal grafico (rifinire con WebPlotDigitizer) ---
FILM_PTS = np.array([[360, .05], [380, .55], [400, .92], [420, 1.0], [450, 1.0],
                     [480, .93], [510, .82], [525, .90], [540, 1.0], [553, .90],
                     [560, .50], [566, 0.0]])


def film_sensitivity(tungsten_curve=False):
    S = np.nan_to_num(PchipInterpolator(FILM_PTS[:, 0], FILM_PTS[:, 1],
                                        extrapolate=False)(WL))
    if tungsten_curve:  # la curva e' misurata sotto tungsteno 2850K: tolgo la sorgente
        l = WL * 1e-9
        planck = l ** -5 / (np.exp(1.4388e-2 / (l * 2850.0)) - 1.0)
        S = S / planck
        S /= S.max()
    return S


# --------------------------- spettri e colorimetria -------------------------
def build_projection():
    """Matrice A (3 x n): RGB lineare sRGB = A @ r(l) per una riflettanza r sotto D65."""
    import colour
    shape = colour.SpectralShape(WL[0], WL[-1], 5)
    cmfs = colour.MSDS_CMFS['CIE 1931 2 Degree Standard Observer'].copy().align(shape)
    illum = colour.SDS_ILLUMINANTS['D65'].copy().align(shape).values
    k = 1.0 / np.sum(cmfs.values[:, 1] * illum)
    xyz_from_r = k * (cmfs.values * illum[:, None]).T            # 3 x n
    M = colour.models.RGB_COLOURSPACE_sRGB.matrix_XYZ_to_RGB     # 3 x 3
    return M @ xyz_from_r, illum


def sigmoid(x):
    return 0.5 + x / (2.0 * np.sqrt(1.0 + x * x))


def fit_spectrum(A, target, c0):
    """Fit r(l)=sigmoid(c0 x^2 + c1 x + c2) tale che A@r = target."""
    x = (WL - WL[0]) / (WL[-1] - WL[0])
    P = np.stack([x * x, x, np.ones_like(x)], 1)                  # n x 3

    def res(c):
        return A @ sigmoid(P @ c) - target

    sol = least_squares(res, c0, method='lm', xtol=1e-10, ftol=1e-10)
    return sol.x, sigmoid(P @ sol.x), np.abs(sol.fun).max()


def srgb_decode(v):
    v = np.asarray(v, dtype=np.float64)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def build_lut(N, S, cache=None):
    """LUT N^3 sull'RGB sRGB *codificato*: E = integrale r(l) I(l) S(l) dl."""
    if cache and os.path.exists(cache):
        z = np.load(cache)
        if z['E'].shape == (N, N, N) and np.allclose(z['S'], S):
            print(f"LUT caricata da {cache}")
            return z['E'], z['w']
    A, illum = build_projection()
    w_film = illum * S
    nodes = np.linspace(0, 1, N)
    lin = srgb_decode(np.clip(nodes, 0.0, 1.0))
    lin = np.clip(lin, 0.004, 0.996)         # i bordi esatti (0 e 1) non sono fittabili
    E = np.zeros((N, N, N))
    t0, worst = time.time(), 0.0
    c_row = None
    for i in range(N):
        c_col = c_row
        for j in range(N):
            c_prev = c_col
            for k in range(N):
                tgt = np.array([lin[i], lin[j], lin[k]])
                if c_prev is None:
                    g = tgt.mean()
                    c0 = np.array([0.0, 0.0, np.log(g / (1 - g)) * 0.5])
                else:
                    c0 = c_prev
                c, r, err = fit_spectrum(A, tgt, c0)
                c_prev = c
                if k == 0:
                    c_col = c
                    if j == 0:
                        c_row = c
                worst = max(worst, err)
                E[i, j, k] = np.sum(r * w_film)
        print(f"  LUT {i + 1}/{N}  ({time.time() - t0:.0f}s)", end='\r', flush=True)
    print(f"\nerrore massimo di riproduzione RGB nel fit: {worst:.3f}")
    # normalizzo: bianco = 1, nero = 0
    E -= E[0, 0, 0]
    E /= E[-1, -1, -1]
    # pesi del miglior mix lineare (su RGB lineare) che approssima E
    X = np.stack(np.meshgrid(srgb_decode(nodes), srgb_decode(nodes),
                             srgb_decode(nodes), indexing='ij'), -1).reshape(-1, 3)
    w, *_ = np.linalg.lstsq(X, E.reshape(-1), rcond=None)
    if cache:
        np.savez(cache, E=E, S=S, w=w)
    return E, w


# ------------------------------- immagine ----------------------------------
def load_linear_rgb(path, half):
    ext = os.path.splitext(path)[1].lower()
    if ext in ('.jpg', '.jpeg', '.png', '.tif', '.tiff'):
        im = np.asarray(Image.open(path).convert('RGB'), dtype=np.float32) / 255.0
        return srgb_decode(im).astype(np.float32)
    import rawpy
    with rawpy.imread(path) as raw:
        rgb = raw.postprocess(gamma=(1, 1), no_auto_bright=True, output_bps=16,
                              use_camera_wb=True, half_size=half,
                              output_color=rawpy.ColorSpace.sRGB)
    return np.clip(rgb.astype(np.float32) / 65535.0, 0, 1)


def srgb_encode(v):
    v = np.clip(v, 0, 1)
    return np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055)


def lookup(E_lut, rgb_lin, strip=512):
    """Interpolazione trilineare, a strisce per contenere la memoria."""
    N = E_lut.shape[0]
    h = rgb_lin.shape[0]
    out = np.empty(rgb_lin.shape[:2], np.float32)
    for y in range(0, h, strip):
        enc = srgb_encode(rgb_lin[y:y + strip]) * (N - 1)
        out[y:y + strip] = map_coordinates(E_lut, enc.transpose(2, 0, 1),
                                           order=1, mode='nearest')
    return out


def hd_curve(E, exposure, contrast, mid):
    logE = np.log10(np.maximum(E * exposure, 1e-6))
    d = 1.0 / (1.0 + np.exp(-contrast * (logE - mid)))
    d0 = 1.0 / (1.0 + np.exp(-contrast * (-6 - mid)))
    d1 = 1.0 / (1.0 + np.exp(-contrast * (np.log10(exposure) - mid)))
    return np.clip((d - d0) / (d1 - d0), 0, 1)       # nero=0, bianco=1


def diff_map(a, b, pct=99.5):
    """Rosso: lo spettrale e' piu' chiaro del lineare. Blu: piu' scuro."""
    d = b - a
    s = max(np.percentile(np.abs(d), pct), 1e-4)
    t = np.clip(d / s, -1, 1)
    out = np.ones(a.shape + (3,), np.float32)
    pos, neg = np.clip(t, 0, 1), np.clip(-t, 0, 1)
    out[..., 1] = 1 - pos - neg
    out[..., 0] = 1 - neg
    out[..., 2] = 1 - pos
    return out, s


def to_u8(img):
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('input')
    ap.add_argument('--out', default=None, help="prefisso output (default: nome file)")
    ap.add_argument('--N', type=int, default=17, help="lato LUT (17 veloce, 33 preciso)")
    ap.add_argument('--half', action='store_true', help="raw a meta' risoluzione (veloce)")
    ap.add_argument('--exposure', type=float, default=1.0)
    ap.add_argument('--contrast', type=float, default=3.0)
    ap.add_argument('--mid', type=float, default=-0.8)
    ap.add_argument('--baseline', choices=['fit', 'naive'], default='fit',
                    help="fit: miglior mix lineare; naive: 0.3*G + 0.7*B")
    ap.add_argument('--tungsten-curve', action='store_true',
                    help="la curva del datasheet e' misurata sotto tungsteno: dividi per Planck")
    ap.add_argument('--preview-width', type=int, default=1000)
    a = ap.parse_args()

    prefix = a.out or os.path.splitext(a.input)[0]
    S = film_sensitivity(a.tungsten_curve)
    cache = f"ortho_lut_N{a.N}{'_tung' if a.tungsten_curve else ''}.npz"

    print("Costruzione LUT spettrale...")
    E_lut, w_fit = build_lut(a.N, S, cache)
    w = w_fit if a.baseline == 'fit' else np.array([0.0, 0.3, 0.7])
    w = w / w.sum()   # bianco -> 1
    print(f"pesi mix lineare (R,G,B): {np.round(w, 3)}")

    print("Caricamento immagine...")
    rgb = load_linear_rgb(a.input, a.half)

    E_lin = np.clip(rgb @ w.astype(np.float32), 0, None)
    E_spc = lookup(E_lut, rgb)
    out_lin = hd_curve(E_lin, a.exposure, a.contrast, a.mid)
    out_spc = hd_curve(E_spc, a.exposure, a.contrast, a.mid)
    dmap, scale = diff_map(out_lin, out_spc)
    print(f"differenza (scala mappa, 99.5 percentile): {scale:.3f}  "
          f"| media |d|: {np.abs(out_spc - out_lin).mean():.4f}")

    Image.fromarray(to_u8(out_lin)).save(f"{prefix}_A_mix_lineare.png")
    Image.fromarray(to_u8(out_spc)).save(f"{prefix}_B_spettrale.png")
    Image.fromarray(to_u8(dmap)).save(f"{prefix}_C_differenza.png")

    def prev(g):
        im = Image.fromarray(to_u8(g))
        s = a.preview_width / im.width
        return im.resize((a.preview_width, max(1, int(im.height * s))), Image.LANCZOS)

    panels = [prev(np.dstack([out_lin] * 3)), prev(np.dstack([out_spc] * 3)), prev(dmap)]
    H = panels[0].height
    sheet = Image.new('RGB', (a.preview_width * 3 + 20, H), (20, 20, 20))
    for i, p in enumerate(panels):
        sheet.paste(p, (i * (a.preview_width + 10), 0))
    sheet.save(f"{prefix}_trittico.png")
    print(f"Salvati: {prefix}_A_mix_lineare.png, _B_spettrale.png, _C_differenza.png, _trittico.png")
    print("Trittico: [mix lineare | LUT spettrale | differenza (rosso: spettrale piu' chiaro)]")


if __name__ == '__main__':
    main()
