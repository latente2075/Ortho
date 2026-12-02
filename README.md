# Ortho Lab

**Orthochromatic film emulation from RAW files, driven by the film's real spectral response.**

Most "orthochromatic" black-and-white conversions just drop the red channel and weigh blue over green. Ortho Lab goes one step further: it estimates a plausible spectrum for every pixel, integrates it against a spectral sensitivity curve, and runs the result through a characteristic (H&D) curve. The mix of channels is still there, as a reference branch, so you can compare the two approaches side by side and blend them.

<!-- Add screenshots here, e.g.
![Ortho Lab window](docs/screenshot.png)
![Original | Result split](docs/split.png)
-->

## Why not just a channel mixer?

A channel mixer is a linear function of R, G and B. A real film responds to light *by wavelength*, and its red cut-off (around 565 nm for the curve used here) falls **inside** the band of a camera's green channel. From three channel values alone you cannot know how much of the energy sits before or after the cut-off, but you can make a physically reasonable guess:

1. The RGB value of each pixel is turned into a smooth reflectance spectrum `r(λ)` (sigmoid of a quadratic polynomial, bounded between 0 and 1, after Jakob & Hanika 2019).
2. The film exposure is `E = ∫ r(λ) · I(λ) · S(λ) dλ`, with `I` the scene illuminant and `S` the film's spectral sensitivity.
3. `E` goes through a characteristic curve with adjustable contrast, midpoint, fog and maximum white.

The bounded, non-linear spectrum is what makes the result differ from the best possible linear mix. Both branches are available in the app:

- **A (linear)** – the linear combination of R, G, B that best approximates the spectral model over the whole sRGB gamut (least squares), or weights you set by hand.
- **B (spectral)** – the spectral LUT.
- **Mix** – a slider that blends the two exposures before the curve.

## Features

- Live preview with sliders for the film, the illuminant, the curve and the effects.
- Views: final result, *Original | Result* split, A, B, *A | B* split, and a difference map.
- Adjustable split position.
- Film controls: red cut-off position and softness, UV cut-off, tungsten correction, scene illuminant (D65, D50, A, or any blackbody temperature).
- Characteristic curve: exposure (EV), contrast, midpoint, fog, maximum white.
- Optional halation and grain.
- Spectral LUT resolution selectable from the GUI (N = 9 … 49).
- **Export as a 3D `.cube` LUT** (17, 33 or 65 nodes) to use the look in other software.
- Saves 16-bit grayscale PNG at full resolution.
- Presets (JSON), drag and drop (optional), tooltips on every control, scrollable panel.
- English and Italian interface.

## Installation

Python 3.9 or newer.

```bash
pip install numpy scipy rawpy pillow
pip install tkinterdnd2      # optional, enables drag and drop
```

`tkinter` ships with the standard Python installers on Windows and macOS. On Debian/Ubuntu: `sudo apt install python3-tk`.

## Usage

```bash
python ortho_lab.py                    # start empty, then open or drop a file
python ortho_lab.py photo.ARW          # open a file straight away
python ortho_lab.py --lang it          # force the interface language (en | it)
python ortho_lab.py --N 25             # start with a finer spectral LUT
```

Supported inputs: most camera RAW formats handled by LibRaw/rawpy (ARW, NEF, CR2, CR3, DNG, RAF, ORF, RW2, PEF, …) and ordinary images (JPG, PNG, TIFF, treated as sRGB).

On first launch the program computes the spectral LUT (about 5 seconds for N = 17). It is cached in `~/.ortho_lab/` (on Windows `C:\Users\<you>\.ortho_lab\`) and loads instantly afterwards. The same folder holds `settings.json` (language and last LUT size).

### Parameters

| Tab | Control | What it does |
|---|---|---|
| Film | Red cut-off (nm) | Wavelength where sensitivity drops to half. Lower = film blind to more red/orange. |
| Film | Cut-off softness | Width of the red transition. Small = sharp edge, large = gentle roll-off. |
| Film | UV cut-off | Zeroes the sensitivity below this wavelength (350 = off). Useful because the spectral model only extrapolates below ~400 nm. |
| Film | Tungsten correction | Divides the curve by a 2850 K source, for sensitivity plots measured under tungsten. |
| Film | Scene illuminant | D65, D50, A, or a blackbody at the chosen CCT. |
| Mix & curve | Mix A↔B | Blend between the linear mix (0) and the spectral LUT (1). |
| Mix & curve | Red damping (branch B) | Empirical: attenuates the red channel before the spectral lookup. |
| Mix & curve | Weights R/G/B | Linear mix weights, with a "best fit to the LUT" button. |
| Mix & curve | EV, contrast, midpoint, fog, max white | Characteristic curve. |
| Effects | Halation, grain | Spatial effects, scaled with the image width. |
| LUT | N | Spectral LUT grid size. |
| LUT | Export size | Node count of the exported `.cube`. |

Changes in the *Film* tab recompute the exposure of the LUT nodes (a matrix-vector product, a few milliseconds) and repeat the lookup on the preview. Everything else works on values that are already in memory.

### About the LUT resolution (N)

The LUT stores `N × N × N` spectra, one per node of a grid over gamma-encoded sRGB. N only changes how finely the *same function* is sampled, not the model. Higher N gives smoother saturated colours at the cost of a longer one-time computation (roughly proportional to N³: ≈ 0.5 s for N = 9, 5 s for 17, 13 s for 25, a couple of minutes for 49) and more memory. For most photographs N = 17 is enough.

### Exporting a `.cube`

*Export .cube* writes the current **Result** (A/B mix plus curve, without grain and halation) as a mono 3D LUT, with R = G = B at each node. The input is expected to be gamma-encoded sRGB with white balance already applied. Values are sampled in the standard `.cube` order (red varies fastest). The file reflects the slider values at the moment of export.

## Building a standalone executable

```bash
pip install pyinstaller
pyinstaller --onefile --windowed --name OrthoLab \
    --collect-all tkinterdnd2 --collect-all rawpy ortho_lab.py
```

The colorimetric tables (CIE 1931 2° observer, D65, D50 and A illuminants, sRGB matrix) are embedded in the script, so no extra data files are needed. The spectral cache is created in the user profile on first run.

## How it works, in more detail

```
RAW ──► linear sRGB (camera white balance, no gamma)
          ├─► E_lin = w_R·R + w_G·G + w_B·B                      (branch A)
          └─► encode sRGB ─► trilinear lookup in the N³ LUT ─► E_spc   (branch B)
                    LUT node = ∫ r(λ) · I(λ) · S(λ) dλ
E = (1 − mix)·E_lin + mix·E_spc ─► H&D curve ─► halation / grain ─► output
```

- **Spectra** are fitted at the nodes of a grid over encoded sRGB, so dark colours get more nodes. The fit uses 5 nm steps between 360 and 700 nm; each node starts from its neighbour's solution.
- **Film sensitivity** is a digitized approximation of a published wedge-spectrogram plot, with the red edge replaced by an adjustable logistic.
- **Spectra do not depend on the film or on the illuminant**, which is why those controls are cheap: only the integral is recomputed.

## Limitations

Please read these before trusting the output as "what real film would do".

- **Three channels do not determine a spectrum.** The sigmoid prior picks the smoothest plausible spectrum; many real spectra (metamers) share the same RGB and would give different film exposures.
- **Saturated reds tend to come out too bright** in the spectral branch, because the smooth spectrum leaks a little energy below the cut-off. In a real orthochromatic film a red lip is almost black. This is why the mix slider and the red-damping control exist.
- **UV is extrapolated.** Cameras do not see below ~400 nm and the film does, so that part of the response comes from the model only.
- **The sensitivity curve is hand-digitized** and its source plot is measured under tungsten light. Check whether yours is already corrected for the source before enabling the tungsten option.
- **Input is assumed sRGB under D65** after the camera white balance. The camera's own spectral sensitivities are not used.
- **Output is a display value**, not a physical density. Reciprocity, development, inter-layer effects and scanner behaviour are not modelled.
- The look should be validated against real film frames of the same scene whenever possible.

## Repository contents

| File | Description |
|---|---|
| `ortho_lab.py` | The application (GUI, engine and `.cube` export in one file). |
| `ortho_compare.py` | Command-line script that renders linear mix, spectral LUT and a difference map side by side. Needs `colour-science`. |
| `ritratto_colorchecker.png` | Illustrated test image with a ColorChecker chart (sRGB reference values), red lipstick, blush, blue eyes and a green hat. |

## References

- Wenzel Jakob and Johannes Hanika, *A Low-Dimensional Function Space for Efficient Spectral Upsampling*, Computer Graphics Forum (Eurographics), 2019.
- LibRaw / [rawpy](https://github.com/letmaik/rawpy) for RAW decoding.

## License

Add your license here (for example MIT).
