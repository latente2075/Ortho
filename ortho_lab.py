#!/usr/bin/env python3
"""
Ortho Lab - orthochromatic film emulation from RAW, with GUI (English / Italiano).

Pipeline:  raw -> linear RGB -> E_lin (channel mix)    \
                             -> E_spc (spectral LUT)   / A<->B mix -> H&D curve -> halation / grain

The spectra r(l) of the LUT nodes (sigmoid fit, Jakob & Hanika 2019) are computed ONCE
(cached in ~/.ortho_lab). After that, every change to the film, the illuminant or the curve
is just a matrix-vector product, so the sliders are (almost) real time.

Requirements:  pip install numpy scipy rawpy pillow tkinterdnd2
               (tkinterdnd2 is optional: without it, use the Open button.)
Build exe:     pyinstaller --onefile --windowed --name OrthoLab --collect-all tkinterdnd2 --collect-all rawpy ortho_lab.py
Run:           python ortho_lab.py [file.ARW] [--lang en|it] [--N 17]
"""
import os, json, queue, threading, argparse, time
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy.ndimage import map_coordinates, gaussian_filter
from PIL import Image

WL = np.arange(360.0, 701.0, 5.0)

# --- dati colorimetrici incorporati (CIE 1931 2 gradi, D65/D50/A a passi di 5 nm, 360-700) ---
_CMFS = np.array([
    0.0001299, 3.917e-06, 0.0006061, 0.0002321, 6.965e-06, 0.001086, 0.0004149, 1.239e-05,
    0.001946, 0.0007416, 2.202e-05, 0.003486, 0.001368, 3.9e-05, 0.00645, 0.002236,
    6.4e-05, 0.01055, 0.004243, 0.00012, 0.02005, 0.00765, 0.000217, 0.03621,
    0.01431, 0.000396, 0.06785, 0.02319, 0.00064, 0.1102, 0.04351, 0.00121,
    0.2074, 0.07763, 0.00218, 0.3713, 0.13438, 0.004, 0.6456, 0.21477,
    0.0073, 1.03905, 0.2839, 0.0116, 1.3856, 0.3285, 0.01684, 1.62296,
    0.34828, 0.023, 1.74706, 0.34806, 0.0298, 1.7826, 0.3362, 0.038,
    1.77211, 0.3187, 0.048, 1.7441, 0.2908, 0.06, 1.6692, 0.2511,
    0.0739, 1.5281, 0.19536, 0.09098, 1.28764, 0.1421, 0.1126, 1.0419,
    0.09564, 0.13902, 0.81295, 0.05795, 0.1693, 0.6162, 0.03201, 0.20802,
    0.46518, 0.0147, 0.2586, 0.3533, 0.0049, 0.323, 0.272, 0.0024,
    0.4073, 0.2123, 0.0093, 0.503, 0.1582, 0.0291, 0.6082, 0.1117,
    0.06327, 0.71, 0.07825, 0.1096, 0.7932, 0.05725, 0.1655, 0.862,
    0.04216, 0.22575, 0.91485, 0.02984, 0.2904, 0.954, 0.0203, 0.3597,
    0.9803, 0.0134, 0.43345, 0.99495, 0.00875, 0.51205, 1, 0.00575,
    0.5945, 0.995, 0.0039, 0.6784, 0.9786, 0.00275, 0.7621, 0.952,
    0.0021, 0.8425, 0.9154, 0.0018, 0.9163, 0.87, 0.00165, 0.9786,
    0.8163, 0.0014, 1.0263, 0.757, 0.0011, 1.0567, 0.6949, 0.001,
    1.0622, 0.631, 0.0008, 1.0456, 0.5668, 0.0006, 1.0026, 0.503,
    0.00034, 0.9384, 0.4412, 0.00024, 0.85445, 0.381, 0.00019, 0.7514,
    0.321, 0.0001, 0.6424, 0.265, 5e-05, 0.5419, 0.217, 3e-05,
    0.4479, 0.175, 2e-05, 0.3608, 0.1382, 1e-05, 0.2835, 0.107,
    2.11758e-22, 0.2187, 0.0816, 0, 0.1649, 0.061, 0, 0.1212,
    0.04458, 0, 0.0874, 0.032, 0, 0.0636, 0.0232, 0,
    0.04677, 0.017, 0, 0.0329, 0.01192, 0, 0.0227, 0.00821,
    0, 0.01584, 0.005723, 0, 0.0113592, 0.004102, 0,
]).reshape(-1, 3)
_ILL_D65 = np.array([
    46.6383, 49.3637, 52.0891, 51.0323, 49.9755, 52.3118, 54.6482, 68.7015,
    82.7549, 87.1204, 91.486, 92.4589, 93.4318, 90.057, 86.6823, 95.7736,
    104.865, 110.936, 117.008, 117.41, 117.812, 116.336, 114.861, 115.392,
    115.923, 112.367, 108.811, 109.082, 109.354, 108.578, 107.802, 106.296,
    104.79, 106.239, 107.689, 106.047, 104.405, 104.225, 104.046, 102.023,
    100, 98.1671, 96.3342, 96.0611, 95.788, 92.2368, 88.6856, 89.3459,
    90.0062, 89.8026, 89.5991, 88.6489, 87.6987, 85.4936, 83.2886, 83.4939,
    83.6992, 81.863, 80.0268, 80.1207, 80.2146, 81.2462, 82.2778, 80.281,
    78.2842, 74.0027, 69.7213, 70.6652, 71.6091,
])
_ILL_D50 = np.array([
    23.942, 25.451, 26.961, 25.724, 24.488, 27.179, 29.871, 39.589,
    49.308, 52.91, 56.513, 58.273, 60.034, 58.926, 57.818, 66.321,
    74.825, 81.036, 87.247, 88.93, 90.612, 90.99, 91.368, 93.238,
    95.109, 93.536, 91.963, 93.843, 95.724, 96.169, 96.613, 96.871,
    97.129, 99.614, 102.099, 101.427, 100.755, 101.536, 102.317, 101.159,
    100, 98.868, 97.735, 98.327, 98.918, 96.208, 93.499, 95.593,
    97.688, 98.478, 99.269, 99.155, 99.042, 97.382, 95.722, 97.29,
    98.857, 97.262, 95.667, 96.929, 98.19, 100.597, 103.003, 101.068,
    99.133, 93.257, 87.381, 89.492, 91.604,
])
_ILL_A = np.array([
    6.14462, 6.9472, 7.82135, 8.7698, 9.7951, 10.8996, 12.0853, 13.3543,
    14.708, 16.148, 17.6753, 19.2907, 20.995, 22.7883, 24.6709, 26.6425,
    28.7027, 30.8508, 33.0859, 35.4068, 37.8121, 40.3002, 42.8693, 45.5174,
    48.2423, 51.0418, 53.9132, 56.8539, 59.8611, 62.932, 66.0635, 69.2525,
    72.4959, 75.7903, 79.1326, 82.5193, 85.947, 89.4124, 92.912, 96.4423,
    100, 103.582, 107.184, 110.803, 114.436, 118.08, 121.731, 125.386,
    129.043, 132.697, 136.346, 139.988, 143.618, 147.235, 150.836, 154.418,
    157.979, 161.516, 165.028, 168.51, 171.963, 175.383, 178.769, 182.118,
    185.429, 188.701, 191.931, 195.118, 198.261,
])
_M_XYZ_TO_SRGB = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.204, 1.057]])


# base sensitivity digitized from the datasheet plot, WITHOUT the red cut-off (added by slider)
BASE_PTS = np.array([[360, .05], [380, .55], [400, .92], [420, 1.0], [450, 1.0], [480, .93],
                     [510, .82], [525, .90], [540, 1.0], [560, 1.0], [700, 1.0]])

DEFAULTS = dict(red_cut=560.0, red_width=3.0, uv_cut=350.0, tungsten=False,
                illum='D65', cct=5500.0, red_damp=0.0,
                mix=0.5, wr=0.05, wg=0.33, wb=0.62,
                ev=0.0, contrast=3.0, mid=-0.8, fog=0.0, dmax=1.0,
                hal_amt=0.0, hal_rad=1.5, hal_thr=0.8, grain=0.0, grain_size=1.0,
                view='result', split_pos=0.5)
VIEWS = ['result', 'origsplit', 'A', 'B', 'split', 'diff']
ILLUMS = ['D65', 'D50', 'A', 'Planck']
RAW_EXT = {'.arw', '.nef', '.cr2', '.cr3', '.dng', '.raf', '.orf', '.rw2', '.pef', '.srw', '.nrw'}

# ================================ translations ================================
TXT = {
 'en': {
  'title': 'Ortho Lab',
  'boot': 'Preparing spectral LUT N={N} (first run only)...',
  'fit': 'Fitting spectra: {i}/{n}',
  'ready_dnd': 'Ready. Drop a raw file here or use Open.',
  'ready': 'Ready. Use Open to load a raw file.',
  'loading': 'Loading {f}...',
  'rendered': '{f}  -  rendered in {s:.2f} s',
  'saving': 'Rendering at full resolution...',
  'saved': 'Saved: {f}',
  'error': 'Error: {e}',
  'busy': 'Working...',
  'open': 'Open...', 'save': 'Save 16-bit PNG', 'preset_save': 'Save preset', 'preset_load': 'Load preset',
  'reset': 'Reset', 'language': 'Language', 'export_cube': 'Export .cube', 'tab_lut': 'LUT',
  'ft_cube': '.cube LUT', 'cube_saved': 'Exported: {f}',
  'lut_help': 'N is the number of grid nodes per colour axis of the spectral LUT (N x N x N spectra). It only changes how finely the same function is sampled, not the model. Higher N = smoother colours, less interpolation error on saturated colours, but a longer one-time computation and more memory.',
  'lut_n': 'LUT resolution N', 'lut_apply': 'Compute / apply',
  'lut_current': 'Current LUT: N = {n}.', 'lut_cached': 'Already on disk: loads instantly.',
  'lut_est': 'Not computed yet: roughly {s} s (depends on your PC).', 'lut_done': 'LUT N={n} ready.',
  'cube_size': 'Export .cube size',
  'tab_film': 'Film', 'tab_mix': 'Mix & curve', 'tab_fx': 'Effects', 'view': 'View',
  'ft_img': 'Raw and images', 'ft_all': 'All files', 'ft_png': 'PNG 16 bit', 'ft_preset': 'Preset',
  'red_cut': 'Red cut-off (nm)', 'red_width': 'Cut-off softness (nm)', 'uv_cut': 'UV cut-off (nm, 350 = off)',
  'tungsten': 'Curve measured under tungsten 2850K', 'illum': 'Scene illuminant', 'cct': 'CCT for "Planck" (K)',
  'mix': 'Mix: 0 = A linear  ->  1 = B spectral', 'red_damp': 'Red damping in branch B (empirical)',
  'wr': 'Weight R (branch A)', 'wg': 'Weight G (branch A)', 'wb': 'Weight B (branch A)',
  'fit_btn': 'Weights A = best fit of the LUT',
  'ev': 'Exposure (EV)', 'contrast': 'Contrast', 'mid': 'Midpoint (log E)',
  'fog': 'Fog (minimum black)', 'dmax': 'Maximum white',
  'hal_amt': 'Halation: strength', 'hal_rad': 'Halation: radius (% of width)', 'hal_thr': 'Halation: threshold',
  'grain': 'Grain: strength', 'grain_size': 'Grain: size',
  'view_result': 'Result (mix)', 'view_origsplit': 'Original | Result', 'split_pos': 'Split position', 'view_A': 'A (linear)', 'view_B': 'B (spectral)',
  'view_split': 'Split A | B', 'view_diff': 'Difference (red: B brighter)',
  'ill_D65': 'D65 (daylight)', 'ill_D50': 'D50 (warm daylight)', 'ill_A': 'A (tungsten)', 'ill_Planck': 'Planck (CCT)',
  'tip_open': 'Load a raw file or an image. You can also drag and drop a file onto the window.',
  'tip_save': 'Re-reads the file at full resolution, applies the current settings and saves a 16-bit grayscale PNG.',
  'tip_preset_save': 'Save all current slider values to a JSON file.',
  'tip_preset_load': 'Load slider values from a JSON preset.',
  'tip_reset': 'Restore all defaults.',
  'tip_export_cube': 'Exports the current Result (A/B mix + curve, without grain and halation) as a 3D .cube LUT with mono output. The input is expected to be gamma-encoded sRGB with white balance already applied.',
  'tip_lut_n': 'Grid size of the spectral LUT. 17 is fast and good for most images; 25-33 smooths saturated colours; 49 is very precise but takes minutes the first time (then it is cached).',
  'tip_lut_apply': 'Computes (or loads from disk) the LUT with the chosen N and switches to it. The preview keeps working while it is being computed.',
  'tip_cube_size': 'Number of nodes per axis of the exported .cube file. 33 is the usual size, 65 is more precise and larger.',
  'tip_language': 'Interface language. The window restarts keeping your settings and image.',
  'tip_red_cut': 'Wavelength where the film sensitivity drops to half. 560 follows the datasheet. Lower = film blind to more red/orange (lips, skin, bricks get darker). Towards 600 it approaches a panchromatic film. Recomputes the LUT (slightly slower).',
  'tip_red_width': 'Width of the red cut-off transition. 1-3 nm = sharp edge as in the plot. 15-25 nm = soft roll-off, oranges keep some brightness. Recomputes the LUT.',
  'tip_uv_cut': 'Zeroes the sensitivity below this wavelength. 350 = off. Raising to 400-420 removes the UV that your camera cannot see (and the spectral model only extrapolates), making blues less bright. Recomputes the LUT.',
  'tip_tungsten': 'Enable if the sensitivity plot was measured under a 2850K tungsten lamp and not corrected: divides by the source spectrum. The blue response rises a lot. Recomputes the LUT.',
  'tip_illum': 'Light the scene is assumed to be lit by when computing the film exposure. D65 = daylight, D50 = warmer, A = tungsten (little blue energy, blues get darker), Planck = any temperature. Recomputes the LUT.',
  'tip_cct': 'Colour temperature used only when the illuminant is "Planck (CCT)".',
  'tip_mix': 'Blends the exposure of the two branches before the curve. 0 = linear channel mix only, 1 = spectral LUT only. Spectral brightens blues more; linear keeps reds darker.',
  'tip_red_damp': 'Reduces the red channel before the spectral lookup, to darken reds that the spectral model renders too bright (lips). Empirical correction, not physical. Recomputes the lookup.',
  'tip_wr': 'Contribution of the red channel to the linear mix (branch A). The three weights are normalised to sum 1.',
  'tip_wg': 'Contribution of the green channel to the linear mix (branch A).',
  'tip_wb': 'Contribution of the blue channel to the linear mix (branch A).',
  'tip_fit_btn': 'Sets the A weights to the linear combination that best approximates the spectral LUT over the whole sRGB gamut.',
  'tip_ev': 'Real exposure in stops: everything gets brighter or darker, highlights can clip to white.',
  'tip_contrast': 'Slope of the characteristic curve. Higher = harder image, more crushed shadows and highlights.',
  'tip_mid': 'Moves the midtones without clipping highlights, like a gamma. More negative = brighter midtones.',
  'tip_fog': 'Minimum black level. Raising it makes blacks grey, like the base fog of a film.',
  'tip_dmax': 'Maximum white level. Lowering it turns white into light grey, like paper white.',
  'tip_hal_amt': 'How much highlights bleed around themselves, like light bouncing off the film base.',
  'tip_hal_rad': 'Size of the halation glow, as a percentage of the image width.',
  'tip_hal_thr': 'Brightness above which an area produces halation.',
  'tip_grain': 'Strength of the film grain, stronger in the midtones.',
  'tip_grain_size': 'Grain coarseness, scaled with the image width.',
  'tip_view_result': 'Final image: A/B mix, curve and effects.',
  'tip_view_origsplit': 'Left: the original colour image (raw developed to sRGB). Right: the processed result. Move the split position to compare any area.',
  'tip_split_pos': 'Horizontal position of the dividing line in the split views (Original | Result and A | B).',
  'tip_view_A': 'Linear channel mix only (with the current curve).',
  'tip_view_B': 'Spectral LUT only (with the current curve).',
  'tip_view_split': 'Left half A, right half B, to compare directly.',
  'tip_view_diff': 'Difference B - A after the curve. Red = spectral brighter, blue = spectral darker.',
 },
 'it': {
  'title': 'Ortho Lab',
  'boot': 'Preparo la LUT spettrale N={N} (solo la prima volta)...',
  'fit': 'Fit spettri: {i}/{n}',
  'ready_dnd': 'Pronto. Trascina un raw qui o usa Apri.',
  'ready': 'Pronto. Usa Apri per caricare un raw.',
  'loading': 'Carico {f}...',
  'rendered': '{f}  -  render in {s:.2f} s',
  'saving': 'Render a piena risoluzione...',
  'saved': 'Salvato: {f}',
  'error': 'Errore: {e}',
  'busy': 'Elaborazione...',
  'open': 'Apri...', 'save': 'Salva PNG 16 bit', 'preset_save': 'Salva preset', 'preset_load': 'Carica preset',
  'reset': 'Reset', 'language': 'Lingua', 'export_cube': 'Esporta .cube', 'tab_lut': 'LUT',
  'ft_cube': 'LUT .cube', 'cube_saved': 'Esportato: {f}',
  'lut_help': 'N è il numero di nodi per asse colore della LUT spettrale (N x N x N spettri). Cambia solo quanto finemente si campiona la stessa funzione, non il modello. N più alto = colori più morbidi, meno errore di interpolazione sui colori saturi, ma calcolo iniziale più lungo e più memoria.',
  'lut_n': 'Risoluzione LUT N', 'lut_apply': 'Calcola / applica',
  'lut_current': 'LUT attuale: N = {n}.', 'lut_cached': 'Già su disco: si carica subito.',
  'lut_est': 'Non ancora calcolata: circa {s} s (dipende dal PC).', 'lut_done': 'LUT N={n} pronta.',
  'cube_size': 'Dimensione .cube esportato',
  'tab_film': 'Pellicola', 'tab_mix': 'Mix e curva', 'tab_fx': 'Effetti', 'view': 'Vista',
  'ft_img': 'Raw e immagini', 'ft_all': 'Tutti i file', 'ft_png': 'PNG 16 bit', 'ft_preset': 'Preset',
  'red_cut': 'Taglio rosso (nm)', 'red_width': 'Morbidezza del taglio (nm)', 'uv_cut': 'Taglio UV (nm, 350 = off)',
  'tungsten': 'Curva misurata sotto tungsteno 2850K', 'illum': 'Illuminante di scena', 'cct': 'CCT per "Planck" (K)',
  'mix': 'Mix: 0 = A lineare  ->  1 = B spettrale', 'red_damp': 'Smorzamento rosso nel ramo B (empirico)',
  'wr': 'Peso R (ramo A)', 'wg': 'Peso G (ramo A)', 'wb': 'Peso B (ramo A)',
  'fit_btn': 'Pesi A = miglior fit della LUT',
  'ev': 'Esposizione (EV)', 'contrast': 'Contrasto', 'mid': 'Punto medio (log E)',
  'fog': 'Velo (nero minimo)', 'dmax': 'Bianco massimo',
  'hal_amt': 'Halation: intensità', 'hal_rad': 'Halation: raggio (% larghezza)', 'hal_thr': 'Halation: soglia',
  'grain': 'Grana: intensità', 'grain_size': 'Grana: dimensione',
  'view_result': 'Risultato (mix)', 'view_origsplit': 'Originale | Risultato', 'split_pos': 'Posizione dello split', 'view_A': 'A (lineare)', 'view_B': 'B (spettrale)',
  'view_split': 'Split A | B', 'view_diff': 'Differenza (rosso: B più chiaro)',
  'ill_D65': 'D65 (luce diurna)', 'ill_D50': 'D50 (diurna calda)', 'ill_A': 'A (tungsteno)', 'ill_Planck': 'Planck (CCT)',
  'tip_open': 'Carica un raw o un\'immagine. Puoi anche trascinare un file sulla finestra.',
  'tip_save': 'Rilegge il file a piena risoluzione, applica le impostazioni attuali e salva un PNG grigio a 16 bit.',
  'tip_preset_save': 'Salva tutti i valori correnti dei cursori in un file JSON.',
  'tip_preset_load': 'Carica i valori dei cursori da un preset JSON.',
  'tip_reset': 'Ripristina tutti i valori predefiniti.',
  'tip_export_cube': 'Esporta il Risultato attuale (mix A/B + curva, senza grana e halation) come LUT 3D .cube con uscita mono. L\'ingresso deve essere sRGB con gamma e bilanciamento del bianco già applicato.',
  'tip_lut_n': 'Dimensione della griglia della LUT spettrale. 17 è veloce e va bene per quasi tutte le immagini; 25-33 ammorbidisce i colori saturi; 49 è molto preciso ma la prima volta richiede minuti (poi resta in cache).',
  'tip_lut_apply': 'Calcola (o carica da disco) la LUT con la N scelta e passa a quella. L\'anteprima continua a funzionare durante il calcolo.',
  'tip_cube_size': 'Numero di nodi per asse del file .cube esportato. 33 è la dimensione usuale, 65 è più precisa e più pesante.',
  'tip_language': 'Lingua dell\'interfaccia. La finestra si riavvia mantenendo impostazioni e immagine.',
  'tip_red_cut': 'Lunghezza d\'onda a cui la sensibilità scende a metà. 560 segue il datasheet. Più basso = pellicola cieca a più rosso/arancio (labbra, pelle, mattoni più scuri). Verso 600 si avvicina a una pancromatica. Ricalcola la LUT (un po\' più lento).',
  'tip_red_width': 'Ampiezza della transizione del taglio rosso. 1-3 nm = bordo netto come nel grafico. 15-25 nm = sfumato, gli arancioni mantengono un po\' di luminosità. Ricalcola la LUT.',
  'tip_uv_cut': 'Azzera la sensibilità sotto questa lunghezza d\'onda. 350 = off. A 400-420 elimina l\'UV che la camera non vede (e che il modello spettrale solo estrapola), rendendo i blu meno chiari. Ricalcola la LUT.',
  'tip_tungsten': 'Attivalo se il grafico di sensibilità era misurato sotto lampada al tungsteno 2850K e non corretto: divide per lo spettro della sorgente. La risposta al blu sale molto. Ricalcola la LUT.',
  'tip_illum': 'Luce con cui si assume illuminata la scena per calcolare l\'esposizione della pellicola. D65 = luce diurna, D50 = più calda, A = tungsteno (poca energia blu, blu più scuri), Planck = qualsiasi temperatura. Ricalcola la LUT.',
  'tip_cct': 'Temperatura di colore usata solo con l\'illuminante "Planck (CCT)".',
  'tip_mix': 'Mescola l\'esposizione dei due rami prima della curva. 0 = solo mix lineare dei canali, 1 = solo LUT spettrale. Lo spettrale schiarisce di più i blu; il lineare tiene i rossi più scuri.',
  'tip_red_damp': 'Riduce il canale rosso prima della ricerca nella LUT spettrale, per scurire i rossi che lo spettrale rende troppo chiari (labbra). Correttivo empirico, non fisico. Ricalcola la ricerca.',
  'tip_wr': 'Contributo del canale rosso al mix lineare (ramo A). I tre pesi vengono normalizzati a somma 1.',
  'tip_wg': 'Contributo del canale verde al mix lineare (ramo A).',
  'tip_wb': 'Contributo del canale blu al mix lineare (ramo A).',
  'tip_fit_btn': 'Imposta i pesi A sulla combinazione lineare che meglio approssima la LUT spettrale su tutta la gamut sRGB.',
  'tip_ev': 'Esposizione vera in stop: tutto si schiarisce o si scurisce, le alte luci possono andare a bianco.',
  'tip_contrast': 'Pendenza della curva caratteristica. Più alto = immagine più dura, ombre e luci più schiacciate.',
  'tip_mid': 'Sposta i mezzitoni senza mandare in clipping le luci, come una gamma. Più negativo = mezzitoni più chiari.',
  'tip_fog': 'Livello minimo del nero. Alzandolo i neri diventano grigi, come il velo della base della pellicola.',
  'tip_dmax': 'Livello massimo del bianco. Abbassandolo il bianco diventa grigio chiaro, come il bianco della carta.',
  'tip_hal_amt': 'Quanto le alte luci sbordano attorno a sé, come la luce che rimbalza sulla base della pellicola.',
  'tip_hal_rad': 'Estensione dell\'alone di halation, in percentuale della larghezza dell\'immagine.',
  'tip_hal_thr': 'Luminosità oltre la quale una zona produce halation.',
  'tip_grain': 'Forza della grana, più marcata nei mezzitoni.',
  'tip_grain_size': 'Grossezza dei grani, scalata sulla larghezza dell\'immagine.',
  'tip_view_result': 'Immagine finale: mix A/B, curva ed effetti.',
  'tip_view_origsplit': 'A sinistra l\'originale a colori (raw sviluppato in sRGB), a destra il risultato elaborato. Sposta la posizione dello split per confrontare qualsiasi zona.',
  'tip_split_pos': 'Posizione orizzontale della linea di divisione nelle viste split (Originale | Risultato e A | B).',
  'tip_view_A': 'Solo il mix lineare dei canali (con la curva attuale).',
  'tip_view_B': 'Solo la LUT spettrale (con la curva attuale).',
  'tip_view_split': 'Metà sinistra A, metà destra B, per confrontare direttamente.',
  'tip_view_diff': 'Differenza B - A dopo la curva. Rosso = spettrale più chiaro, blu = spettrale più scuro.',
 }}


def load_settings():
    try:
        f = Path.home() / '.ortho_lab' / 'settings.json'
        if f.exists():
            return json.loads(f.read_text())
    except Exception:
        pass
    return {}


def save_settings(**kw):
    try:
        d = Path.home() / '.ortho_lab'
        d.mkdir(exist_ok=True)
        cur = load_settings()
        cur.update(kw)
        (d / 'settings.json').write_text(json.dumps(cur))
    except Exception:
        pass


def detect_language():
    lang = load_settings().get('lang')
    if lang in TXT:
        return lang
    try:
        import ctypes
        if (ctypes.windll.kernel32.GetUserDefaultUILanguage() & 0xFF) == 0x10:
            return 'it'
    except Exception:
        for k in ('LC_ALL', 'LANG'):
            if os.environ.get(k, '').lower().startswith('it'):
                return 'it'
    return 'en'


# ============================ colour and spectra ==============================
def srgb_decode(v):
    v = np.asarray(v, dtype=np.float64)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def srgb_encode(v):
    v = np.clip(v, 0, 1)
    return np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055)


def planck(T):
    l = WL * 1e-9
    p = l ** -5 / (np.exp(1.4388e-2 / (l * T)) - 1.0)
    return p / p[np.argmin(np.abs(WL - 560))]


def load_colorimetry():
    """Matrix A (linear sRGB = A @ r) under D65, and the illuminant dictionary."""
    ref = np.argmin(np.abs(WL - 560))
    ill = {'D65': _ILL_D65 / _ILL_D65[ref], 'D50': _ILL_D50 / _ILL_D50[ref],
           'A': _ILL_A / _ILL_A[ref]}
    k = 1.0 / np.sum(_CMFS[:, 1] * _ILL_D65)
    xyz_from_r = k * (_CMFS * _ILL_D65[:, None]).T
    return _M_XYZ_TO_SRGB @ xyz_from_r, ill


def sigmoid(x):
    return 0.5 + x / (2.0 * np.sqrt(1.0 + x * x))


def fit_spectrum(A, target, c0):
    x = (WL - WL[0]) / (WL[-1] - WL[0])
    P = np.stack([x * x, x, np.ones_like(x)], 1)
    sol = least_squares(lambda c: A @ sigmoid(P @ c) - target, c0, method='lm',
                        xtol=1e-10, ftol=1e-10)
    return sol.x, sigmoid(P @ sol.x)


def build_spectra(N, A, progress=None):
    """Spectrum r(l) for each node of an N^3 grid over encoded sRGB."""
    nodes = np.linspace(0, 1, N)
    lin = np.clip(srgb_decode(nodes), 0.004, 0.996)
    R = np.zeros((N, N, N, len(WL)), np.float32)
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
                c, r = fit_spectrum(A, tgt, c0)
                c_prev = c
                if k == 0:
                    c_col = c
                    if j == 0:
                        c_row = c
                R[i, j, k] = r
        if progress:
            progress(i + 1, N)
    return R


LUT_SIZES = [9, 13, 17, 25, 33, 49]


def spectra_cache_path(N):
    return Path.home() / '.ortho_lab' / f'spectra_N{N}.npy'


def get_spectra(N, A, progress=None):
    cache = spectra_cache_path(N)
    if cache.exists():
        try:
            R = np.load(cache)
            if R.shape == (N, N, N, len(WL)):
                return R
        except Exception:
            pass
    R = build_spectra(N, A, progress)
    try:
        cache.parent.mkdir(exist_ok=True)
        np.save(cache, R)
    except Exception:
        pass
    return R


# ================================== engine ====================================
class Engine:
    def __init__(self, R, illums):
        self.N = R.shape[0]
        self.R = R.reshape(-1, R.shape[-1]).astype(np.float64)
        self.illums = illums
        self._cache = (None, None)
        nodes = srgb_decode(np.linspace(0, 1, self.N))
        self.X = np.stack(np.meshgrid(nodes, nodes, nodes, indexing='ij'), -1).reshape(-1, 3)

    @staticmethod
    def film_key(p):
        return (p['red_cut'], p['red_width'], p['uv_cut'], p['tungsten'], p['illum'], p['cct'])

    def film_curve(self, p):
        S = np.nan_to_num(PchipInterpolator(BASE_PTS[:, 0], BASE_PTS[:, 1],
                                            extrapolate=False)(WL))
        S = S / (1.0 + np.exp((WL - p['red_cut']) / max(p['red_width'], 0.5)))
        if p['uv_cut'] > 350:
            S = S / (1.0 + np.exp(-(WL - p['uv_cut']) / 4.0))
        if p['tungsten']:
            S = S / planck(2850.0)
            S /= S.max()
        return S

    def illuminant(self, p):
        return planck(p['cct']) if p['illum'] == 'Planck' else self.illums[p['illum']]

    def E_lut(self, p):
        key = self.film_key(p)
        if self._cache[0] == key:
            return self._cache[1]
        wf = self.illuminant(p) * self.film_curve(p)
        E = (self.R @ wf).reshape(self.N, self.N, self.N)
        E = E - E[0, 0, 0]
        E = E / E[-1, -1, -1]
        self._cache = (key, E)
        return E

    def fit_weights(self, p):
        E = self.E_lut(p).reshape(-1)
        w, *_ = np.linalg.lstsq(self.X, E, rcond=None)
        w = np.clip(w, 0, None)
        return w / w.sum()


def lookup(E_lut, rgb_lin, damp, strip=512):
    N = E_lut.shape[0]
    out = np.empty(rgb_lin.shape[:2], np.float32)
    for y in range(0, rgb_lin.shape[0], strip):
        blk = rgb_lin[y:y + strip].copy()
        if damp:
            blk[..., 0] *= (1.0 - damp)
        enc = srgb_encode(blk) * (N - 1)
        out[y:y + strip] = map_coordinates(E_lut, enc.transpose(2, 0, 1),
                                           order=1, mode='nearest')
    return out


def hd(E, p):
    logE = np.log10(np.maximum(E * 2.0 ** p['ev'], 1e-6))
    c, m = p['contrast'], p['mid']
    sig = lambda x: 1.0 / (1.0 + np.exp(-c * (x - m)))
    d0, d1 = sig(-6.0), sig(0.0)
    d = np.clip((sig(logE) - d0) / (d1 - d0), 0, 1)
    return p['fog'] + (p['dmax'] - p['fog']) * d


def effects(g, p):
    h, w = g.shape
    if p['hal_amt'] > 0:
        hi = np.clip((g - p['hal_thr']) / (1.0 - p['hal_thr'] + 1e-6), 0, 1)
        g = g + p['hal_amt'] * gaussian_filter(hi, max(p['hal_rad'] / 100.0 * w, 0.5))
    if p['grain'] > 0:
        n = np.random.default_rng(1234).standard_normal((h, w)).astype(np.float32)
        sigma = p['grain_size'] * (w / 1000.0) * 0.7
        if sigma > 0.3:
            n = gaussian_filter(n, sigma)
            n /= max(n.std(), 1e-6)
        g = g + p['grain'] * 0.12 * n * (4.0 * g * (1.0 - g))
    return np.clip(g, 0, 1)


def compute(rgb, p, eng, cache):
    """Returns (E_lin, E_spc). 'cache' skips the lookup when the film settings are unchanged."""
    w = np.array([p['wr'], p['wg'], p['wb']], np.float64)
    w = (w / max(w.sum(), 1e-6)).astype(np.float32)
    E_lin = np.clip(rgb @ w, 0, None)
    key = Engine.film_key(p) + (p['red_damp'],)
    if cache.get('key') != key:
        cache['E_spc'] = lookup(eng.E_lut(p), rgb, p['red_damp'])
        cache['key'] = key
    return E_lin, cache['E_spc']


def render(rgb, p, eng, cache):
    E_lin, E_spc = compute(rgb, p, eng, cache)
    view = p['view']
    A_, B_ = hd(E_lin, p), hd(E_spc, p)
    if view == 'diff':
        d = B_ - A_
        s = max(np.percentile(np.abs(d), 99.5), 1e-4)
        t = np.clip(d / s, -1, 1)
        pos, neg = np.clip(t, 0, 1), np.clip(-t, 0, 1)
        return np.stack([1 - neg, 1 - pos - neg, 1 - pos], -1)
    if view == 'A':
        g = effects(A_, p)
    elif view == 'B':
        g = effects(B_, p)
    elif view == 'split':
        pos = int(np.clip(p['split_pos'], 0.02, 0.98) * A_.shape[1])
        g = np.concatenate([effects(A_, p)[:, :pos], effects(B_, p)[:, pos:]], 1)
        g[:, pos] = 1.0
    elif view == 'origsplit':
        res = effects(hd((1 - p['mix']) * E_lin + p['mix'] * E_spc, p), p)
        out = np.dstack([res] * 3)
        pos = int(np.clip(p['split_pos'], 0.02, 0.98) * res.shape[1])
        out[:, :pos] = srgb_encode(rgb[:, :pos]).astype(np.float32)
        out[:, pos] = 1.0
        return out
    else:
        g = effects(hd((1 - p['mix']) * E_lin + p['mix'] * E_spc, p), p)
    return np.dstack([g] * 3)


def cube_values(p, eng, M):
    """Result curve sampled on an M^3 grid of encoded sRGB (red varies fastest). Mono output."""
    g = np.linspace(0, 1, M)
    grid = np.stack(np.meshgrid(g, g, g, indexing='ij'), -1)[..., ::-1]   # (b,g,r) -> (r,g,b)
    rgb_lin = srgb_decode(grid.reshape(M * M, M, 3)).astype(np.float32)
    E_lin, E_spc = compute(rgb_lin, p, eng, {})
    out = hd((1 - p['mix']) * E_lin + p['mix'] * E_spc, p)
    return np.clip(out, 0, 1).reshape(-1)


def write_cube(path, vals, M, title='OrthoLab'):
    with open(path, 'w') as f:
        f.write(f'TITLE "{title}"\nLUT_3D_SIZE {M}\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 1 1 1\n')
        np.savetxt(f, np.repeat(vals[:, None], 3, 1), fmt='%.6f')


# ================================== images ====================================
def load_linear(path, half):
    ext = Path(path).suffix.lower()
    if ext in RAW_EXT:
        import rawpy
        with rawpy.imread(path) as raw:
            rgb = raw.postprocess(gamma=(1, 1), no_auto_bright=True, output_bps=16,
                                  use_camera_wb=True, half_size=half,
                                  output_color=rawpy.ColorSpace.sRGB)
        return np.clip(rgb.astype(np.float32) / 65535.0, 0, 1)
    im = np.asarray(Image.open(path).convert('RGB'), dtype=np.float32) / 255.0
    return srgb_decode(im).astype(np.float32)


def downscale(rgb, max_side=1000):
    f = int(np.ceil(max(rgb.shape[:2]) / max_side))
    if f <= 1:
        return rgb
    h, w = (rgb.shape[0] // f) * f, (rgb.shape[1] // f) * f
    return rgb[:h, :w].reshape(h // f, f, w // f, f, 3).mean((1, 3)).astype(np.float32)


# ==================================== GUI =====================================
def run_gui(N, path0, lang, params0=None):
    """Runs the window. Returns a dict if a restart (language change) was requested."""
    import tkinter as tk
    from tkinter import ttk, filedialog
    from PIL import ImageTk
    try:
        from tkinterdnd2 import TkinterDnD, DND_FILES
        root = TkinterDnD.Tk()
        dnd = True
    except Exception:
        root, dnd = tk.Tk(), False

    def T(key, **kw):
        s = TXT[lang][key]
        return s.format(**kw) if kw else s

    root.title(T('title'))
    root.geometry('1280x800')
    q = queue.Queue()
    lock = threading.Lock()
    result = {'restart': None}
    st = dict(N=N, lut_busy=False, A=None, ill=None, eng=None, preview=None, cache={}, path=None, job=None, pil=None, tk=None,
              busy=0, rendering=False, pending=False)

    V = {}
    for k, d in DEFAULTS.items():
        V[k] = (tk.BooleanVar(value=d) if isinstance(d, bool) else
                tk.StringVar(value=d) if isinstance(d, str) else tk.DoubleVar(value=d))
    illum_names = [T('ill_' + k) for k in ILLUMS]
    illum_var = tk.StringVar(value=illum_names[0])

    def set_params(d):
        for k, v in d.items():
            if k == 'illum' and v in ILLUMS:
                illum_var.set(illum_names[ILLUMS.index(v)])
            if k in V:
                V[k].set(v)

    def P():
        d = {k: v.get() for k, v in V.items()}
        names = illum_names
        d['illum'] = ILLUMS[names.index(illum_var.get())] if illum_var.get() in names else 'D65'
        return d

    if params0:
        set_params(params0)

    # ---- tooltips ----
    class Tip:
        def __init__(self, widget, text):
            self.w, self.text, self.tw, self.job = widget, text, None, None
            widget.bind('<Enter>', self.enter, add='+')
            widget.bind('<Leave>', self.leave, add='+')
            widget.bind('<ButtonPress>', self.leave, add='+')

        def enter(self, _e=None):
            self.leave()
            self.job = self.w.after(450, self.show)

        def show(self):
            self.job = None
            x = self.w.winfo_rootx() + 24
            y = self.w.winfo_rooty() + self.w.winfo_height() + 4
            self.tw = tk.Toplevel(self.w)
            self.tw.wm_overrideredirect(True)
            self.tw.wm_geometry(f'+{x}+{y}')
            tk.Label(self.tw, text=self.text, justify='left', background='#ffffe0',
                     relief='solid', borderwidth=1, wraplength=340, padx=6, pady=4).pack()

        def leave(self, _e=None):
            if self.job:
                self.w.after_cancel(self.job)
                self.job = None
            if self.tw:
                self.tw.destroy()
                self.tw = None

    # ---- layout ----
    root.minsize(760, 420)
    left_outer = ttk.Frame(root)
    left_outer.pack(side='left', fill='y')
    canvas = tk.Canvas(root, bg='#161616', highlightthickness=0)
    canvas.pack(side='right', fill='both', expand=True)

    # status bar and progress bar stay fixed at the bottom; everything else scrolls
    bottom = ttk.Frame(left_outer, padding=(6, 2))
    bottom.pack(side='bottom', fill='x')
    sc_canvas = tk.Canvas(left_outer, highlightthickness=0, width=310)
    vsb = ttk.Scrollbar(left_outer, orient='vertical', command=sc_canvas.yview)
    sc_canvas.configure(yscrollcommand=vsb.set)
    vsb.pack(side='right', fill='y')
    sc_canvas.pack(side='left', fill='y', expand=True)
    left = ttk.Frame(sc_canvas, padding=6)
    sc_canvas.create_window((0, 0), window=left, anchor='nw')

    def _fit_left(_e=None):
        sc_canvas.configure(scrollregion=sc_canvas.bbox('all'), width=left.winfo_reqwidth())
    left.bind('<Configure>', _fit_left)

    def _wheel(e):
        w = root.winfo_containing(e.x_root, e.y_root)
        while w is not None and w is not left_outer:
            w = getattr(w, 'master', None)
        if w is None:
            return
        if getattr(e, 'num', None) == 4:
            step = -1
        elif getattr(e, 'num', None) == 5:
            step = 1
        else:
            step = -1 if e.delta > 0 else 1
        sc_canvas.yview_scroll(step * 2, 'units')
    root.bind_all('<MouseWheel>', _wheel)
    root.bind_all('<Button-4>', _wheel)
    root.bind_all('<Button-5>', _wheel)
    status = tk.StringVar(value=T('busy'))
    ttk.Label(bottom, textvariable=status, wraplength=270, foreground='#555').pack(anchor='w')
    pb = ttk.Progressbar(bottom, mode='indeterminate', length=270)
    pb.pack(anchor='w', pady=(2, 0))

    top = ttk.Frame(left)
    top.pack(fill='x')
    nb = ttk.Notebook(left)
    nb.pack(fill='x', pady=6)
    tabs = {n: ttk.Frame(nb, padding=6) for n in ('film', 'mix', 'fx', 'lut')}
    for n, f in tabs.items():
        nb.add(f, text=T('tab_' + n))

    def set_busy(delta):
        was = st['busy'] > 0
        st['busy'] = max(0, st['busy'] + delta)
        now = st['busy'] > 0
        if now and not was:
            pb.start(12)
        elif was and not now:
            pb.stop()

    def run_bg(fn):
        set_busy(+1)

        def wrapper():
            try:
                fn()
            except Exception as e:  # noqa
                q.put(('error', str(e)))
            finally:
                q.put(('done',))
        threading.Thread(target=wrapper, daemon=True).start()

    def schedule(*_):
        if st['job']:
            root.after_cancel(st['job'])
        st['job'] = root.after(30, update)

    def slider(tab, key, lo, hi, res):
        parent = tabs[tab] if isinstance(tab, str) else tab
        lab = ttk.Label(parent, text=T(key))
        lab.pack(anchor='w')
        sc = tk.Scale(parent, from_=lo, to=hi, resolution=res, orient='horizontal',
                      variable=V[key], length=270, command=lambda _v: schedule())
        sc.pack(anchor='w')
        Tip(lab, T('tip_' + key))
        Tip(sc, T('tip_' + key))

    # film tab
    slider('film', 'red_cut', 520, 640, 1)
    slider('film', 'red_width', 1, 25, 0.5)
    slider('film', 'uv_cut', 350, 430, 1)
    ck = ttk.Checkbutton(tabs['film'], text=T('tungsten'), variable=V['tungsten'], command=schedule)
    ck.pack(anchor='w', pady=2)
    Tip(ck, T('tip_tungsten'))
    il = ttk.Label(tabs['film'], text=T('illum'))
    il.pack(anchor='w')
    cb = ttk.Combobox(tabs['film'], values=illum_names, textvariable=illum_var,
                      state='readonly', width=26)
    cb.pack(anchor='w')
    cb.bind('<<ComboboxSelected>>', schedule)
    Tip(il, T('tip_illum'))
    Tip(cb, T('tip_illum'))
    slider('film', 'cct', 2000, 10000, 100)

    # mix tab
    slider('mix', 'mix', 0, 1, 0.01)
    slider('mix', 'red_damp', 0, 0.8, 0.01)
    for key in ('wr', 'wg', 'wb'):
        slider('mix', key, 0, 1, 0.01)

    def fit_w():
        if st['eng']:
            with lock:
                w = st['eng'].fit_weights(P())
            for k, x in zip(('wr', 'wg', 'wb'), w):
                V[k].set(round(float(x), 3))
            schedule()
    b = ttk.Button(tabs['mix'], text=T('fit_btn'), command=fit_w)
    b.pack(anchor='w', pady=2)
    Tip(b, T('tip_fit_btn'))
    slider('mix', 'ev', -3, 3, 0.05)
    slider('mix', 'contrast', 0.5, 8, 0.05)
    slider('mix', 'mid', -2.5, 0.5, 0.01)
    slider('mix', 'fog', 0, 0.3, 0.005)
    slider('mix', 'dmax', 0.7, 1, 0.005)

    # effects tab
    slider('fx', 'hal_amt', 0, 1, 0.01)
    slider('fx', 'hal_rad', 0.2, 6, 0.1)
    slider('fx', 'hal_thr', 0.4, 1, 0.01)
    slider('fx', 'grain', 0, 1, 0.01)
    slider('fx', 'grain_size', 0.5, 4, 0.1)

    # LUT tab
    def apply_lut():
        n = int(lut_n.get())
        if st['lut_busy'] or st['A'] is None or n == st['N']:
            return
        st['lut_busy'] = True
        status.set(T('boot', N=n))

        def work():
            prog = lambda i, k: q.put(('status', T('fit', i=i, n=k)))
            R = get_spectra(n, st['A'], prog)
            q.put(('engine', Engine(R, st['ill']), n))
        run_bg(work)

    lt = tabs['lut']
    ttk.Label(lt, text=T('lut_help'), wraplength=270, justify='left').pack(anchor='w', pady=(0, 8))
    l1 = ttk.Label(lt, text=T('lut_n'))
    l1.pack(anchor='w')
    lut_n = tk.StringVar(value=str(N))
    lcb2 = ttk.Combobox(lt, values=[str(n) for n in LUT_SIZES], textvariable=lut_n,
                        state='readonly', width=8)
    lcb2.pack(anchor='w')
    lut_info = tk.StringVar()
    ttk.Label(lt, textvariable=lut_info, wraplength=270, foreground='#555').pack(anchor='w', pady=4)

    def refresh_lut_info(*_):
        n = int(lut_n.get())
        if n == st['N']:
            lut_info.set(T('lut_current', n=n))
        elif spectra_cache_path(n).exists():
            lut_info.set(T('lut_cached'))
        else:
            lut_info.set(T('lut_est', s=max(1, int(n ** 3 * 0.0011))))
    lcb2.bind('<<ComboboxSelected>>', refresh_lut_info)
    refresh_lut_info()
    bl = ttk.Button(lt, text=T('lut_apply'), command=apply_lut)
    bl.pack(anchor='w', pady=2)
    for w_ in (l1, lcb2, bl):
        Tip(w_, T('tip_lut_n') if w_ is not bl else T('tip_lut_apply'))
    ttk.Separator(lt).pack(fill='x', pady=10)
    l2 = ttk.Label(lt, text=T('cube_size'))
    l2.pack(anchor='w')
    cube_size = tk.StringVar(value='33')
    ccb = ttk.Combobox(lt, values=['17', '33', '65'], textvariable=cube_size,
                       state='readonly', width=8)
    ccb.pack(anchor='w')
    Tip(l2, T('tip_cube_size'))
    Tip(ccb, T('tip_cube_size'))

    # view
    vf = ttk.LabelFrame(left, text=T('view'))
    vf.pack(fill='x')
    for v in VIEWS:
        rb = ttk.Radiobutton(vf, text=T('view_' + v), value=v, variable=V['view'], command=schedule)
        rb.pack(anchor='w')
        Tip(rb, T('tip_view_' + v))
    slider(vf, 'split_pos', 0.02, 0.98, 0.01)

    # ---- rendering (worker thread, latest wins) ----
    def show(arr=None):
        if arr is not None:
            st['pil'] = Image.fromarray((np.clip(arr, 0, 1) * 255 + 0.5).astype(np.uint8))
        if st['pil'] is None:
            return
        cw, ch = max(canvas.winfo_width(), 50), max(canvas.winfo_height(), 50)
        im = st['pil']
        s = min(cw / im.width, ch / im.height)
        im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.BILINEAR)
        st['tk'] = ImageTk.PhotoImage(im)
        canvas.delete('all')
        canvas.create_image(cw // 2, ch // 2, image=st['tk'])

    def update():
        st['job'] = None
        if st['eng'] is None or st['preview'] is None:
            return
        if st['rendering']:
            st['pending'] = True
            return
        st['rendering'] = True
        p, eng, prev, cache = P(), st['eng'], st['preview'], st['cache']

        def work():
            t0 = time.time()
            try:
                with lock:
                    arr = render(prev, p, eng, cache)
                q.put(('frame', arr, time.time() - t0))
            except Exception as e:  # noqa
                q.put(('rerror', str(e)))
        run_bg(work)

    def load_async(path):
        status.set(T('loading', f=os.path.basename(path)))

        def work():
            rgb = downscale(load_linear(path, half=True), 1000)
            q.put(('loaded', path, rgb))
        run_bg(work)

    def open_file(path=None):
        path = path or filedialog.askopenfilename(
            filetypes=[(T('ft_img'), '*.arw *.nef *.cr2 *.cr3 *.dng *.raf *.orf *.rw2 *.pef '
                        '*.jpg *.jpeg *.png *.tif *.tiff'), (T('ft_all'), '*.*')])
        if path:
            load_async(path)

    def save_file():
        if not st['path'] or st['eng'] is None:
            return
        out = filedialog.asksaveasfilename(defaultextension='.png',
                                           initialfile=Path(st['path']).stem + '_ortho.png',
                                           filetypes=[(T('ft_png'), '*.png')])
        if not out:
            return
        p, eng, src = P(), st['eng'], st['path']
        p['view'] = 'result'
        status.set(T('saving'))

        def work():
            rgb = load_linear(src, half=False)
            with lock:
                E_lin, E_spc = compute(rgb, p, eng, {})
            g = effects(hd((1 - p['mix']) * E_lin + p['mix'] * E_spc, p), p)
            Image.fromarray((g * 65535 + 0.5).astype(np.uint16)).save(out)
            q.put(('status', T('saved', f=out)))
        run_bg(work)

    def export_cube():
        if st['eng'] is None:
            return
        out = filedialog.asksaveasfilename(defaultextension='.cube',
                                           initialfile='ortho.cube',
                                           filetypes=[(T('ft_cube'), '*.cube')])
        if not out:
            return
        p, eng, M = P(), st['eng'], int(cube_size.get())

        def work():
            with lock:
                vals = cube_values(p, eng, M)
            write_cube(out, vals, M)
            q.put(('status', T('cube_saved', f=out)))
        run_bg(work)

    def save_preset():
        f = filedialog.asksaveasfilename(defaultextension='.json',
                                         filetypes=[(T('ft_preset'), '*.json')])
        if f:
            Path(f).write_text(json.dumps(P(), indent=1))

    def load_preset():
        f = filedialog.askopenfilename(filetypes=[(T('ft_preset'), '*.json')])
        if f:
            set_params(json.loads(Path(f).read_text()))
            schedule()

    def reset():
        set_params(DEFAULTS)
        fit_w()

    def change_lang(_e=None):
        new = 'it' if lang_var.get() == 'Italiano' else 'en'
        if new != lang:
            save_settings(lang=new)
            result['restart'] = dict(lang=new, params=P(), path=st['path'], N=st['N'])
            root.after(0, root.destroy)

    for i, (key, cmd) in enumerate((('open', open_file), ('save', save_file),
                                    ('preset_save', save_preset), ('preset_load', load_preset),
                                    ('reset', reset), ('export_cube', export_cube))):
        btn = ttk.Button(top, text=T(key), command=cmd)
        btn.grid(row=i // 2, column=i % 2, padx=2, pady=2, sticky='we')
        Tip(btn, T('tip_' + key))
    lang_var = tk.StringVar(value='Italiano' if lang == 'it' else 'English')
    lf = ttk.Frame(top)
    lf.grid(row=3, column=0, columnspan=2, padx=2, pady=2, sticky='we')
    lbl = ttk.Label(lf, text=T('language') + ':')
    lbl.pack(side='left')
    lcb = ttk.Combobox(lf, values=['English', 'Italiano'], textvariable=lang_var,
                       state='readonly', width=9)
    lcb.pack(side='left', padx=3)
    lcb.bind('<<ComboboxSelected>>', change_lang)
    Tip(lbl, T('tip_language'))
    Tip(lcb, T('tip_language'))
    for w_ in (cb, lcb, lcb2, ccb):          # the wheel scrolls the panel, not the menus
        w_.bind('<MouseWheel>', lambda e: 'break')

    if dnd:
        root.drop_target_register(DND_FILES)
        root.dnd_bind('<<Drop>>', lambda e: open_file(root.tk.splitlist(e.data)[0]))
    canvas.bind('<Configure>', lambda e: show())

    def poll():
        try:
            while True:
                m = q.get_nowait()
                kind = m[0]
                if kind == 'status':
                    status.set(m[1])
                elif kind == 'ready':
                    st['eng'] = m[1]
                    fit_w()
                    status.set(T('ready_dnd') if dnd else T('ready'))
                    if path0:
                        load_async(path0)
                elif kind == 'engine':
                    st['eng'], st['N'], st['cache'], st['lut_busy'] = m[1], m[2], {}, False
                    save_settings(N=m[2])
                    refresh_lut_info()
                    status.set(T('lut_done', n=m[2]))
                    schedule()
                elif kind == 'loaded':
                    st['path'], st['preview'], st['cache'] = m[1], m[2], {}
                    status.set(os.path.basename(m[1]))
                    schedule()
                elif kind == 'frame':
                    show(m[1])
                    st['rendering'] = False
                    if st['path']:
                        status.set(T('rendered', f=os.path.basename(st['path']), s=m[2]))
                    if st['pending']:
                        st['pending'] = False
                        update()
                elif kind == 'rerror':
                    st['rendering'] = False
                    status.set(T('error', e=m[1]))
                elif kind == 'error':
                    st['lut_busy'] = False
                    status.set(T('error', e=m[1]))
                elif kind == 'done':
                    set_busy(-1)
        except queue.Empty:
            pass
        root.after(80, poll)

    def boot():
        q.put(('status', T('boot', N=N)))
        A, ill = load_colorimetry()
        st['A'], st['ill'] = A, ill
        prog = lambda i, n: q.put(('status', T('fit', i=i, n=n)))
        R = get_spectra(N, A, prog)
        q.put(('ready', Engine(R, ill)))
    run_bg(boot)
    poll()
    root.mainloop()
    return result['restart']


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('file', nargs='?')
    ap.add_argument('--N', type=int, default=None, help='LUT size (17 fast, 33 precise)')
    ap.add_argument('--lang', choices=list(TXT), default=None)
    a = ap.parse_args()
    cfg = dict(lang=a.lang or detect_language(), params=None, path=a.file,
               N=a.N or int(load_settings().get('N', 17)))
    while cfg:
        cfg = run_gui(cfg['N'], cfg['path'], cfg['lang'], cfg['params'])
