"""Expérience 2 : combien de modes de Fourier faut-il garder ?
Attention à la convention de la librairie : n_modes = m garde m fréquences AU TOTAL par direction
(positives et négatives), soit environ |k| < m/2. Sur une grille 16x16, m = 16 = tout le spectre (jusqu'à Nyquist).
Analogie avec la LES : la convolution spectrale de chaque couche agit comme un filtre passe-bas.
Mais le chemin local (W + non-linéarité) peut recréer des petites échelles : on le vérifie sur le spectre."""
import json

import matplotlib.pyplot as plt
import numpy as np
import torch
from neuralop.models import FNO

from common import count_params, evaluate, load_data, train

train_loader, test_loaders, data_processor = load_data()

MODES = [1, 2, 4, 8, 16]
results = {}
models = {}
for m in MODES:
    print(f"\n=== n_modes = {m} ===")
    torch.manual_seed(0)
    model = FNO(n_modes=(m, m), in_channels=1, out_channels=1, hidden_channels=32, n_layers=4)
    model = train(model, train_loader, data_processor, n_epochs=20, verbose=False)
    err = evaluate(model, test_loaders, data_processor)
    results[m] = {"params": count_params(model), "err_16": err[16], "err_32": err[32]}
    models[m] = model
    print(f"  {count_params(model):,} paramètres | erreur 16x16 : {100 * err[16]:.1f} % | 32x32 : {100 * err[32]:.1f} %")

json.dump(results, open("results_02.json", "w"), indent=2)

# --- Figure A : erreur en fonction du nombre de modes ---
fig, ax = plt.subplots(figsize=(5.5, 4))
ax.plot(MODES, [100 * results[m]["err_16"] for m in MODES], "o-", label="test 16x16 (même résolution)")
ax.plot(MODES, [100 * results[m]["err_32"] for m in MODES], "s--", label="test 32x32 (résolution jamais vue)")
ax.set_xscale("log", base=2)
ax.set_xticks(MODES, [str(m) for m in MODES])
ax.set_xlabel("n_modes par direction (fréquences |k| < n_modes/2)")
ax.set_ylabel("Erreur L2 relative (%)")
ax.set_title("FNO sur Darcy : effet de la troncature spectrale")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig("fig_02_error_vs_modes.png", dpi=150)


# --- Figure B : spectre d'énergie radial de la pression, vérité vs prédiction (32x32) ---
def radial_spectrum(fields):
    """Spectre d'énergie moyen E(k), en sommant |FFT|^2 sur des anneaux |k| = cste
    (le même outil que le spectre E(k) en turbulence)."""
    f = np.fft.fft2(fields.numpy())
    energy = (np.abs(f) ** 2).mean(axis=0)
    n = fields.shape[-1]
    kx = np.fft.fftfreq(n) * n
    kr = np.sqrt(kx[:, None] ** 2 + kx[None, :] ** 2).round().astype(int)
    return np.bincount(kr.ravel(), weights=energy.ravel())[: n // 2 + 1]


data_processor.eval()
with torch.no_grad():
    batch = data_processor.preprocess(next(iter(test_loaders[32])))
    y_true = batch["y"][:, 0].clone()
    preds = {}
    for m in [2, 8]:
        models[m].eval()
        p, _ = data_processor.postprocess(models[m](batch["x"]), batch)
        preds[m] = p[:, 0]

fig, ax = plt.subplots(figsize=(5.5, 4))
k = np.arange(len(radial_spectrum(y_true)))
ax.loglog(k[1:], radial_spectrum(y_true)[1:], "k-", lw=2, label="vérité")
for m, style in [(2, "r--"), (8, "b:")]:
    ax.loglog(k[1:], radial_spectrum(preds[m])[1:], style, lw=2, label=f"FNO, n_modes={m} (|k| ≤ {m // 2})")
ax.set_xlabel("Nombre d'onde |k|")
ax.set_ylabel("E(k)")
ax.set_title("Spectre de la pression, test 32x32")
ax.grid(alpha=0.3, which="both")
ax.legend()
fig.tight_layout()
fig.savefig("fig_02_spectrum.png", dpi=150)
print("\nFigures enregistrées : fig_02_error_vs_modes.png, fig_02_spectrum.png")
