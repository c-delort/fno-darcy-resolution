"""Expérience 1 : entraîner un FNO sur Darcy en 16x16, puis le tester en 16x16 et en 32x32."""
import json

import matplotlib.pyplot as plt
import torch
from neuralop.models import FNO

from common import count_params, evaluate, load_data, train

train_loader, test_loaders, data_processor = load_data()

model = FNO(
    n_modes=(8, 8),       # 8 modes de Fourier au total par direction, soit |k| <= 4 environ
    in_channels=1,        # la perméabilité a(x)
    out_channels=1,       # la pression u(x)
    hidden_channels=32,   # largeur du réseau dans l'espace « relevé »
    n_layers=4,           # 4 couches de Fourier
)
print(f"FNO : {count_params(model):,} paramètres")

model = train(model, train_loader, data_processor, n_epochs=20)
errors = evaluate(model, test_loaders, data_processor)
print("\nErreur L2 relative en test :")
for res, e in errors.items():
    print(f"  {res}x{res} : {100 * e:.1f} %")
json.dump({str(k): v for k, v in errors.items()}, open("results_01.json", "w"), indent=2)

# --- Figure : un exemple de test en 32x32 (résolution jamais vue à l'entraînement) ---
model.eval()
data_processor.eval()
with torch.no_grad():
    batch = data_processor.preprocess(next(iter(test_loaders[32])))
    pred, batch = data_processor.postprocess(model(batch["x"]), batch)

i = 0
a, u, u_hat = batch["x"][i, 0], batch["y"][i, 0], pred[i, 0]
fig, ax = plt.subplots(1, 4, figsize=(14, 3.4))
for k, (img, title) in enumerate([
    (a, "Entrée : perméabilité a(x)"),
    (u, "Vérité : pression u(x)"),
    (u_hat, "Prédiction FNO"),
    ((u_hat - u).abs(), "|Erreur|"),
]):
    im = ax[k].imshow(img, cmap="viridis" if k < 3 else "magma")
    ax[k].set_title(title, fontsize=10)
    ax[k].axis("off")
    fig.colorbar(im, ax=ax[k], fraction=0.046)
fig.suptitle("FNO entraîné en 16x16, testé en 32x32")
fig.tight_layout()
fig.savefig("fig_01_prediction_32.png", dpi=150)
print("\nFigure enregistrée : fig_01_prediction_32.png")
