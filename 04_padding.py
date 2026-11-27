"""Expérience 4 (bonus) : l'erreur se concentre sur les bords. Pourquoi ?
La FFT suppose le champ PÉRIODIQUE, alors que la pression de Darcy vaut 0 sur les bords (Dirichlet).
On teste le remède classique : rembourrer le domaine (domain padding) avant la FFT, puis recouper."""
import json

import torch
from neuralop.models import FNO

from common import evaluate, load_data, train

train_loader, test_loaders, data_processor = load_data()
results = {}
for pad in [0.0, 0.25]:
    torch.manual_seed(0)
    model = FNO(n_modes=(8, 8), in_channels=1, out_channels=1, hidden_channels=32, n_layers=4,
                domain_padding=pad if pad > 0 else None)
    model = train(model, train_loader, data_processor, n_epochs=20, verbose=False)
    err = evaluate(model, test_loaders, data_processor)
    results[pad] = err
    print(f"padding {pad:.2f} | erreur 16x16 : {100 * err[16]:.1f} % | 32x32 : {100 * err[32]:.1f} %")
json.dump({str(k): {str(r): e for r, e in v.items()} for k, v in results.items()},
          open("results_04.json", "w"), indent=2)
