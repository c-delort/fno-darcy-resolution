"""Expérience 3 : un CNN classique, entraîné dans les mêmes conditions (16x16), testé en 16x16 et 32x32.
Un CNN apprend des filtres 3x3 définis en PIXELS : si la grille est deux fois plus fine,
chaque filtre « voit » une zone physique deux fois plus petite. Le FNO, lui, apprend ses poids
sur des modes de Fourier, définis en unités physiques, donc indépendants du maillage."""
import json

import torch
import torch.nn as nn

from common import count_params, evaluate, load_data, train


class SimpleCNN(nn.Module):
    def __init__(self, width=48, n_layers=6):
        super().__init__()
        layers = [nn.Conv2d(3, width, 3, padding=1), nn.GELU()]
        for _ in range(n_layers - 2):
            layers += [nn.Conv2d(width, width, 3, padding=1), nn.GELU()]
        layers += [nn.Conv2d(width, 1, 3, padding=1)]
        self.net = nn.Sequential(*layers)

    def forward(self, a):
        # Comme le FNO, on ajoute les coordonnées (x, y) de la grille en entrée.
        n = a.shape[-1]
        g = torch.linspace(0, 1, n)
        gx, gy = torch.meshgrid(g, g, indexing="ij")
        grid = torch.stack([gx, gy]).expand(a.shape[0], -1, -1, -1)
        return self.net(torch.cat([a, grid], dim=1))


train_loader, test_loaders, data_processor = load_data()
torch.manual_seed(0)
cnn = SimpleCNN()
print(f"CNN : {count_params(cnn):,} paramètres")
cnn = train(cnn, train_loader, data_processor, n_epochs=20, lr=2e-3)
errors = evaluate(cnn, test_loaders, data_processor)
print("\nErreur L2 relative en test (CNN) :")
for res, e in errors.items():
    print(f"  {res}x{res} : {100 * e:.1f} %")
json.dump({str(k): v for k, v in errors.items()}, open("results_03.json", "w"), indent=2)
