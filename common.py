"""Fonctions communes aux trois expériences : chargement des données, entraînement, évaluation."""
import time

import torch
from neuralop import LpLoss
from neuralop.data.datasets import load_darcy_flow_small

torch.manual_seed(0)
DEVICE = "cpu"

# Erreur L2 relative : ||pred - vrai|| / ||vrai||, moyennée sur les échantillons.
# C'est la métrique standard des papiers sur les neural operators.
rel_l2 = LpLoss(d=2, p=2, reduction="mean")


def load_data(n_train=1000):
    """Darcy 2D : entrée = perméabilité a(x) (champ binaire), sortie = pression u(x).
    Entraînement en 16x16 ; test en 16x16 ET en 32x32 (résolution jamais vue)."""
    train_loader, test_loaders, data_processor = load_darcy_flow_small(
        n_train=n_train,
        batch_size=32,
        test_resolutions=[16, 32],
        n_tests=[100, 50],
        test_batch_sizes=[32, 32],
    )
    # On recrée les DataLoader sans processus secondaire (num_workers=0) :
    # sinon le script plante sous macOS et Windows.
    DL = torch.utils.data.DataLoader
    train_loader = DL(train_loader.dataset, batch_size=32, shuffle=True, num_workers=0)
    test_loaders = {r: DL(l.dataset, batch_size=32, shuffle=False, num_workers=0) for r, l in test_loaders.items()}
    return train_loader, test_loaders, data_processor.to(DEVICE)


def train(model, train_loader, data_processor, n_epochs=20, lr=8e-3, verbose=True):
    """Boucle d'entraînement minimale, écrite à la main pour voir chaque étape."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
    t0 = time.time()
    for epoch in range(n_epochs):
        model.train()
        data_processor.train()  # en mode train, la sortie vraie y est normalisée
        total = 0.0
        for batch in train_loader:
            batch = data_processor.preprocess(batch)
            pred = model(batch["x"])                  # 1. passe avant
            loss = rel_l2(pred, batch["y"])           # 2. erreur
            optimizer.zero_grad()
            loss.backward()                           # 3. gradients (rétropropagation)
            optimizer.step()                          # 4. mise à jour des poids
            total += loss.item()
        scheduler.step()
        if verbose and (epoch % 5 == 0 or epoch == n_epochs - 1):
            print(f"  époque {epoch:3d} | erreur train {total / len(train_loader):.4f} | {time.time() - t0:.0f} s")
    return model


@torch.no_grad()
def evaluate(model, test_loaders, data_processor):
    """Erreur L2 relative (en unités physiques) à chaque résolution de test."""
    model.eval()
    data_processor.eval()  # en mode eval, la prédiction est dé-normalisée
    results = {}
    for res, loader in test_loaders.items():
        errs, n = 0.0, 0
        for batch in loader:
            batch = data_processor.preprocess(batch)
            pred = model(batch["x"])
            pred, batch = data_processor.postprocess(pred, batch)
            errs += rel_l2(pred, batch["y"]).item() * len(pred)
            n += len(pred)
        results[res] = errs / n
    return results


def count_params(model):
    return sum(p.numel() for p in model.parameters())
