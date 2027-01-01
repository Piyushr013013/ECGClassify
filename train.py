from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from model import MODELS

EPOCHS = 20
BATCH_SIZE = 64
LR = 0.001


def compute_macro_auroc(y_true, y_prob):
    scores = []
    for i in range(y_true.shape[1]):
        if len(np.unique(y_true[:, i])) == 2:
            scores.append(roc_auc_score(y_true[:, i], y_prob[:, i]))
    return float(np.mean(scores))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = dict(np.load("data/processed/ptbxl.npz"))
    Path("results").mkdir(exist_ok=True)

    train_dataset = TensorDataset(
        torch.from_numpy(data["X_train"]),
        torch.from_numpy(data["y_train"]),
    )
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    X_val = torch.from_numpy(data["X_val"]).to(device)
    y_val = data["y_val"]

    pos_counts = data["y_train"].sum(axis=0)
    neg_counts = len(data["y_train"]) - pos_counts
    pos_weight = torch.tensor(neg_counts / np.maximum(pos_counts, 1.0), device=device)

    for name, model_cls in MODELS.items():
        torch.manual_seed(42)
        model = model_cls().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0001)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        best_val_auroc = 0.0
        for _ in range(EPOCHS):
            model.train()
            for x_batch, y_batch in train_loader:
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)
                optimizer.zero_grad()
                loss = criterion(model(x_batch), y_batch)
                loss.backward()
                optimizer.step()
            scheduler.step()

            model.eval()
            with torch.no_grad():
                val_probs = torch.sigmoid(model(X_val)).cpu().numpy()
            val_auroc = compute_macro_auroc(y_val, val_probs)

            if val_auroc > best_val_auroc:
                best_val_auroc = val_auroc
                torch.save(model.state_dict(), f"results/{name}.pt")

        print(f"Trained {name:14s} | Best Val AUROC: {best_val_auroc:.4f}")


if __name__ == "__main__":
    main()
