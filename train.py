from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from model import MODELS


# Configuration
DATA_PATH = Path("data/processed/ptbxl.npz")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

EPOCHS = 20
BATCH_SIZE = 64
LEARNING_RATE = 0.001

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Load training and validation data
data = np.load(DATA_PATH)

X_train = torch.from_numpy(data["X_train"])
y_train = torch.from_numpy(data["y_train"])
X_val = torch.from_numpy(data["X_val"]).to(device)
y_val = data["y_val"]

train_loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=BATCH_SIZE,
    shuffle=True,
)

# Weight rare classes higher during training
pos_counts = data["y_train"].sum(axis=0)
neg_counts = len(data["y_train"]) - pos_counts
pos_weight = torch.tensor(neg_counts / np.maximum(pos_counts, 1.0), device=device)


# Train each model
for name, model_cls in MODELS.items():
    torch.manual_seed(42)
    model = model_cls().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_val_auroc = 0.0

    for epoch in range(EPOCHS):
        model.train()
        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            outputs = model(x_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()

        scheduler.step()

        # Check validation AUROC
        model.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(model(X_val)).cpu().numpy()

        aucs = []
        for i in range(y_val.shape[1]):
            if len(np.unique(y_val[:, i])) == 2:
                aucs.append(roc_auc_score(y_val[:, i], val_probs[:, i]))
        val_auroc = np.mean(aucs)

        if val_auroc > best_val_auroc:
            best_val_auroc = val_auroc
            torch.save(model.state_dict(), RESULTS_DIR / f"{name}.pt")

    print(f"Trained {name:14s} | Best Val AUROC: {best_val_auroc:.4f}")
