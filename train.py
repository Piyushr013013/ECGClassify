"""Train all 4 PyTorch ECG models (with Dropout + Cosine LR) and save best checkpoints."""

from pathlib import Path
import numpy as np, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset
from model import MODELS


def macro_auc(y, p):
    return float(np.mean([roc_auc_score(y[:, i], p[:, i]) for i in range(5) if len(np.unique(y[:, i])) == 2]))


def main(epochs: int = 20, batch_size: int = 64, lr: float = 1e-3) -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = dict(np.load("data/processed/ptbxl.npz"))
    Path("results").mkdir(exist_ok=True)
    tr = DataLoader(TensorDataset(torch.from_numpy(d["X_train"]), torch.from_numpy(d["y_train"])), batch_size, shuffle=True)
    va_x = torch.from_numpy(d["X_val"]).to(dev)
    pw = torch.tensor((len(d["y_train"]) - d["y_train"].sum(0)) / np.maximum(d["y_train"].sum(0), 1), device=dev)

    for name, fn in MODELS.items():
        torch.manual_seed(42)
        m = fn().to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
        best_v = 0.0
        for _ in range(epochs):
            m.train()
            for xb, yb in tr:
                opt.zero_grad(); loss_fn(m(xb.to(dev)), yb.to(dev)).backward(); opt.step()
            sched.step()
            m.eval()
            with torch.no_grad():
                v = macro_auc(d["y_val"], torch.sigmoid(m(va_x)).cpu().numpy())
            if v > best_v:
                best_v = v
                torch.save(m.state_dict(), f"results/{name}.pt")
        print(f"Trained {name:14s} | Best Val AUROC: {best_v:.4f}")


if __name__ == "__main__":
    main()
