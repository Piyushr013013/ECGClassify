"""Evaluate all saved ECG models on the held-out PTB-XL test fold (fold 10)."""

import numpy as np, pandas as pd, torch
from sklearn.metrics import average_precision_score, roc_auc_score
from model import MODELS

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = dict(np.load("data/processed/ptbxl.npz"))
    te_x, y = torch.from_numpy(d["X_test"]).to(dev), d["y_test"]

    rows = []
    for name, fn in MODELS.items():
        m = fn().to(dev)
        m.load_state_dict(torch.load(f"results/{name}.pt", map_location=dev, weights_only=True))
        m.eval()
        with torch.no_grad():
            p = torch.sigmoid(m(te_x)).cpu().numpy()
        aucs = {c: roc_auc_score(y[:, i], p[:, i]) for i, c in enumerate(CLASSES)}
        prauc = float(np.mean([average_precision_score(y[:, i], p[:, i]) for i in range(5)]))
        rows.append({"Model": name, "Test_AUROC": float(np.mean(list(aucs.values()))), "Test_PRAUC": prauc, **aucs})

    df = pd.DataFrame(rows).sort_values("Test_AUROC", ascending=False)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
