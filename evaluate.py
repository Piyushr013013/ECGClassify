"""Evaluate all 4 saved ECG models + their Ensemble on the 5% held-out test set."""

import numpy as np, pandas as pd, torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from model import MODELS

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]


def score_row(name: str, y: np.ndarray, p: np.ndarray) -> dict:
    aucs = {c: roc_auc_score(y[:, i], p[:, i]) for i, c in enumerate(CLASSES)}
    prauc = float(np.mean([average_precision_score(y[:, i], p[:, i]) for i in range(5)]))
    acc = float(((p >= 0.5) == y).mean())
    f1 = float(f1_score(y, p >= 0.5, average="macro"))
    return {"Model": name, "Test_AUROC": float(np.mean(list(aucs.values()))), "Test_PRAUC": prauc, "Label_Acc": acc, "Macro_F1": f1, **aucs}


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = dict(np.load("data/processed/ptbxl.npz"))
    te_x, y = torch.from_numpy(d["X_test"]).to(dev), d["y_test"]

    probs, rows = [], []
    for name, fn in MODELS.items():
        m = fn().to(dev)
        m.load_state_dict(torch.load(f"results/{name}.pt", map_location=dev, weights_only=True))
        m.eval()
        with torch.no_grad():
            p = torch.sigmoid(m(te_x)).cpu().numpy()
        probs.append(p)
        rows.append(score_row(name, y, p))

    rows.append(score_row("Ensemble (All 4)", y, np.mean(probs, axis=0)))
    df = pd.DataFrame(rows).sort_values("Test_AUROC", ascending=False)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
