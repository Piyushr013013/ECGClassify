import ast, urllib.request
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, wfdb
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
BASE = "https://physionet.org/files/ptb-xl/1.0.3"


def load_data(cache=Path("data/processed/ptbxl.npz"), limit=250):
    if cache.exists():
        return dict(np.load(cache))
    d = Path("data/ptb-xl"); d.mkdir(parents=True, exist_ok=True); cache.parent.mkdir(parents=True, exist_ok=True)
    for f in ("ptbxl_database.csv", "scp_statements.csv"):
        if not (d / f).exists(): urllib.request.urlretrieve(f"{BASE}/{f}", d / f)

    df = pd.read_csv(d / "ptbxl_database.csv", index_col="ecg_id")
    scp = pd.read_csv(d / "scp_statements.csv", index_col=0)
    cmap = scp[scp["diagnostic"] == 1]["diagnostic_class"].to_dict()
    df["lbl"] = df["scp_codes"].apply(lambda s: {cmap[k] for k in ast.literal_eval(s) if k in cmap})
    df = df[df["lbl"].map(len) > 0]
    if limit:
        df = pd.concat([g.sample(max(1, int(limit * len(g) / len(df))), random_state=42) for _, g in df.groupby("strat_fold")])

    y = np.array([[int(c in s) for c in CLASSES] for s in df["lbl"]], dtype=np.float32)
    X = np.zeros((len(df), 12, 1000), dtype=np.float32)
    for i, rel in enumerate(df["filename_lr"]):
        sig = np.nan_to_num(wfdb.rdrecord(f"physionet://ptb-xl/1.0.3/{rel}").p_signal).T
        X[i, :, :min(1000, sig.shape[1])] = sig[:, :1000]

    tr, va, te = df["strat_fold"].between(1, 8).values, (df["strat_fold"] == 9).values, (df["strat_fold"] == 10).values
    X = (X - X[tr].mean((0, 2), keepdims=True)) / (X[tr].std((0, 2), keepdims=True) + 1e-6)
    data = dict(X_train=X[tr], y_train=y[tr], X_val=X[va], y_val=y[va], X_test=X[te], y_test=y[te])
    np.savez_compressed(cache, **data)
    return data


class ResBlock(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.f = nn.Sequential(nn.Conv1d(a, b, 7, 2, 3, bias=False), nn.BatchNorm1d(b), nn.ReLU(), nn.Conv1d(b, b, 7, 1, 3, bias=False), nn.BatchNorm1d(b))
        self.s = nn.Sequential(nn.Conv1d(a, b, 1, 2, bias=False), nn.BatchNorm1d(b))
    def forward(self, x): return torch.relu(self.f(x) + self.s(x))


class CNNBiGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Sequential(nn.Conv1d(12, 32, 7, 2, 3), nn.ReLU(), nn.MaxPool1d(2), nn.Conv1d(32, 64, 5, 2, 2), nn.ReLU(), nn.MaxPool1d(2))
        self.g = nn.GRU(64, 64, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(128, 5)
    def forward(self, x): return self.fc(self.g(self.c(x).transpose(1, 2))[0].mean(1))


class CNNTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Sequential(nn.Conv1d(12, 64, 15, 4, 7), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(4))
        self.pos = nn.Parameter(torch.randn(1, 62, 64) * 0.02)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(64, 4, 128, dropout=0.2, batch_first=True), num_layers=2)
        self.fc = nn.Linear(64, 5)
    def forward(self, x):
        h = self.c(x).transpose(1, 2)
        return self.fc(self.enc(h + self.pos[:, :h.size(1)]).mean(1))


MODELS = {
    "SimpleCNN1D": lambda: nn.Sequential(
        nn.Conv1d(12, 32, 7, padding=3), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(4),
        nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(4),
        nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(64, 5)),
    "ResNet1D": lambda: nn.Sequential(
        nn.Conv1d(12, 32, 15, 2, 7, bias=False), nn.BatchNorm1d(32), nn.ReLU(),
        ResBlock(32, 64), ResBlock(64, 128), nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(128, 5)),
    "CNNBiGRU": CNNBiGRU,
    "CNNTransformer": CNNTransformer,
}


def auc(y, p): return float(np.mean([roc_auc_score(y[:, i], p[:, i]) for i in range(5) if len(np.unique(y[:, i])) == 2]))


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = load_data()
    tr = DataLoader(TensorDataset(torch.from_numpy(d["X_train"]), torch.from_numpy(d["y_train"])), 32, shuffle=True)
    va_x, te_x = torch.from_numpy(d["X_val"]).to(dev), torch.from_numpy(d["X_test"]).to(dev)
    pw = torch.tensor((len(d["y_train"]) - d["y_train"].sum(0)) / np.maximum(d["y_train"].sum(0), 1), device=dev)

    for name, fn in MODELS.items():
        torch.manual_seed(42)
        m = fn().to(dev)
        opt, loss_fn = torch.optim.AdamW(m.parameters(), 1e-3), nn.BCEWithLogitsLoss(pos_weight=pw)
        best_v, best_t = 0.0, 0.0
        for _ in range(15):
            m.train()
            for xb, yb in tr:
                opt.zero_grad(); loss_fn(m(xb.to(dev)), yb.to(dev)).backward(); opt.step()
            m.eval()
            with torch.no_grad():
                v = auc(d["y_val"], torch.sigmoid(m(va_x)).cpu().numpy())
                if v > best_v:
                    best_v, best_t = v, auc(d["y_test"], torch.sigmoid(m(te_x)).cpu().numpy())
        print(f"{name:12s} | Val AUROC: {best_v:.4f} | Test AUROC: {best_t:.4f}")


if __name__ == "__main__":
    main()
