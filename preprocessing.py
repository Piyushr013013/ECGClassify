"""Download, clean, and split 15% of PhysioNet PTB-XL (100 Hz) into patient-level folds."""

import ast, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, wfdb

BASE = "https://physionet.org/files/ptb-xl/1.0.3"
CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]


def fetch_sig(rel: str) -> np.ndarray:
    sig = np.nan_to_num(wfdb.rdrecord(f"physionet://ptb-xl/1.0.3/{rel}").p_signal).T
    out = np.zeros((12, 1000), dtype=np.float32)
    out[:, : min(1000, sig.shape[1])] = sig[:, :1000]
    return out


def main(frac: float = 0.15) -> None:
    d, out = Path("data/ptb-xl"), Path("data/processed/ptbxl.npz")
    d.mkdir(parents=True, exist_ok=True); out.parent.mkdir(parents=True, exist_ok=True)
    for f in ("ptbxl_database.csv", "scp_statements.csv"):
        if not (d / f).exists(): urllib.request.urlretrieve(f"{BASE}/{f}", d / f)

    df = pd.read_csv(d / "ptbxl_database.csv", index_col="ecg_id")
    scp = pd.read_csv(d / "scp_statements.csv", index_col=0)
    cmap = scp[scp["diagnostic"] == 1]["diagnostic_class"].to_dict()
    df["lbl"] = df["scp_codes"].apply(lambda s: {cmap[k] for k in ast.literal_eval(s) if k in cmap})
    df = df[df["lbl"].map(len) > 0]

    # Stratified patient-fold sampling
    df = pd.concat([g.sample(frac=frac, random_state=42) for _, g in df.groupby("strat_fold")])
    y = np.array([[int(c in s) for c in CLASSES] for s in df["lbl"]], dtype=np.float32)

    with ThreadPoolExecutor(max_workers=16) as ex:
        X = np.stack(list(ex.map(fetch_sig, df["filename_lr"])))

    tr, va, te = df["strat_fold"].between(1, 8).values, (df["strat_fold"] == 9).values, (df["strat_fold"] == 10).values
    X = (X - X[tr].mean((0, 2), keepdims=True)) / (X[tr].std((0, 2), keepdims=True) + 1e-6)
    np.savez_compressed(out, X_train=X[tr], y_train=y[tr], X_val=X[va], y_val=y[va], X_test=X[te], y_test=y[te])
    print(f"Saved {out} ({frac:.0%}) | Train: {X[tr].shape}, Val: {X[va].shape}, Test: {X[te].shape}")


if __name__ == "__main__":
    main()
