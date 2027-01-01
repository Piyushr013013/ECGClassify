import ast
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

BASE_URL = "https://physionet.org/files/ptb-xl/1.0.3"
CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]


def fetch_signal(rel_path: str) -> np.ndarray:
    record = wfdb.rdrecord(f"physionet://ptb-xl/1.0.3/{rel_path}")
    signal = np.nan_to_num(record.p_signal).T
    output = np.zeros((12, 1000), dtype=np.float32)
    length = min(1000, signal.shape[1])
    output[:, :length] = signal[:, :length]
    return output


def main(sample_frac: float = 0.15) -> None:
    data_dir = Path("data/ptb-xl")
    out_path = Path("data/processed/ptbxl.npz")
    data_dir.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for filename in ("ptbxl_database.csv", "scp_statements.csv"):
        dest = data_dir / filename
        if not dest.exists():
            urllib.request.urlretrieve(f"{BASE_URL}/{filename}", dest)

    df = pd.read_csv(data_dir / "ptbxl_database.csv", index_col="ecg_id")
    scp = pd.read_csv(data_dir / "scp_statements.csv", index_col=0)
    code_to_class = scp[scp["diagnostic"] == 1]["diagnostic_class"].to_dict()

    df["superclass"] = df["scp_codes"].apply(
        lambda text: {code_to_class[k] for k in ast.literal_eval(text) if k in code_to_class}
    )
    df = df[df["superclass"].map(len) > 0]

    # Stratified sampling across patient folds
    sampled_folds = [
        group.sample(frac=sample_frac, random_state=42)
        for _, group in df.groupby("strat_fold")
    ]
    df = pd.concat(sampled_folds)

    y = np.array(
        [[int(cls in labels) for cls in CLASSES] for labels in df["superclass"]],
        dtype=np.float32,
    )

    with ThreadPoolExecutor(max_workers=16) as executor:
        X = np.stack(list(executor.map(fetch_signal, df["filename_lr"])))

    # 85% train / 10% val / 5% test (split fold 10 in half)
    fold_10_idx = np.where(df["strat_fold"].values == 10)[0]
    half = len(fold_10_idx) // 2

    train_mask = df["strat_fold"].between(1, 8).values
    train_mask[fold_10_idx[:half]] = True
    val_mask = df["strat_fold"].values == 9
    test_mask = np.zeros(len(df), dtype=bool)
    test_mask[fold_10_idx[half:]] = True

    # Standardize each lead using training-set statistics only
    mean = X[train_mask].mean(axis=(0, 2), keepdims=True)
    std = X[train_mask].std(axis=(0, 2), keepdims=True) + 1e-6
    X = (X - mean) / std

    np.savez_compressed(
        out_path,
        X_train=X[train_mask],
        y_train=y[train_mask],
        X_val=X[val_mask],
        y_val=y[val_mask],
        X_test=X[test_mask],
        y_test=y[test_mask],
    )
    print(
        f"Saved {out_path} ({sample_frac:.0%}) | "
        f"Train: {X[train_mask].shape}, Val: {X[val_mask].shape}, Test: {X[test_mask].shape}"
    )


if __name__ == "__main__":
    main()
