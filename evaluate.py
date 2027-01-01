from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve

from model import MODELS

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]


def score_predictions(name: str, y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    per_class_auc = {
        cls: roc_auc_score(y_true[:, i], y_prob[:, i])
        for i, cls in enumerate(CLASSES)
    }
    macro_prauc = float(
        np.mean([average_precision_score(y_true[:, i], y_prob[:, i]) for i in range(5)])
    )
    label_acc = float(((y_prob >= 0.5) == y_true).mean())
    macro_f1 = float(f1_score(y_true, y_prob >= 0.5, average="macro"))

    return {
        "Model": name,
        "Test_AUROC": float(np.mean(list(per_class_auc.values()))),
        "Test_PRAUC": macro_prauc,
        "Label_Acc": label_acc,
        "Macro_F1": macro_f1,
        **per_class_auc,
    }


def save_roc_plot(y_true: np.ndarray, y_prob: np.ndarray, out_path: Path) -> None:
    plt.figure(figsize=(7, 5))
    for i, cls in enumerate(CLASSES):
        fpr, tpr, _ = roc_curve(y_true[:, i], y_prob[:, i])
        auc = roc_auc_score(y_true[:, i], y_prob[:, i])
        plt.plot(fpr, tpr, linewidth=2, label=f"{cls} (AUROC = {auc:.3f})")

    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("PTB-XL Test Set ROC Curves (Ensemble)")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_comparison_plot(df: pd.DataFrame, out_path: Path) -> None:
    x = np.arange(len(df))
    width = 0.35

    plt.figure(figsize=(8, 4.5))
    plt.bar(x - width / 2, df["Test_AUROC"], width, label="Test AUROC")
    plt.bar(x + width / 2, df["Test_PRAUC"], width, label="Test PR-AUC")
    plt.xticks(x, df["Model"], rotation=15)
    plt.ylim(0.6, 1.0)
    plt.ylabel("Score")
    plt.title("Model Comparison on Held-Out PTB-XL Test Set")
    plt.legend()
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = dict(np.load("data/processed/ptbxl.npz"))
    X_test = torch.from_numpy(data["X_test"]).to(device)
    y_test = data["y_test"]

    all_probs = []
    rows = []
    for name, model_cls in MODELS.items():
        model = model_cls().to(device)
        weights = torch.load(f"results/{name}.pt", map_location=device, weights_only=True)
        model.load_state_dict(weights)
        model.eval()

        with torch.no_grad():
            probs = torch.sigmoid(model(X_test)).cpu().numpy()

        all_probs.append(probs)
        rows.append(score_predictions(name, y_test, probs))

    ensemble_probs = np.mean(all_probs, axis=0)
    rows.append(score_predictions("Ensemble (All 4)", y_test, ensemble_probs))

    results_df = pd.DataFrame(rows).sort_values("Test_AUROC", ascending=False)
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    out_dir = Path("results")
    save_roc_plot(y_test, ensemble_probs, out_dir / "roc_curves.png")
    save_comparison_plot(results_df, out_dir / "model_comparison.png")
    print("\nSaved plots to results/roc_curves.png and results/model_comparison.png")


if __name__ == "__main__":
    main()
