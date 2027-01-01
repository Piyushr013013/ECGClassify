from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve

from model import MODELS


# Configuration
DATA_PATH = Path("data/processed/ptbxl.npz")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Load test data
data = np.load(DATA_PATH)
X_test = torch.from_numpy(data["X_test"]).to(device)
y_test = data["y_test"]


# Evaluate each model
all_probs = []
rows = []

for name, model_cls in MODELS.items():
    model = model_cls().to(device)
    weights = torch.load(RESULTS_DIR / f"{name}.pt", map_location=device, weights_only=True)
    model.load_state_dict(weights)
    model.eval()

    with torch.no_grad():
        probs = torch.sigmoid(model(X_test)).cpu().numpy()

    all_probs.append(probs)

    preds = probs >= 0.5
    label_acc = (preds == y_test).mean()
    macro_f1 = f1_score(y_test, preds, average="macro")

    aucs = []
    praucs = []
    row = {"Model": name}

    for i, cls in enumerate(CLASSES):
        auc = roc_auc_score(y_test[:, i], probs[:, i])
        prauc = average_precision_score(y_test[:, i], probs[:, i])
        aucs.append(auc)
        praucs.append(prauc)
        row[cls] = auc

    row["Test_AUROC"] = np.mean(aucs)
    row["Test_PRAUC"] = np.mean(praucs)
    row["Label_Acc"] = label_acc
    row["Macro_F1"] = macro_f1
    rows.append(row)


# Evaluate ensemble (average of all 4 models)
ensemble_probs = np.mean(all_probs, axis=0)
ensemble_preds = ensemble_probs >= 0.5

aucs = []
praucs = []
ensemble_row = {"Model": "Ensemble (All 4)"}

for i, cls in enumerate(CLASSES):
    auc = roc_auc_score(y_test[:, i], ensemble_probs[:, i])
    prauc = average_precision_score(y_test[:, i], ensemble_probs[:, i])
    aucs.append(auc)
    praucs.append(prauc)
    ensemble_row[cls] = auc

ensemble_row["Test_AUROC"] = np.mean(aucs)
ensemble_row["Test_PRAUC"] = np.mean(praucs)
ensemble_row["Label_Acc"] = (ensemble_preds == y_test).mean()
ensemble_row["Macro_F1"] = f1_score(y_test, ensemble_preds, average="macro")
rows.append(ensemble_row)


# Print results table
cols = ["Model", "Test_AUROC", "Test_PRAUC", "Label_Acc", "Macro_F1"] + CLASSES
results_df = pd.DataFrame(rows)[cols].sort_values("Test_AUROC", ascending=False)
print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


# Plot ROC curves for the ensemble
plt.figure(figsize=(7, 5))
for i, cls in enumerate(CLASSES):
    fpr, tpr, _ = roc_curve(y_test[:, i], ensemble_probs[:, i])
    auc = roc_auc_score(y_test[:, i], ensemble_probs[:, i])
    plt.plot(fpr, tpr, linewidth=2, label=f"{cls} (AUROC = {auc:.3f})")

plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("PTB-XL Test Set ROC Curves (Ensemble)")
plt.legend(loc="lower right")
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "roc_curves.png", dpi=150)
plt.close()


# Plot model comparison bar chart
x = np.arange(len(results_df))
width = 0.35

plt.figure(figsize=(8, 4.5))
plt.bar(x - width / 2, results_df["Test_AUROC"], width, label="Test AUROC")
plt.bar(x + width / 2, results_df["Test_PRAUC"], width, label="Test PR-AUC")
plt.xticks(x, results_df["Model"], rotation=15)
plt.ylim(0.6, 1.0)
plt.ylabel("Score")
plt.title("Model Comparison on Held-Out PTB-XL Test Set")
plt.legend()
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "model_comparison.png", dpi=150)
plt.close()

print("\nSaved plots to results/roc_curves.png and results/model_comparison.png")
