# ECGClassify

Minimal PyTorch benchmark for **12-lead ECG multi-label classification** on the open-source **PhysioNet PTB-XL** dataset, structured in the same clean layout as `PathoClassify`.

## Project Structure

```text
ECGClassify/
├── preprocessing.py   # Download, clean, and patient-level split PTB-XL (15% default)
├── model.py           # SimpleCNN1D, ResNet1D, CNNBiGRU, CNNTransformer
├── train.py           # Train all 4 models with class-weighted BCEWithLogitsLoss
├── evaluate.py        # Held-out test fold (fold 10) AUROC & PR-AUC benchmark
├── requirements.txt
└── README.md
```

## Benchmark Results (15% of PTB-XL: 2,562 train / 322 val / 324 test, 20 epochs, CUDA)

| Model | Val AUROC | Test AUROC | Test PR-AUC | NORM | MI | STTC | CD | HYP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **ResNet1D** | 0.9166 | **0.8997** | **0.7669** | 0.9130 | 0.8452 | 0.9412 | 0.9072 | 0.8922 |
| **CNNTransformer** | 0.9081 | **0.8822** | 0.7400 | 0.8931 | 0.8284 | 0.9355 | 0.8800 | 0.8739 |
| **CNNBiGRU** | **0.9187** | 0.8766 | 0.7300 | 0.8967 | 0.8152 | 0.9348 | 0.8980 | 0.8382 |
| **SimpleCNN1D** | 0.8956 | 0.8761 | 0.7108 | 0.8802 | 0.8252 | 0.9270 | 0.8819 | 0.8661 |

## Running the Project

```bash
pip install -r requirements.txt
python preprocessing.py
python train.py
python evaluate.py
```

*Set `frac=1.0` in `preprocessing.py` to train on 100% of PTB-XL (~21,800 ECGs).*
