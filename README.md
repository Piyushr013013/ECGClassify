# ECGClassify

Minimal PyTorch benchmark for **12-lead ECG multi-label classification** on the open-source **PhysioNet PTB-XL** dataset.

## What It Does
- Downloads and cleans PTB-XL metadata (`ptbxl_database.csv`, `scp_statements.csv`) with `pandas`
- Maps `scp_codes` to 5 diagnostic superclasses (`NORM`, `MI`, `STTC`, `CD`, `HYP`)
- Enforces leakage-free **patient-level** splits (`strat_fold` 1–8 train, 9 val, 10 test) and train-only `NumPy` standardization
- Benchmarks 4 PyTorch architectures on the same split: `SimpleCNN1D`, `ResNet1D`, `CNNBiGRU`, and `CNNTransformer`

## Benchmark Results (250-record subset, 15 epochs, CUDA)

| Model | Val Macro AUROC | Test Macro AUROC |
|---|---:|---:|
| **ResNet1D** | **0.8776** | **0.8109** |
| **CNNTransformer** | 0.8639 | 0.7427 |
| **CNNBiGRU** | 0.8380 | 0.7159 |
| **SimpleCNN1D** | 0.8208 | 0.6971 |

*Set `limit=0` in `load_data()` to train on all ~21,800 PTB-XL ECGs.*

## Run

```bash
pip install -r requirements.txt
python ecg_benchmark.py
```
