# ECGClassify
### Deep Learning for 12-Lead ECG Multi-Label Classification

## Overview

ECGClassify is a deep learning project that uses PyTorch 1D neural networks (including 1D CNN, 1D ResNet, CNN-BiGRU, and CNN-Transformer) to classify 12-lead electrocardiograms (ECGs) into five diagnostic superclasses.

The project uses the open-source **PTB-XL** dataset from PhysioNet and explores clinical metadata cleaning, patient-level data splitting, 12-lead waveform preprocessing, multi-architecture benchmarking, and multi-label classification evaluation.

## Dataset

**Dataset:** PTB-XL v1.0.3 (PhysioNet)

- Full dataset: 21,799 clinical 12-lead ECGs from 18,869 patients
- Benchmark split (15% stratified subset — 85% train / 10% val / 5% test):
  - Training ECGs: 2,724
  - Validation ECGs: 322
  - Test ECGs (5%): 162
- Signal dimensions: 12 leads × 1,000 samples (10 seconds at 100 Hz)
- Number of classes: 5 (multi-label)

### Classification Categories

1. `NORM` — Normal ECG
2. `MI` — Myocardial Infarction
3. `STTC` — ST/T Change
4. `CD` — Conduction Disturbance
5. `HYP` — Hypertrophy

## Methodology

### 1. Data Preprocessing

- Download `ptbxl_database.csv` and `scp_statements.csv` from PhysioNet.
- Parse stringified `scp_codes` dictionaries and map diagnostic codes to the 5 superclasses using `pandas`.
- Filter out records with no diagnostic superclass and enforce patient-level splits using PTB-XL's official `strat_fold` (folds 1–8 train, 9 validation, 10 test) to prevent patient leakage.
- Load 100 Hz 12-lead waveforms via `wfdb`, sanitize NaN/Inf values, and standardize per lead using training-set-only mean and standard deviation in `NumPy`.
- Save processed datasets to `data/processed/ptbxl.npz`.

### 2. Model Architectures

Four compact PyTorch architectures are benchmarked on the exact same split:

- **SimpleCNN1D:** 2-layer 1D CNN (`12 → 32 → 64`) with BatchNorm, ReLU, MaxPool, AdaptiveAvgPool, and linear head.
- **ResNet1D:** 1D Residual Network (`12 → 32 → 64 → 128`) with skip connections and AdaptiveAvgPool.
- **CNNBiGRU:** 2-layer 1D CNN feature extractor followed by a Bidirectional GRU (`hidden_size=64`) and temporal mean pooling.
- **CNNTransformer:** 1D CNN stem (`12 → 64`) + learnable positional embeddings + 2-layer `TransformerEncoder` (`nhead=4`) and temporal mean pooling.

### 3. Training

- Loss function: Class-weighted `BCEWithLogitsLoss` (`pos_weight` computed from training class frequencies)
- Optimizer: AdamW (`lr=0.001`, `weight_decay=1e-4`)
- Batch size: 64
- Training epochs: 20
- Model selection: Best validation macro AUROC

### 4. Evaluation

Model performance is evaluated on the held-out test fold (fold 10) using:

- Macro AUROC
- Macro PR-AUC
- Per-class AUROC (`NORM`, `MI`, `STTC`, `CD`, `HYP`)

## Results

Evaluated on the 5% held-out test set (2,724 train / 322 val / 162 test, 20 epochs, Dropout 0.3 + Cosine LR, CUDA):

| Model | Val AUROC | Test AUROC | Test PR-AUC | Label Acc | Macro F1 | NORM | MI | STTC | CD | HYP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ResNet1D** | **0.9239** | **0.9069** | **0.8164** | 82.4% | 0.6946 | 0.9091 | 0.8701 | 0.9534 | 0.8935 | 0.9084 |
| **Ensemble (All 4)** | — | **0.9051** | **0.8074** | **84.1%** | **0.7055** | 0.9009 | 0.8641 | **0.9671** | 0.8903 | 0.9029 |
| **CNNTransformer** | 0.9153 | 0.8851 | 0.7703 | 81.9% | 0.6767 | 0.8842 | 0.8523 | 0.9541 | 0.8539 | 0.8812 |
| **CNNBiGRU** | 0.9138 | 0.8746 | 0.7512 | 83.2% | 0.6960 | 0.8853 | 0.8191 | 0.9517 | 0.8518 | 0.8653 |
| **SimpleCNN1D** | 0.8936 | 0.8647 | 0.7009 | 80.9% | 0.6532 | 0.8552 | 0.8234 | 0.9216 | 0.8760 | 0.8475 |

### Plots

![PTB-XL Test Set ROC Curves](results/roc_curves.png)

![Model Comparison](results/model_comparison.png)

## Project Structure

```text
ECGClassify/
├── README.md
├── requirements.txt
├── .gitignore
├── preprocessing.py
├── model.py
├── train.py
├── evaluate.py
└── results/
    ├── SimpleCNN1D.pt
    ├── ResNet1D.pt
    ├── CNNBiGRU.pt
    └── CNNTransformer.pt
```

## Installation

Clone the repository:

```bash
git clone https://github.com/Piyushr013013/ECGClassify.git
cd ECGClassify
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Project

Run the scripts in the following order:

```bash
python preprocessing.py
python train.py
python evaluate.py
```

The PTB-XL metadata and 100 Hz ECG waveforms are downloaded automatically during preprocessing. Set `frac=1.0` in `preprocessing.py` to run on 100% of PTB-XL (~21,800 ECGs).

## Limitations

- Uses 100 Hz downsampled waveforms (rather than 500 Hz) for faster local training.
- The default benchmark uses a 15% stratified subset for quick iteration; training on 100% of PTB-XL further improves generalization.
- This is an educational research project and is not intended for clinical diagnosis.

## Technologies

- Python
- NumPy
- pandas
- scikit-learn
- PyTorch
- WFDB (PhysioNet)

## Acknowledgments

PTB-XL is hosted on PhysioNet: https://physionet.org/content/ptb-xl/1.0.3/

Please refer to the official PTB-XL publication (Wagner et al., *Scientific Data*, 2020) when citing the dataset.
