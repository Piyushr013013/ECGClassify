"""Compact PyTorch ECG architectures with Dropout: SimpleCNN1D, ResNet1D, CNNBiGRU, CNNTransformer."""

import torch, torch.nn as nn


class ResBlock(nn.Module):
    def __init__(self, a: int, b: int):
        super().__init__()
        self.f = nn.Sequential(nn.Conv1d(a, b, 7, 2, 3), nn.BatchNorm1d(b), nn.ReLU(), nn.Conv1d(b, b, 7, 1, 3), nn.BatchNorm1d(b))
        self.s = nn.Sequential(nn.Conv1d(a, b, 1, 2), nn.BatchNorm1d(b))
    def forward(self, x): return torch.relu(self.f(x) + self.s(x))


class CNNBiGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Sequential(nn.Conv1d(12, 32, 7, 2, 3), nn.ReLU(), nn.MaxPool1d(2), nn.Conv1d(32, 64, 5, 2, 2), nn.ReLU(), nn.MaxPool1d(2))
        self.g = nn.GRU(64, 64, batch_first=True, bidirectional=True)
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, 5))
    def forward(self, x): return self.fc(self.g(self.c(x).transpose(1, 2))[0].mean(1))


class CNNTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Sequential(nn.Conv1d(12, 64, 15, 4, 7), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(4))
        self.pos = nn.Parameter(torch.randn(1, 62, 64) * 0.02)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(64, 4, 128, dropout=0.2, batch_first=True), num_layers=2)
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(64, 5))
    def forward(self, x):
        h = self.c(x).transpose(1, 2)
        return self.fc(self.enc(h + self.pos[:, : h.size(1)]).mean(1))


MODELS = {
    "SimpleCNN1D": lambda: nn.Sequential(
        nn.Conv1d(12, 32, 7, padding=3), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(4),
        nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(4),
        nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, 5)),
    "ResNet1D": lambda: nn.Sequential(
        nn.Conv1d(12, 32, 15, 2, 7), nn.BatchNorm1d(32), nn.ReLU(),
        ResBlock(32, 64), ResBlock(64, 128), nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 5)),
    "CNNBiGRU": CNNBiGRU,
    "CNNTransformer": CNNTransformer,
}
