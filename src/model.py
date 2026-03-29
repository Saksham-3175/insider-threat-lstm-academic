"""
Dual-input LSTM model for insider threat detection (PyTorch).

Architecture:
  Sequence branch: Embedding → LSTM(128) → LSTM(64, last hidden only)
  Feature branch:  (batch, 6) float passthrough
  Classifier:      Concat(64+6) → Linear(32) → ReLU → Dropout → Linear(1) → Sigmoid
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset


class InsiderThreatLSTM(nn.Module):
    def __init__(
        self,
        vocab_size: int = 16,
        embed_dim: int = 32,
        lstm1_hidden: int = 128,
        lstm2_hidden: int = 64,
        num_features: int = 6,
        dropout: float = 0.3,
    ):
        super().__init__()

        # Sequence branch
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm1 = nn.LSTM(
            input_size=embed_dim,
            hidden_size=lstm1_hidden,
            batch_first=True,
            dropout=dropout,
            num_layers=1,
        )
        self.lstm2 = nn.LSTM(
            input_size=lstm1_hidden,
            hidden_size=lstm2_hidden,
            batch_first=True,
            dropout=dropout,
            num_layers=1,
        )

        # Classifier (takes concatenated LSTM output + numerical features)
        self.classifier = nn.Sequential(
            nn.Linear(lstm2_hidden + num_features, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, seq_input: torch.Tensor, feat_input: torch.Tensor) -> torch.Tensor:
        """
        Args:
            seq_input:  (batch, 200) long — token indices
            feat_input: (batch, 6)   float — numerical features
        Returns:
            (batch,) float — threat probability
        """
        # Embedding: (batch, 200) → (batch, 200, 32)
        x = self.embedding(seq_input)

        # LSTM1: all hidden states → (batch, 200, 128)
        x, _ = self.lstm1(x)

        # LSTM2: last hidden state only → (batch, 64)
        x, _ = self.lstm2(x)
        x = x[:, -1, :]

        # Concatenate with features → (batch, 70)
        x = torch.cat([x, feat_input], dim=1)

        # Classifier → (batch, 1) → squeeze to (batch,)
        x = self.classifier(x).squeeze(-1)
        return x


class ThreatDataset(Dataset):
    """PyTorch Dataset wrapping numpy arrays from the pipeline."""

    def __init__(self, seq_array: np.ndarray, feat_array: np.ndarray, label_array: np.ndarray):
        self.sequences = torch.from_numpy(seq_array).long()
        self.features = torch.from_numpy(feat_array).float()
        self.labels = torch.from_numpy(label_array).float()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple:
        return self.sequences[idx], self.features[idx], self.labels[idx]


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    model = InsiderThreatLSTM()
    total = count_parameters(model)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"InsiderThreatLSTM")
    print(f"  Total params:     {total:,}")
    print(f"  Trainable params: {trainable:,}")
    print()

    # Layer-by-layer breakdown
    for name, param in model.named_parameters():
        print(f"  {name:40s} {str(list(param.shape)):20s} {param.numel():>8,}")

    # Smoke test with dummy data
    print("\nSmoke test:")
    seq = torch.randint(0, 16, (4, 200))
    feat = torch.randn(4, 6)
    with torch.no_grad():
        out = model(seq, feat)
    print(f"  Input:  seq={list(seq.shape)}, feat={list(feat.shape)}")
    print(f"  Output: {list(out.shape)}, values={out.tolist()}")
