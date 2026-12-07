"""
Model zoo (all PyTorch nn.Module):

  - HybridCNNTransformer   : the proposed model (Section III of the paper)
  - CNNOnly                : ablation / baseline
  - LSTMOnly               : baseline
  - CNNLSTMHybrid          : baseline
  - TransformerOnly        : ablation / baseline

Classical ML baselines (SVM, Random Forest) live in src/baselines_ml.py
since they use scikit-learn, not PyTorch.

Every deep model takes input of shape (batch, num_features) and reshapes
it internally to (batch, 1, num_features) i.e. a length-F sequence of
1-dim "tokens" — this is what lets a 1-D CNN / attention stack operate
over tabular flow-based features the same way the paper describes.
"""
import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=2048):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        return x + self.pe[:, : x.size(1), :]


class CNNFeatureExtractor(nn.Module):
    """Two Conv1D blocks + BN + ReLU + MaxPool + Dropout, as in Section III-B."""

    def __init__(self, in_channels=1, channels=(64, 128), kernel_size=3, dropout=0.3):
        super().__init__()
        c1, c2 = channels
        pad = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, c1, kernel_size=kernel_size, padding=pad),
            nn.BatchNorm1d(c1),
            nn.ReLU(inplace=True),
            nn.Conv1d(c1, c2, kernel_size=kernel_size, padding=pad),
            nn.BatchNorm1d(c2),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(dropout),
        )
        self.out_channels = c2

    def forward(self, x):
        # x: (batch, 1, F) -> (batch, out_channels, F/2)
        return self.block(x)


class HybridCNNTransformer(nn.Module):
    """Proposed model: CNN local feature extractor -> positional encoding
    -> Transformer encoder (global self-attention) -> GAP -> FC -> softmax."""

    def __init__(self, num_features, num_classes, cnn_channels=(64, 128),
                 kernel_size=3, cnn_dropout=0.3, n_layers=4, n_heads=8,
                 ff_dim=256, tr_dropout=0.1, fc_hidden=128, fc_dropout=0.4):
        super().__init__()
        self.cnn = CNNFeatureExtractor(1, cnn_channels, kernel_size, cnn_dropout)
        d_model = cnn_channels[-1]
        self.pos_enc = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=ff_dim,
            dropout=tr_dropout, batch_first=True, activation="relu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, fc_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(fc_dropout),
            nn.Linear(fc_hidden, num_classes),
        )

    def forward(self, x):
        # x: (batch, F)
        x = x.unsqueeze(1)                 # (batch, 1, F)
        x = self.cnn(x)                    # (batch, C, T)
        x = x.permute(0, 2, 1)              # (batch, T, C)  -- sequence of length T, dim C
        x = self.pos_enc(x)
        x = self.transformer(x)             # (batch, T, C)
        x = x.mean(dim=1)                   # global average pooling over T
        return self.classifier(x)           # (batch, num_classes) logits


class CNNOnly(nn.Module):
    """Ablation: CNN branch only (no Transformer)."""

    def __init__(self, num_features, num_classes, cnn_channels=(64, 128),
                 kernel_size=3, cnn_dropout=0.3, fc_hidden=128, fc_dropout=0.4):
        super().__init__()
        self.cnn = CNNFeatureExtractor(1, cnn_channels, kernel_size, cnn_dropout)
        d_model = cnn_channels[-1]
        self.classifier = nn.Sequential(
            nn.Linear(d_model, fc_hidden), nn.ReLU(inplace=True),
            nn.Dropout(fc_dropout), nn.Linear(fc_hidden, num_classes),
        )

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.cnn(x)
        x = x.mean(dim=2)
        return self.classifier(x)


class LSTMOnly(nn.Module):
    def __init__(self, num_features, num_classes, hidden_size=128, num_layers=2,
                 dropout=0.3, fc_dropout=0.4):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_size, num_layers=num_layers,
                             batch_first=True, dropout=dropout, bidirectional=False)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 128), nn.ReLU(inplace=True),
            nn.Dropout(fc_dropout), nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = x.unsqueeze(-1)             # (batch, F, 1) -- treat each feature as a timestep
        out, (h_n, _) = self.lstm(x)
        last = h_n[-1]                   # (batch, hidden_size)
        return self.classifier(last)


class CNNLSTMHybrid(nn.Module):
    """Baseline: CNN local extractor followed by an LSTM (instead of a Transformer)."""

    def __init__(self, num_features, num_classes, cnn_channels=(64, 128), kernel_size=3,
                 cnn_dropout=0.3, lstm_hidden=128, fc_dropout=0.4):
        super().__init__()
        self.cnn = CNNFeatureExtractor(1, cnn_channels, kernel_size, cnn_dropout)
        d_model = cnn_channels[-1]
        self.lstm = nn.LSTM(input_size=d_model, hidden_size=lstm_hidden,
                             num_layers=1, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden, 128), nn.ReLU(inplace=True),
            nn.Dropout(fc_dropout), nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.cnn(x)
        x = x.permute(0, 2, 1)           # (batch, T, C)
        out, (h_n, _) = self.lstm(x)
        return self.classifier(h_n[-1])


class TransformerOnly(nn.Module):
    """Baseline: Transformer encoder applied directly to raw (projected) features,
    no CNN front-end."""

    def __init__(self, num_features, num_classes, d_model=128, n_layers=4, n_heads=8,
                 ff_dim=256, tr_dropout=0.1, fc_dropout=0.4):
        super().__init__()
        self.input_proj = nn.Linear(1, d_model)
        self.pos_enc = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=ff_dim,
            dropout=tr_dropout, batch_first=True, activation="relu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 128), nn.ReLU(inplace=True),
            nn.Dropout(fc_dropout), nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = x.unsqueeze(-1)              # (batch, F, 1)
        x = self.input_proj(x)           # (batch, F, d_model)
        x = self.pos_enc(x)
        x = self.transformer(x)
        x = x.mean(dim=1)
        return self.classifier(x)


def build_model(name, num_features, num_classes, cfg=None):
    """Factory used by train.py / ablation.py. `name` in:
    {'hybrid', 'cnn_only', 'lstm_only', 'cnn_lstm', 'transformer_only'}"""
    from src import config as C
    cfg = cfg or {}
    if name == "hybrid":
        return HybridCNNTransformer(
            num_features, num_classes,
            cnn_channels=cfg.get("cnn_channels", C.CNN_CHANNELS),
            kernel_size=cfg.get("kernel_size", C.CNN_KERNEL_SIZE),
            cnn_dropout=cfg.get("cnn_dropout", C.CNN_DROPOUT),
            n_layers=cfg.get("n_layers", C.TRANSFORMER_LAYERS),
            n_heads=cfg.get("n_heads", C.TRANSFORMER_HEADS),
            ff_dim=cfg.get("ff_dim", C.TRANSFORMER_FF_DIM),
            tr_dropout=cfg.get("tr_dropout", C.TRANSFORMER_DROPOUT),
            fc_hidden=cfg.get("fc_hidden", C.FC_HIDDEN),
            fc_dropout=cfg.get("fc_dropout", C.FC_DROPOUT),
        )
    elif name == "cnn_only":
        return CNNOnly(num_features, num_classes)
    elif name == "lstm_only":
        return LSTMOnly(num_features, num_classes)
    elif name == "cnn_lstm":
        return CNNLSTMHybrid(num_features, num_classes)
    elif name == "transformer_only":
        return TransformerOnly(num_features, num_classes)
    else:
        raise ValueError(f"Unknown model '{name}'")
