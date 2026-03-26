import torch
import torch.nn as nn


class TemporalAttention(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        feat_dim = hidden_dim * 2
        self.score = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, h):
        # h: (B, T, 2H)
        a = self.score(h).squeeze(-1)
        a = torch.softmax(a, dim=1)
        ctx = torch.sum(h * a.unsqueeze(-1), dim=1)
        return ctx, a


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dropout: float):
        super().__init__()
        pad = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, padding=pad, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
            nn.Dropout1d(dropout),
        )

    def forward(self, x):
        return self.block(x)


class CNN_BiLSTM_Attn(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        feat_dim = cfg.num_kp * cfg.in_ch
        cnn_ch = int(cfg.cnn_ch)
        lstm_h = int(cfg.lstm_h)
        head_hidden = int(getattr(cfg, 'head_hidden', 64))
        dropout = float(cfg.dropout)
        input_dropout = float(getattr(cfg, 'input_dropout', 0.1))
        attn_dropout = float(getattr(cfg, 'attn_dropout', 0.1))
        lstm_layers = int(getattr(cfg, 'lstm_layers', 1))

        self.input_dropout = nn.Dropout1d(input_dropout)
        self.in_proj = nn.Sequential(
            nn.Conv1d(feat_dim, cnn_ch, kernel_size=1, bias=False),
            nn.BatchNorm1d(cnn_ch),
        )

        self.cnn1 = ConvBlock(feat_dim, cnn_ch, kernel_size=5, dropout=dropout * 0.40)
        self.cnn2 = ConvBlock(cnn_ch, cnn_ch, kernel_size=3, dropout=dropout * 0.40)
        self.cnn3 = ConvBlock(cnn_ch, cnn_ch, kernel_size=3, dropout=dropout * 0.30)
        self.feature_drop = nn.Dropout1d(dropout * 0.25)
        self.temporal_norm = nn.LayerNorm(cnn_ch)

        self.lstm = nn.LSTM(
            input_size=cnn_ch,
            hidden_size=lstm_h,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout * 0.25 if lstm_layers > 1 else 0.0,
        )
        self.post_lstm = nn.Sequential(
            nn.LayerNorm(lstm_h * 2),
            nn.Dropout(dropout * 0.45),
        )

        self.attn = TemporalAttention(lstm_h, dropout=attn_dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(lstm_h * 2),
            nn.Linear(lstm_h * 2, head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, 1),
        )

    def forward(self, x):
        # x: (B, T, K, C)
        b, t, k, c = x.shape
        x = x.reshape(b, t, k * c).transpose(1, 2)   # (B, D, T)
        x = self.input_dropout(x)

        res = self.in_proj(x)
        f = self.cnn1(x)
        f = self.cnn2(f)
        f = self.cnn3(f)
        f = self.feature_drop(f + res)
        f = f.transpose(1, 2)                        # (B, T, C)
        f = self.temporal_norm(f)

        h, _ = self.lstm(f)
        h = self.post_lstm(h)
        ctx, a = self.attn(h)
        logit = self.head(ctx).squeeze(-1)
        return logit, a
