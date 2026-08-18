import torch
from torch import nn


class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.gate = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = self.gate(x.mean(dim=-1)).unsqueeze(-1)
        return x * weights


class AttentionLSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.score = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        sequence, _ = self.lstm(x)
        scores = self.score(sequence).squeeze(-1)
        if mask is not None:
            safe_mask = mask.clone()
            empty = ~safe_mask.any(dim=1)
            safe_mask[empty, 0] = True
            scores = scores.masked_fill(~safe_mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=1)
        return torch.sum(sequence * weights.unsqueeze(-1), dim=1)


class ALSTMFCN(nn.Module):
    """Attention-LSTM + FCN + squeeze-excitation classifier.

    Input shape is (batch, variables, timesteps), matching the original Keras code.
    The LSTM therefore treats variables as sequence positions and each complete
    time series as the feature vector. The CNN treats variables as input channels.
    """

    def __init__(
        self,
        num_variables: int,
        num_timesteps: int,
        num_classes: int,
        lstm_hidden_size: int = 128,
        dropout: float = 0.8,
    ) -> None:
        super().__init__()
        self.num_variables = num_variables
        self.num_timesteps = num_timesteps
        self.num_classes = num_classes

        self.alstm = AttentionLSTM(num_timesteps, lstm_hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.fcn = nn.Sequential(
            nn.Conv1d(num_variables, 128, kernel_size=8, padding="same"),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            SEBlock(128),
            nn.Conv1d(128, 256, kernel_size=5, padding="same"),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            SEBlock(256),
            nn.Conv1d(256, 128, kernel_size=3, padding="same"),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Linear(lstm_hidden_size + 128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected a 3-D tensor (B, V, T), got {tuple(x.shape)}")
        if x.shape[1:] != (self.num_variables, self.num_timesteps):
            raise ValueError(
                f"Expected (*, {self.num_variables}, {self.num_timesteps}), got {tuple(x.shape)}"
            )
        variable_mask = x.ne(0).any(dim=-1)
        recurrent = self.dropout(self.alstm(x, variable_mask))
        convolutional = self.fcn(x).squeeze(-1)
        return self.classifier(torch.cat((recurrent, convolutional), dim=1))


def build_model(num_variables: int, num_timesteps: int, num_classes: int) -> ALSTMFCN:
    return ALSTMFCN(num_variables, num_timesteps, num_classes)
