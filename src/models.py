
import torch
from torch import nn


class VolatilityLSTM(nn.Module):
    """Numerical-only baseline."""

    def __init__(self, num_features, hidden_size=32):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_size,
            batch_first=True
        )

        self.head = nn.Sequential(
            nn.Linear(hidden_size, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )

    def forward(self, numerical):

        _, (hidden, _) = self.lstm(numerical)

        return self.head(hidden[-1]).squeeze(-1)


class MultimodalVolatilityModel(nn.Module):
    """LSTM for market data + frozen FinBERT embeddings."""

    def __init__(
        self,
        num_features,
        text_dim=768,
        hidden_size=32
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_size,
            batch_first=True
        )

        self.text_branch = nn.Sequential(
            nn.Linear(text_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

        self.fusion = nn.Sequential(
            nn.Linear(hidden_size + 64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1)
        )

    def forward(self, numerical, text):

        _, (hidden, _) = self.lstm(numerical)

        market_features = hidden[-1]

        text_features = self.text_branch(text)

        combined = torch.cat(
            [market_features, text_features],
            dim=1
        )

        return self.fusion(combined).squeeze(-1)
