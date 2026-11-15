"""
CycleHead: предсказание параметров раскрытого цикла из последовательности эмбеддингов.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CycleHead(nn.Module):
    def __init__(self, embed_dim: int = 1024, n_archetypes: int = 12, n_layers: int = 2):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=8,
            dim_feedforward=embed_dim * 4,
            batch_first=True,
            dropout=0.1,
        )
        self.temporal_encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        
        self.archetype_head = nn.Linear(embed_dim, n_archetypes)
        self.amplitude_head = nn.Linear(embed_dim, 2)       # A1, A2
        self.frequency_head = nn.Linear(embed_dim, 1)
        self.alpha_head = nn.Linear(embed_dim, 1)           # степень раскрытости [0,1]
        self.orientation_head = nn.Linear(embed_dim, 4)     # quaternion

    def forward(self, z_seq: torch.Tensor) -> dict:
        """
        z_seq: [B, T, D]
        """
        h = self.temporal_encoder(z_seq)          # [B, T, D]
        h_pooled = h.mean(dim=1)                  # [B, D]

        return {
            "archetype_logits": self.archetype_head(h_pooled),
            "amplitudes": F.softplus(self.amplitude_head(h_pooled)),
            "frequency": F.softplus(self.frequency_head(h_pooled)),
            "alpha": torch.sigmoid(self.alpha_head(h_pooled)),
            "orientation": F.normalize(self.orientation_head(h_pooled), dim=-1),
        }
