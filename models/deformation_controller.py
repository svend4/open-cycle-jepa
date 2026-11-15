"""
Контроллер деформации: управление степенью раскрытости цикла.
"""
import torch
import torch.nn as nn


class DeformationController(nn.Module):
    def __init__(self, embed_dim: int = 1024):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim + 1, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, z_pooled: torch.Tensor, current_alpha: torch.Tensor) -> torch.Tensor:
        """
        Предлагает новое значение alpha на основе текущего состояния.
        z_pooled: [B, D]
        current_alpha: [B, 1]
        """
        x = torch.cat([z_pooled, current_alpha], dim=-1)
        delta = self.net(x)  # [B, 1] в [0,1]
        # Плавное изменение
        new_alpha = 0.7 * current_alpha + 0.3 * delta
        return new_alpha.clamp(0.0, 1.0)
