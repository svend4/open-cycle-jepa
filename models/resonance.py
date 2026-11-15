"""
Модуль резонанса между сферами.
"""
import torch
import torch.nn as nn


class ResonanceModule(nn.Module):
    def __init__(self, embed_dim: int = 1024):
        super().__init__()
        self.freq_estimator = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, 1),
            nn.Softplus(),
        )

    def estimate_frequency(self, z: torch.Tensor) -> torch.Tensor:
        """Оценка доминирующей частоты по эмбеддингам. z: [B, T, D]"""
        h = z.mean(dim=1)
        return self.freq_estimator(h)  # [B, 1]

    def resonance_loss(
        self,
        freqs: dict,
        target_ratio: float = 1.0,
    ) -> torch.Tensor:
        """
        Штраф за рассогласование частот между сферами.
        freqs: dict level -> [B, 1]
        """
        levels = ["mvs", "svs", "bvs"]
        loss = 0.0
        count = 0
        for i in range(len(levels) - 1):
            if levels[i] in freqs and levels[i + 1] in freqs:
                f1 = freqs[levels[i]]
                f2 = freqs[levels[i + 1]]
                ratio = f1 / (f2 + 1e-8)
                loss = loss + (ratio - target_ratio).pow(2).mean()
                count += 1
        return loss / max(count, 1)
