"""
Генератор синтетических траекторий раскрытых циклов для обучения и отладки.
"""
import torch
import math
from typing import Dict, Tuple


def generate_loop_trajectory(
    batch_size: int = 4,
    seq_len: int = 32,
    embed_dim: int = 256,
    archetype: int = 1,
    alpha: float = 0.2,
    amplitude: float = 0.3,
    frequency: float = 1.0,
    noise_std: float = 0.02,
) -> Tuple[torch.Tensor, Dict]:
    """
    Генерирует псевдо-эмбеддинги, имитирующие движение по раскрытому циклу.
    """
    t = torch.linspace(0, 4 * math.pi, seq_len).unsqueeze(0).unsqueeze(-1)  # [1, T, 1]
    t = t.expand(batch_size, -1, -1)

    # Базовая петля / восьмёрка в зависимости от архетипа
    if archetype in (2, 3):  # восьмёрка
        x = amplitude * torch.sin(frequency * t)
        y = amplitude * torch.sin(frequency * t) * torch.cos(frequency * t)
    else:  # простая петля
        x = amplitude * torch.cos(frequency * t)
        y = amplitude * torch.sin(frequency * t)

    # Деформация в зависимости от alpha
    deform = 1.0 + alpha * torch.sin(0.5 * frequency * t)
    x = x * deform
    y = y * (1.0 + 0.5 * alpha)

    # Проекция в embed_dim (простая линейная + шум)
    base = torch.cat([x, y], dim=-1)  # [B, T, 2]
    proj = torch.randn(2, embed_dim)
    z = base @ proj  # [B, T, D]
    z = z + noise_std * torch.randn_like(z)

    # Нормализация
    z = z / (z.norm(dim=-1, keepdim=True) + 1e-8)

    meta = {
        "archetype": archetype,
        "alpha": alpha,
        "amplitude": amplitude,
        "frequency": frequency,
    }
    return z, meta


def make_batch(
    batch_size: int = 4,
    seq_len: int = 32,
    embed_dim: int = 256,
) -> Dict[str, torch.Tensor]:
    """Создаёт один батч для Trainer."""
    arch = torch.randint(1, 13, (1,)).item()
    alpha = torch.rand(1).item() * 0.8
    z, meta = generate_loop_trajectory(
        batch_size=batch_size,
        seq_len=seq_len,
        embed_dim=embed_dim,
        archetype=arch,
        alpha=alpha,
    )

    # Целевые эмбеддинги для разных уровней (слегка сдвинутые)
    targets = {
        "mvs": z[:, :8] + 0.01 * torch.randn_like(z[:, :8]),
        "svs": z[:, :8] + 0.02 * torch.randn_like(z[:, :8]),
        "bvs": z[:, :8] + 0.03 * torch.randn_like(z[:, :8]),
        "chs": z[:, :8] + 0.04 * torch.randn_like(z[:, :8]),
    }

    return {
        "z_seq": z,
        "targets": targets,
        "trajectory": z,
        "meta": meta,
    }
