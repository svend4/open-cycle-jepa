"""
Latent LCI: вычисление Loop Closure Invariance в пространстве эмбеддингов.
"""
import torch


def latent_lci(
    trajectory: torch.Tensor,
    rank: int = 3,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    trajectory: [B, T, D] или [T, D]
    Возвращает LCI в диапазоне примерно [0, 1].
    """
    if trajectory.dim() == 2:
        trajectory = trajectory.unsqueeze(0)
    
    B, T, D = trajectory.shape
    centered = trajectory - trajectory.mean(dim=1, keepdim=True)
    
    # SVD по временной оси
    # centered: [B, T, D] -> для каждого батча
    try:
        _, S, _ = torch.linalg.svd(centered, full_matrices=False)
    except RuntimeError:
        # fallback при численных проблемах
        S = torch.linalg.norm(centered, dim=-1)
        S = S / (S.sum(dim=-1, keepdim=True) + eps)
        energy_ratio = S[:, :rank].sum(dim=-1)
        closure = 1.0 / (1.0 + torch.norm(trajectory[:, -1] - trajectory[:, 0], dim=-1))
        return (energy_ratio * closure).mean()

    energy_ratio = S[:, :rank].sum(dim=-1) / (S.sum(dim=-1) + eps)
    closure_dist = torch.norm(trajectory[:, -1] - trajectory[:, 0], dim=-1)
    closure = torch.exp(-closure_dist / (closure_dist.mean() + eps))
    
    lci = energy_ratio * closure
    return lci.mean()


def latent_lci_loss(
    trajectory: torch.Tensor,
    target_lci: float = 0.75,
) -> torch.Tensor:
    """Auxiliary loss, поощряющий целевой уровень замкнутости."""
    current = latent_lci(trajectory)
    return (current - target_lci).pow(2)
