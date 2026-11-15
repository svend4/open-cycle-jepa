"""
Метрики оценки.
"""
import torch
import torch.nn.functional as F
from typing import Dict


def archetype_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = logits.argmax(dim=-1)
    return (preds == targets).float().mean().item()


def amplitude_mae(pred: torch.Tensor, target: torch.Tensor) -> float:
    return (pred - target).abs().mean().item()


def alpha_correlation(pred: torch.Tensor, target: torch.Tensor) -> float:
    p = pred.view(-1)
    t = target.view(-1)
    if p.std() < 1e-6 or t.std() < 1e-6:
        return 0.0
    return torch.corrcoef(torch.stack([p, t]))[0, 1].item()


def hierarchical_consistency(preds: Dict[str, torch.Tensor]) -> float:
    """Средняя попарная близость предсказаний соседних уровней."""
    levels = ["mvs", "svs", "bvs", "chs"]
    total = 0.0
    count = 0
    for i in range(len(levels) - 1):
        if levels[i] in preds and levels[i + 1] in preds:
            p1 = preds[levels[i]].mean(dim=1)
            p2 = preds[levels[i + 1]].mean(dim=1)
            total += F.mse_loss(p1, p2).item()
            count += 1
    return total / max(count, 1)


def compute_all_metrics(
    cycle_out: dict,
    target_meta: dict,
    predictions: dict,
) -> dict:
    metrics = {}
    if "archetype" in target_meta:
        # для синтетики target_meta["archetype"] — int
        tgt = torch.tensor([target_meta["archetype"] - 1])
        metrics["archetype_acc"] = archetype_accuracy(
            cycle_out["archetype_logits"][:1], tgt.to(cycle_out["archetype_logits"].device)
        )
    metrics["hier_consistency"] = hierarchical_consistency(predictions)
    return metrics
