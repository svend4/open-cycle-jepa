"""
Объединённые функции потерь.
"""
import torch
import torch.nn.functional as F
from ..models.latent_lci import latent_lci_loss


def compute_total_loss(
    model_out: dict,
    target_embeddings: dict,
    trajectory: torch.Tensor,
    lambda_lci: float = 0.1,
    lambda_phi: float = 0.05,
    lambda_hier: float = 0.05,
) -> dict:
    preds = model_out["predictions"]
    cycle = model_out["cycle"]

    # 1. Prediction loss по уровням
    loss_pred = 0.0
    for level, pred in preds.items():
        if level in target_embeddings:
            loss_pred = loss_pred + F.l1_loss(pred, target_embeddings[level])

    # 2. Latent LCI
    loss_lci = latent_lci_loss(trajectory, target_lci=0.75)

    # 3. Phi regularization (поощряем разумные амплитуды и alpha)
    amp = cycle["amplitudes"]
    alpha = cycle["alpha"]
    loss_phi = (amp - 0.3).pow(2).mean() + (alpha - 0.3).pow(2).mean()

    # 4. Hierarchical consistency (соседние уровни не должны сильно расходиться)
    loss_hier = 0.0
    levels = ["mvs", "svs", "bvs", "chs"]
    for i in range(len(levels) - 1):
        if levels[i] in preds and levels[i + 1] in preds:
            # сравниваем средние предсказания
            p1 = preds[levels[i]].mean(dim=1)
            p2 = preds[levels[i + 1]].mean(dim=1)
            loss_hier = loss_hier + F.mse_loss(p1, p2.detach())

    total = (
        loss_pred
        + lambda_lci * loss_lci
        + lambda_phi * loss_phi
        + lambda_hier * loss_hier
    )

    return {
        "total": total,
        "pred": loss_pred,
        "lci": loss_lci,
        "phi": loss_phi,
        "hier": loss_hier,
    }
