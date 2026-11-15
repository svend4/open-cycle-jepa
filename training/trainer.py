"""
Полный цикл обучения Hierarchical Open-Cycle JEPA.
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, Optional

from models.hierarchical_jepa import HierarchicalOpenCycleJEPA
from training.losses import compute_total_loss


class Trainer:
    def __init__(
        self,
        model: HierarchicalOpenCycleJEPA,
        optimizer: torch.optim.Optimizer,
        device: str = "cuda",
        lambda_lci: float = 0.1,
        lambda_phi: float = 0.05,
        lambda_hier: float = 0.05,
    ):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.device = device
        self.lambda_lci = lambda_lci
        self.lambda_phi = lambda_phi
        self.lambda_hier = lambda_hier

    def train_step(
        self,
        z_seq: torch.Tensor,
        target_embeddings: Dict[str, torch.Tensor],
        trajectory: torch.Tensor,
    ) -> Dict[str, float]:
        self.model.train()
        z_seq = z_seq.to(self.device)
        trajectory = trajectory.to(self.device)
        target_embeddings = {k: v.to(self.device) for k, v in target_embeddings.items()}

        self.optimizer.zero_grad()
        out = self.model(z_seq)
        losses = compute_total_loss(
            out,
            target_embeddings,
            trajectory,
            self.lambda_lci,
            self.lambda_phi,
            self.lambda_hier,
        )
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()

        return {k: v.item() if torch.is_tensor(v) else v for k, v in losses.items()}

    def fit(
        self,
        dataloader: DataLoader,
        epochs: int = 10,
        log_every: int = 50,
    ):
        for epoch in range(epochs):
            epoch_losses = []
            for step, batch in enumerate(dataloader):
                # batch ожидается как dict с ключами: z_seq, targets, trajectory
                metrics = self.train_step(
                    batch["z_seq"],
                    batch["targets"],
                    batch["trajectory"],
                )
                epoch_losses.append(metrics["total"])
                if step % log_every == 0:
                    print(f"Epoch {epoch} | Step {step} | Loss {metrics['total']:.4f} | "
                          f"Pred {metrics['pred']:.4f} | LCI {metrics['lci']:.4f}")
            avg = sum(epoch_losses) / max(len(epoch_losses), 1)
            print(f"=== Epoch {epoch} done | Avg loss {avg:.4f} ===")
