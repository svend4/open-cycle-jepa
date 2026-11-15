"""
Hierarchical Open-Cycle JEPA.
"""
import torch
import torch.nn as nn
from .cycle_head import CycleHead
from .sphere_predictor import SpherePredictor


class HierarchicalOpenCycleJEPA(nn.Module):
    def __init__(self, embed_dim: int = 1024, n_archetypes: int = 12):
        super().__init__()
        self.cycle_head = CycleHead(embed_dim, n_archetypes)
        
        # Уровни: chs (мета) -> bvs -> svs -> mvs
        self.predictors = nn.ModuleDict({
            "chs": SpherePredictor(embed_dim, cond_dim=16),
            "bvs": SpherePredictor(embed_dim, cond_dim=24),
            "svs": SpherePredictor(embed_dim, cond_dim=28),
            "mvs": SpherePredictor(embed_dim, cond_dim=32),
        })
        
        # Проекция параметров цикла в conditioning разной размерности
        self.phi_proj = nn.ModuleDict({
            "chs": nn.Linear(8, 16),
            "bvs": nn.Linear(8, 24),
            "svs": nn.Linear(8, 28),
            "mvs": nn.Linear(8, 32),
        })

    def _pack_phi(self, cycle_out: dict) -> torch.Tensor:
        """Упаковка выхода CycleHead в вектор для conditioning."""
        amp = cycle_out["amplitudes"]                 # [B, 2]
        freq = cycle_out["frequency"]                 # [B, 1]
        alpha = cycle_out["alpha"]                    # [B, 1]
        # archetype one-hot или logits (берём top)
        arch = torch.softmax(cycle_out["archetype_logits"], dim=-1)[:, :4]  # первые 4 для краткости
        return torch.cat([amp, freq, alpha, arch], dim=-1)  # [B, 8]

    def forward(self, z_seq: torch.Tensor, future_len: int = 8):
        """
        z_seq: [B, T, D] — эмбеддинги из V-JEPA encoder
        """
        cycle = self.cycle_head(z_seq)
        phi_vec = self._pack_phi(cycle)

        preds = {}
        # От верхнего уровня к нижнему
        cond = self.phi_proj["chs"](phi_vec)
        preds["chs"] = self.predictors["chs"](z_seq, cond, future_len)
        
        cond = self.phi_proj["bvs"](phi_vec)
        preds["bvs"] = self.predictors["bvs"](z_seq, cond, future_len)
        
        cond = self.phi_proj["svs"](phi_vec)
        preds["svs"] = self.predictors["svs"](z_seq, cond, future_len)
        
        cond = self.phi_proj["mvs"](phi_vec)
        preds["mvs"] = self.predictors["mvs"](z_seq, cond, future_len)

        return {
            "predictions": preds,
            "cycle": cycle,
            "phi_vec": phi_vec,
        }
