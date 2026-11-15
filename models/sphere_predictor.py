"""
SpherePredictor: один уровень иерархического предсказателя (сфера).
"""
import torch
import torch.nn as nn


class SpherePredictor(nn.Module):
    def __init__(
        self,
        embed_dim: int = 1024,
        cond_dim: int = 32,
        n_layers: int = 4,
        nhead: int = 8,
    ):
        super().__init__()
        self.cond_proj = nn.Sequential(
            nn.Linear(cond_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim,
            nhead=nhead,
            dim_feedforward=embed_dim * 4,
            batch_first=True,
            dropout=0.1,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=n_layers)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(
        self,
        z_context: torch.Tensor,      # [B, T_ctx, D]
        cond: torch.Tensor,           # [B, cond_dim]  (phi + alpha + archetype)
        future_len: int = 8,
    ) -> torch.Tensor:
        B = z_context.size(0)
        cond_emb = self.cond_proj(cond).unsqueeze(1)          # [B, 1, D]
        memory = torch.cat([z_context, cond_emb], dim=1)      # [B, T_ctx+1, D]

        # Learnable или позиционные queries для будущего
        queries = torch.zeros(B, future_len, z_context.size(-1), device=z_context.device)
        pred = self.decoder(tgt=queries, memory=memory)
        return self.out_proj(pred)                            # [B, future_len, D]
