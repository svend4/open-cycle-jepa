"""
Базовые тесты компонентов.
"""
import torch
import sys
sys.path.append("..")

from models.cycle_head import CycleHead
from models.latent_lci import latent_lci, latent_lci_loss
from models.hierarchical_jepa import HierarchicalOpenCycleJEPA
from graph.planner import ArchetypePlanner


def test_cycle_head():
    head = CycleHead(embed_dim=256, n_archetypes=12)
    z = torch.randn(2, 10, 256)
    out = head(z)
    assert out["archetype_logits"].shape == (2, 12)
    assert out["alpha"].shape == (2, 1)
    assert (out["alpha"] >= 0).all() and (out["alpha"] <= 1).all()
    print("✓ CycleHead")


def test_latent_lci():
    traj = torch.randn(2, 20, 128)
    val = latent_lci(traj)
    assert 0 <= val <= 1.5
    loss = latent_lci_loss(traj)
    assert loss >= 0
    print("✓ Latent LCI")


def test_hierarchical():
    model = HierarchicalOpenCycleJEPA(embed_dim=256, n_archetypes=12)
    z = torch.randn(2, 12, 256)
    out = model(z, future_len=4)
    assert "mvs" in out["predictions"]
    assert "chs" in out["predictions"]
    assert out["cycle"]["alpha"].shape[0] == 2
    print("✓ Hierarchical JEPA")


def test_planner():
    planner = ArchetypePlanner("../graph/archetypes.yaml")
    path = planner.plan(8, 9, current_alpha=0.3)
    assert isinstance(path, list)
    assert path[0] == 8
    print("✓ Planner", path)


if __name__ == "__main__":
    test_cycle_head()
    test_latent_lci()
    test_hierarchical()
    test_planner()
    print("\nВсе тесты пройдены.")
