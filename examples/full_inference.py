"""
Пример полного инференса: от видео до плана.
"""
import torch
from models.hierarchical_jepa import HierarchicalOpenCycleJEPA
from graph.planner import ArchetypePlanner
from utils.transition_detector import detect_transitions, suggest_next_archetype
from models.latent_lci import latent_lci


def run_inference(
    z_seq: torch.Tensor,
    model: HierarchicalOpenCycleJEPA,
    planner: ArchetypePlanner,
    start_archetype: int = 1,
    goal_archetype: int = 9,
):
    model.eval()
    with torch.no_grad():
        out = model(z_seq)
        cycle = out["cycle"]
        alpha = cycle["alpha"].item()
        arch_logits = cycle["archetype_logits"]
        pred_arch = arch_logits.argmax(dim=-1).item() + 1  # id с 1

        # Latent LCI по траектории
        lci_val = latent_lci(z_seq).item()

        # План
        path = planner.plan(start_archetype, goal_archetype, current_alpha=alpha)

        # Детекция переходов (демо на синтетической последовательности LCI)
        fake_lci_seq = torch.linspace(0.8, 0.3, z_seq.size(1))
        transitions = detect_transitions(fake_lci_seq, threshold=0.15)

        suggestion = suggest_next_archetype(pred_arch, alpha, 0.8 - lci_val, planner)

    return {
        "predicted_archetype": pred_arch,
        "alpha": alpha,
        "latent_lci": lci_val,
        "plan": path,
        "detected_transitions": transitions,
        "suggestion": suggestion,
        "predictions_keys": list(out["predictions"].keys()),
    }


if __name__ == "__main__":
    # Демо
    model = HierarchicalOpenCycleJEPA(embed_dim=512, n_archetypes=12)
    planner = ArchetypePlanner("graph/archetypes.yaml")
    dummy_z = torch.randn(1, 16, 512)
    result = run_inference(dummy_z, model, planner)
    print(result)
