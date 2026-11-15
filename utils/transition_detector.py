"""
Детектор точек переключения на основе падения Latent LCI.
"""
import torch
from typing import List, Tuple


def detect_transitions(
    lci_sequence: torch.Tensor,
    threshold: float = 0.25,
    min_gap: int = 4,
) -> List[int]:
    """
    lci_sequence: [T] — значения Latent LCI по времени
    Возвращает индексы кадров, где вероятно происходит переход сферы/архетипа.
    """
    if lci_sequence.dim() > 1:
        lci_sequence = lci_sequence.mean(dim=0)
    
    diffs = lci_sequence[1:] - lci_sequence[:-1]
    candidates = (diffs < -threshold).nonzero(as_tuple=False).flatten().tolist()
    
    # Фильтрация слишком близких срабатываний
    filtered = []
    last = -min_gap
    for idx in candidates:
        if idx - last >= min_gap:
            filtered.append(idx + 1)  # +1 потому что diff смещён
            last = idx
    return filtered


def suggest_next_archetype(
    current_id: int,
    current_alpha: float,
    lci_drop: float,
    planner,
) -> Tuple[int, str]:
    """На основе падения LCI и текущей α предлагает следующий архетип."""
    if lci_drop > 0.4 and current_alpha > 0.6:
        # сильный разрыв → broken_loop
        return 11, "strong_break"
    if current_alpha > 0.5:
        # разрешаем асимметричные переходы
        candidates = [t for t in planner.adj.get(current_id, []) if t.get("min_alpha", 0) <= current_alpha]
        if candidates:
            best = min(candidates, key=lambda x: x["cost"])
            return best["to"], "alpha_allowed"
    return current_id, "stay"
