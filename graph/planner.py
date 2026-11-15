"""
Простой планировщик по графу архетипов.
"""
from typing import List, Dict, Any
import yaml


class ArchetypePlanner:
    def __init__(self, graph_path: str):
        with open(graph_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        self.archetypes = {a["id"]: a for a in data["archetypes"]}
        self.transitions = data.get("transitions", [])
        self.adj = self._build_adj()

    def _build_adj(self) -> Dict[int, List[Dict]]:
        adj = {i: [] for i in self.archetypes}
        for t in self.transitions:
            adj[t["from"]].append(t)
        return adj

    def plan(
        self,
        start_id: int,
        goal_id: int,
        current_alpha: float,
        max_steps: int = 6,
    ) -> List[int]:
        """Жадный поиск с учётом min_alpha и cost."""
        path = [start_id]
        current = start_id
        for _ in range(max_steps):
            if current == goal_id:
                break
            candidates = [
                t for t in self.adj.get(current, [])
                if current_alpha >= t.get("min_alpha", 0.0)
            ]
            if not candidates:
                break
            # выбираем с минимальной стоимостью
            best = min(candidates, key=lambda x: x["cost"])
            current = best["to"]
            path.append(current)
            current_alpha = max(current_alpha, best.get("min_alpha", current_alpha))
        return path

    def get_archetype(self, aid: int) -> Dict[str, Any]:
        return self.archetypes.get(aid, {})
