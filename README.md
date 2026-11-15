# Open-Cycle JEPA
Реализация теории раскрытых циклов поверх JEPA / H-JEPA  
с иерархией сфер Крюкова и Latent LCI.

## Структура
- `models/cycle_head.py` — предсказание архетипа, амплитуд, α, ориентации
- `models/latent_lci.py` — Loop Closure Invariance в эмбеддинге
- `models/sphere_predictor.py` — один уровень иерархии
- `models/hierarchical_jepa.py` — полная иерархическая модель
- `graph/archetypes.yaml` — 12 архетипов + переходы
- `graph/planner.py` — планировщик по графу
- `training/losses.py` — объединённая функция потерь

## Быстрый старт
```python
from models.hierarchical_jepa import HierarchicalOpenCycleJEPA
from graph.planner import ArchetypePlanner

model = HierarchicalOpenCycleJEPA(embed_dim=1024)
planner = ArchetypePlanner("graph/archetypes.yaml")

# z_seq = encoder(video)  # из V-JEPA
out = model(z_seq)
path = planner.plan(start_id=8, goal_id=9, current_alpha=0.25)
```

## Основные идеи
- Фундамент: предсказание в latent space (JEPA) + архетипы Крюкова
- Надстройка свободы: параметр α (степень раскрытости цикла) + граф переходов
- Иерархия: МВС → СВС → БВС → ЧВС соответствует уровням H-JEPA
- Latent LCI как измеримый мост между кинематикой и эмбеддингами
