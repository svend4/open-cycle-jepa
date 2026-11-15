# Финальное дополнение

## Новые файлы этой итерации

- `data/synthetic.py` — генератор синтетических раскрытых циклов
- `models/resonance.py` — оценка частот и resonance loss между сферами
- `models/deformation_controller.py` — управление параметром α
- `eval/metrics.py` — archetype accuracy, amplitude MAE, hierarchical consistency
- `train_synthetic.py` — полностью запускаемый скрипт обучения на синтетике

## Запуск обучения (демо)
```bash
cd open_cycle_jepa
python train_synthetic.py
```

Скрипт создаёт модель, обучает её 50 шагов на синтетических петлях/восьмёрках с разной степенью раскрытости и сохраняет веса.
