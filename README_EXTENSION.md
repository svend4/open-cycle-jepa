# Дополнение к README

## Новые модули

- `training/trainer.py` — полный Trainer с gradient clipping и логированием
- `integration/vjepa_wrapper.py` — обёртка для подключения реального V-JEPA encoder
- `utils/transition_detector.py` — детекция точек переключения по падению Latent LCI
- `examples/full_inference.py` — сквозной пример от эмбеддингов до плана
- `configs/default.yaml` — все гиперпараметры
- `tests/test_components.py` — базовые тесты

## Запуск тестов
```bash
cd open_cycle_jepa
python tests/test_components.py
```

## Запуск демо-инференса
```bash
python examples/full_inference.py
```
