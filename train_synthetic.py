"""
Запускаемый скрипт обучения на синтетических данных.
"""
import torch
from torch.utils.data import DataLoader, IterableDataset

from models.hierarchical_jepa import HierarchicalOpenCycleJEPA
from training.trainer import Trainer
from data.synthetic import make_batch


class SyntheticDataset(IterableDataset):
    def __init__(self, embed_dim=256, seq_len=32, batch_size=4):
        self.embed_dim = embed_dim
        self.seq_len = seq_len
        self.batch_size = batch_size

    def __iter__(self):
        while True:
            yield make_batch(self.batch_size, self.seq_len, self.embed_dim)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    model = HierarchicalOpenCycleJEPA(embed_dim=256, n_archetypes=12)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05)

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        device=device,
        lambda_lci=0.1,
        lambda_phi=0.05,
        lambda_hier=0.05,
    )

    dataset = SyntheticDataset(embed_dim=256, seq_len=32, batch_size=4)
    # Ограниченный dataloader для демо
    loader = DataLoader(dataset, batch_size=None)

    print("Старт обучения на синтетических раскрытых циклах...")
    # Обучаем несколько шагов
    step = 0
    for batch in loader:
        metrics = trainer.train_step(
            batch["z_seq"],
            batch["targets"],
            batch["trajectory"],
        )
        if step % 10 == 0:
            print(f"Step {step:4d} | Total {metrics['total']:.4f} | "
                  f"Pred {metrics['pred']:.4f} | LCI {metrics['lci']:.4f} | "
                  f"Hier {metrics['hier']:.4f}")
        step += 1
        if step >= 50:  # демо-лимит
            break

    print("Обучение завершено (демо).")
    torch.save(model.state_dict(), "open_cycle_jepa_demo.pt")
    print("Модель сохранена: open_cycle_jepa_demo.pt")


if __name__ == "__main__":
    main()
