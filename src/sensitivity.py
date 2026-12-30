"""Porównanie ustawień CNN na pierwszych 10 klasach treningowych."""
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from .few_shot import prepare_data, split_data

OUT = Path("output/sensitivity")
CONFIGS = [(2, 4, 0.001), (2, 8, 0.001), (2, 4, 0.0001), (2, 8, 0.0001),
           (3, 4, 0.001)]
KEYS = ["layers", "batch_size", "lr"]


def run_sensitivity(net, deeper_net):
    train, val = split_data()
    classes = {name: i for i, name in enumerate(sorted(train.class_name.unique())[:10])}
    train = train[train.class_name.isin(classes)]
    val = val[val.class_name.isin(classes)]
    assert set(train.image_path).isdisjoint(val.image_path)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    table = pd.concat([train, val], ignore_index=True)
    data = prepare_data(table, classes, "CNN", device)
    training = Subset(data, range(len(train)))
    validation = DataLoader(Subset(data, range(len(train), len(data))), batch_size=32)
    print(device, len(train), len(val), flush=True)
    criterion = torch.nn.CrossEntropyLoss()
    rows = []
    for seed in [4021, 4022, 4023]:
        for layers, batch_size, lr in CONFIGS:
            torch.manual_seed(seed)
            model = (net if layers == 2 else deeper_net)(len(classes)).to(device)
            optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
            loader = DataLoader(training, batch_size=batch_size, shuffle=True,
                                generator=torch.Generator().manual_seed(seed))
            for epoch in range(1, 6):
                model.train()
                loss_sum = torch.zeros((), device=device)
                if device.type == "mps":
                    torch.mps.synchronize()
                start = perf_counter()
                for images, labels in loader:
                    optimizer.zero_grad()
                    scores = model(images.to(device).float() / 127.5 - 1)
                    loss = criterion(scores, labels.to(device))
                    loss.backward()
                    optimizer.step()
                    loss_sum += loss.detach() * len(labels)
                train_loss = loss_sum.item() / len(train)
                seconds = perf_counter() - start
                model.eval()
                correct = val_loss = 0
                with torch.no_grad():
                    for images, labels in validation:
                        scores = model(images.to(device).float() / 127.5 - 1).cpu()
                        correct += scores.argmax(1).eq(labels).sum().item()
                        val_loss += criterion(scores, labels).item() * len(labels)
                rows.append(dict(seed=seed, layers=layers, batch_size=batch_size, lr=lr,
                                 epoch=epoch, train_size=len(train), val_size=len(val),
                                 steps=len(loader), seconds=seconds, train_loss=train_loss,
                                 val_loss=val_loss / len(val), correct=correct,
                                 accuracy=100 * correct / len(val)))
            print(seed, layers, batch_size, lr, correct, flush=True)
    results = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True, parents=True)
    results.to_csv(OUT / "CNN.csv", index=False)
    return results


def summarize(results):
    final = results[results.epoch == 5].groupby(KEYS)
    table = final.agg(accuracy=("accuracy", "mean"), minimum=("accuracy", "min"),
                      maximum=("accuracy", "max"), val_loss=("val_loss", "mean"))
    table["seconds"] = results.groupby(KEYS).seconds.mean()
    table = table.reindex(CONFIGS).reset_index()
    table.columns = ["Warstwy", "Paczka", "Tempo", "Trafność (%)", "Min (%)",
                     "Max (%)", "Strata wal.", "Czas epoki (s)"]
    return table.round(4)


def plot_sensitivity(results):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    metrics = [("train_loss", "Strata treningowa"), ("val_loss", "Strata walidacyjna"),
               ("accuracy", "Trafność na walidacji (%)"), ("seconds", "Czas treningu epoki (s)")]
    for ax, (metric, title) in zip(axes.flat, metrics):
        for config in CONFIGS:
            layers, batch, lr = config
            part = results.groupby(KEYS).get_group(config)
            values = part.groupby("epoch")[metric].mean()
            ax.plot(values.index, values, marker="o", markersize=4,
                    label=f"{layers} warstwy · paczka {batch} · lr {lr}")
        ax.set(title=title, xlabel="Epoka", xticks=range(1, 6))
        ax.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("CNN na 10 klasach • średnie z trzech treningów")
    fig.savefig(OUT / "CNN.png", dpi=140)
    return fig
