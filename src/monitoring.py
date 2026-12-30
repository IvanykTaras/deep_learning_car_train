"""Lokalny TensorBoard i pomiar zmian pierwszego filtra CNN."""
from datetime import datetime
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

from .few_shot import prepare_data, split_data

OUT = Path("output/monitoring")


def heatmap(weights):
    matrices = torch.stack([weights[0], weights[-1], weights[-1] - weights[0]])
    limit = matrices.abs().max().item()
    fig, axes = plt.subplots(3, 3, figsize=(8, 7), layout="constrained")
    fig.suptitle("Pierwszy filtr CNN • jedna skala dla wszystkich pól")
    for row, label in enumerate(["Przed nauką", "Po 5 epokach", "Po − przed"]):
        for channel, color in enumerate(["R • czerwony", "G • zielony", "B • niebieski"]):
            ax = axes[row, channel]
            image = ax.imshow(matrices[row, channel], cmap="RdBu_r", vmin=-limit, vmax=limit)
            ax.set(xticks=range(5), yticks=range(5), xticklabels=range(1, 6), yticklabels=range(1, 6))
            if row == 0:
                ax.set_title(color)
            if channel == 0:
                ax.set_ylabel(label)
    fig.colorbar(image, ax=axes, shrink=0.8, label="Wartość wagi lub jej zmiana")
    return fig


def monitor(net):
    train, val = split_data()
    classes = {label: i for i, label in enumerate(sorted(train.class_name.unique())[:10])}
    train = train[train.class_name.isin(classes)]
    val = val[val.class_name.isin(classes)]
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    data = prepare_data(pd.concat([train, val], ignore_index=True), classes, "CNN", device)
    validation = DataLoader(Subset(data, range(len(train), len(data))), batch_size=32)
    OUT.mkdir(parents=True, exist_ok=True)
    session = datetime.now().strftime("%Y%m%d-%H%M%S")
    rows = []
    for batch in (4, 8):
        torch.manual_seed(4021)
        model = net(len(classes)).to(device)
        loader = DataLoader(Subset(data, range(len(train))), batch_size=batch, shuffle=True,
                            generator=torch.Generator().manual_seed(4021))
        optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
        criterion = torch.nn.CrossEntropyLoss()
        snapshots = []
        with SummaryWriter(f"runs/CNN/{session}/batch_{batch}") as writer:
            writer.add_text("settings", f"SGD, lr=0.001, momentum=0.9, batch={batch}, seed=4021, "
                            f"train={len(train)}, val={len(val)}, device={device}, 10 klas, 2 konwolucje")
            for epoch in range(6):
                if epoch:
                    metrics = {}
                    for phase, batches in [("train", loader), ("val", validation)]:
                        model.train(phase == "train")
                        start = perf_counter()
                        total_loss = correct = 0
                        with torch.set_grad_enabled(model.training):
                            for images, labels in batches:
                                labels = labels.to(device)
                                if model.training:
                                    optimizer.zero_grad()
                                scores = model(images.to(device).float() / 127.5 - 1)
                                loss = criterion(scores, labels)
                                if model.training:
                                    loss.backward()
                                    optimizer.step()
                                total_loss += loss.item() * len(labels)
                                correct += scores.argmax(1).eq(labels).sum().item()
                        metrics[f"seconds/{phase}"] = perf_counter() - start
                        metrics[f"loss/{phase}"] = total_loss / len(batches.dataset)
                        metrics[f"accuracy/{phase}"] = 100 * correct / len(batches.dataset)
                    for tag, value in metrics.items():
                        writer.add_scalar(tag, value, epoch)
                    rows.append(dict(batch=batch, epoch=epoch, **metrics))
                # Epoka 0 to stan przed pierwszą aktualizacją.
                weights = model.conv1.weight.detach().cpu().clone()
                snapshots.append(weights[0])
                writer.add_histogram("conv1/weights", weights, epoch)
                writer.add_histogram("conv1/bias", model.conv1.bias.detach().cpu(), epoch)
            history = torch.stack(snapshots)
            torch.save(history, OUT / f"filter_{batch}.pt")
            fig = heatmap(history)
            fig.savefig(OUT / f"filter_{batch}.png", dpi=120)
            writer.add_figure("conv1/filter_1", fig, global_step=5)
            print(session, batch, metrics, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "metrics.csv", index=False)


def largest_changes(history):
    rows = []
    for channel, color in enumerate("RGB"):
        before, after = history[0, channel], history[-1, channel]
        y, x = divmod((after - before).abs().argmax().item(), 5)
        rows.append([color, y + 1, x + 1, before[y, x].item(), after[y, x].item(),
                     (after - before)[y, x].item()])
    return pd.DataFrame(rows, columns=["Kanał", "Wiersz", "Kolumna", "Przed", "Po", "Zmiana"])
