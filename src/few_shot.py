"""Porównanie liczby przykładów treningowych na stałej walidacji."""
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms
from torchvision.models import Inception_V3_Weights, ResNet18_Weights, inception_v3, resnet18

from .car_image_dataset import CarImageDataset, build_image_table
from .download_dataset import download_car_images_dataset


ENCODERS = {
    "ResNet18": (resnet18, ResNet18_Weights.DEFAULT),
    "InceptionV3": (inception_v3, Inception_V3_Weights.DEFAULT),
}


def split_data():
    paths = download_car_images_dataset()
    table = build_image_table(paths.train, paths.root / "anno_train.csv")
    validation = table.groupby("class_name").sample(frac=0.2, random_state=4021)
    train = table.drop(validation.index).reset_index(drop=True)
    assert train.groupby("class_name").size().min() >= 10
    return train, validation.reset_index(drop=True)


def prepare_data(table, classes, name, device):
    # Zamrożona sieć oblicza cechy każdego zdjęcia tylko raz.
    if name in ENCODERS:
        build_encoder, weights = ENCODERS[name]
        encoder = build_encoder(weights=weights)
        feature_count = encoder.fc.in_features
        encoder.fc = nn.Identity()
        encoder.eval().to(device)
        transform = weights.transforms()
    else:
        size = 64 if name == "TinyVGG" else 256
        transform = transforms.Compose([transforms.Resize((size, size)), transforms.PILToTensor()])

    dataset = CarImageDataset(table, classes, transform)
    batches = DataLoader(dataset, batch_size=32)
    if name in ENCODERS:
        features = torch.empty(len(table), feature_count)
    else:
        features = torch.empty(len(table), 3, size, size, dtype=torch.uint8)
    start = 0
    with torch.no_grad():
        for images, _ in batches:
            if name in ENCODERS:
                images = encoder(images.to(device)).cpu()
            features[start:start + len(images)] = images
            start += len(images)
    labels = torch.tensor(table.class_name.map(classes).values, dtype=torch.long)
    return TensorDataset(features, labels)


def run_experiment(name, make_model, epochs=5):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    train, val = split_data()
    classes = {label: i for i, label in enumerate(sorted(train.class_name.unique()))}
    print(name, device, "Trening:", len(train), "Walidacja:", len(val), flush=True)
    start = perf_counter()
    dataset = prepare_data(pd.concat([train, val], ignore_index=True), classes, name, device)
    validation = torch.utils.data.Subset(dataset, range(len(train), len(dataset)))
    val_loader = DataLoader(validation, batch_size=32)
    print(f"Przygotowanie danych: {perf_counter() - start:.1f} s", flush=True)

    def inputs(batch):
        batch = batch.to(device)
        if name in ENCODERS:
            return batch
        return batch.float() / 127.5 - 1

    results = []
    folder = Path("output/few_shot")
    folder.mkdir(parents=True, exist_ok=True)
    for seed in [4021, 4022, 4023]:
        shuffled = train.sample(frac=1, random_state=seed)
        # Wszystkie powtórzenia pełnego zbioru byłyby identyczne.
        variants = [3, 5, 10]
        if seed == 4021:
            variants.append(None)
        for shots in variants:
            indices = train.index
            if shots is not None:
                indices = shuffled.groupby("class_name").head(shots).index
            subset = torch.utils.data.Subset(dataset, sorted(indices))
            loader = DataLoader(subset, batch_size=32, shuffle=True,
                                generator=torch.Generator().manual_seed(4021))
            torch.manual_seed(4021)
            model = make_model(len(classes)).to(device)
            if name == "CNN":
                optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
            else:
                optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            criterion = nn.CrossEntropyLoss()
            start = perf_counter()
            for epoch in range(epochs):
                model.train()
                for images, labels in loader:
                    optimizer.zero_grad()
                    loss = criterion(model(inputs(images)), labels.to(device))
                    loss.backward()
                    optimizer.step()
            if device.type == "mps":
                torch.mps.synchronize()
            seconds = perf_counter() - start
            model.eval()
            correct = 0
            loss_sum = 0
            with torch.no_grad():
                for images, labels in val_loader:
                    scores = model(inputs(images)).cpu()
                    correct += (scores.argmax(1) == labels).sum().item()
                    loss_sum += criterion(scores, labels).item() * len(labels)
            results.append({
                "model": name,
                "shots": shots or "pełny",
                "seed": seed,
                "images": len(indices),
                "epochs": epochs,
                "steps": epochs * len(loader),
                "seconds": seconds,
                "val_size": len(val),
                "val_loss": loss_sum / len(val),
                "correct": correct,
                "accuracy": 100 * correct / len(val),
            })
            pd.DataFrame(results).to_csv(folder / f"{name}.csv", index=False)
            print(seed, shots or "pełny", correct, f"{seconds:.1f} s", flush=True)
    return pd.DataFrame(results)


def plot_results(results):
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
    order = ["3", "5", "10", "pełny"]
    for name, rows in results.groupby("model"):
        scores = rows.groupby(rows.shots.astype(str)).accuracy.agg(["mean", "min", "max"]).reindex(order)
        errors = [scores["mean"] - scores["min"], scores["max"] - scores["mean"]]
        axis.errorbar(order, scores["mean"], yerr=errors, marker="o", capsize=5, label=name)
    axis.set_xlabel("Zdjęcia na klasę w treningu")
    axis.set_ylabel("Trafność na walidacji (%)")
    axis.set_title("Średnia i zakres wyników z 3 losowań • pełny zbiór: 1 próba")
    axis.set_ylim(bottom=0)
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    return fig


def compare_models():
    files = [Path("output/few_shot") / f"{name}.csv" for name in ("CNN", "TinyVGG", *ENCODERS)]
    if all(path.exists() for path in files):
        frames = [pd.read_csv(path) for path in files]
        if all(len(frame) == 10 for frame in frames):
            fig = plot_results(pd.concat(frames, ignore_index=True))
            fig.savefig("output/few_shot/comparison.png", dpi=150)
            return fig
    print("Wspólny wykres pojawi się po zakończeniu eksperymentów w czterech notebookach.")
