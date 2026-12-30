"""Porównanie kopii i augmentacji przy jednakowym budżecie treningu."""
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from .few_shot import prepare_data, split_data, train_trial
from .car_image_dataset import CarImageDataset

OUT = Path("output/augmentation")
SEEDS = [4021, 4022, 4023]
VARIANTS = ["3 oryginały", "3 + 2 kopie", "3 + 2 zmiany", "5 oryginałów"]


def samples(train, seed):
    shuffled = train.sample(frac=1, random_state=seed)
    originals = shuffled.groupby("class_name").head(3).assign(change="original")
    copies = originals.groupby("class_name").head(2).copy()
    augmented = copies.copy()
    augmented["change"] = copies.groupby("class_name").cumcount().map({0: "mirror", 1: "brighten"})
    return pd.concat([originals, copies]), pd.concat([originals, augmented])


def run_augmentation(name, make_model):
    train, val = split_data()
    classes = {label: i for i, label in enumerate(sorted(train.class_name.unique()))}
    assert set(train.image_path).isdisjoint(val.image_path)
    base = pd.read_csv(f"output/few_shot/{name}.csv", dtype={"shots": str})
    base = base[base.shots.isin(["3", "5"])].copy()
    assert len(base) == 6 and base.val_size.eq(len(val)).all() and base.epochs.eq(5).all()
    base["variant"] = base.shots.map({"3": VARIANTS[0], "5": VARIANTS[3]})

    trials = {}
    for seed in SEEDS:
        control, augmented = samples(train, seed)
        assert control.image_path.equals(augmented.image_path)
        trials[seed, VARIANTS[1]] = control
        trials[seed, VARIANTS[2]] = augmented
    rows = train_variants(name, make_model, classes, val, trials)
    result = pd.concat([base, pd.DataFrame(rows)], ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT / f"{name}.csv", index=False)
    return result


def train_variants(name, make_model, classes, val, trials):
    # Każdą wersję zdjęcia przetwarzamy raz. Kopie wskazują na ten sam indeks.
    keys = ["image_path", "change"]
    pool = pd.concat(trials.values()).drop_duplicates(keys).reset_index(drop=True)
    lookup = pd.MultiIndex.from_frame(pool[keys])
    table = pd.concat([pool, val.assign(change="original")], ignore_index=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(name, device, len(pool), "wersji treningowych,", len(val), "walidacyjnych", flush=True)
    dataset = prepare_data(table, classes, name, device)
    validation = Subset(dataset, range(len(pool), len(table)))
    loader = DataLoader(validation, batch_size=32)
    rows = []
    for (seed, variant), frame in trials.items():
        indices = lookup.get_indexer(pd.MultiIndex.from_frame(frame[keys]))
        assert indices.min() >= 0 and len(indices) == len(frame)
        row = train_trial(name, make_model, len(classes), Subset(dataset, indices.tolist()),
                          loader, device, 5, seed, 3)
        row["variant"] = variant
        rows.append(row)
        print(seed, variant, row["correct"], flush=True)
    return rows


SHEAR = ["Kopia C", "Pochylenie C"]
SHEAR_OUT = OUT / "shear"


def shear_samples(train, seed):
    _, augmented = samples(train, seed)
    third = augmented[augmented.change == "original"].groupby("class_name").tail(1)
    control = pd.concat([augmented, third])
    changed = pd.concat([augmented, third.assign(change="shear")])
    return control, changed


def run_shear(name, make_model):
    train, val = split_data()
    classes = {label: i for i, label in enumerate(sorted(train.class_name.unique()))}
    assert set(train.image_path).isdisjoint(val.image_path)
    trials = {}
    for seed in SEEDS:
        control, changed = shear_samples(train, seed)
        assert control.image_path.equals(changed.image_path)
        assert changed.groupby("class_name").size().eq(6).all()
        trials[seed, SHEAR[0]] = control
        trials[seed, SHEAR[1]] = changed
    result = pd.DataFrame(train_variants(name, make_model, classes, val, trials))
    SHEAR_OUT.mkdir(parents=True, exist_ok=True)
    result.to_csv(SHEAR_OUT / f"{name}.csv", index=False)
    return result


def preview():
    import matplotlib.pyplot as plt
    train, _ = split_data()
    _, frame = samples(train, SEEDS[0])
    label = frame.class_name.iloc[0]
    example = frame[frame.class_name == label]
    photos = CarImageDataset(example, {label: 0}, lambda image: image)
    fig, axes = plt.subplots(2, 2, figsize=(7, 5), layout="constrained")
    fig.suptitle(label)
    for ax, i, title in zip(axes.flat, [0, 3, 1, 4],
                            ["A • oryginał", "A • odbicie", "B • oryginał", "B • jasność +15%"]):
        ax.imshow(photos[i][0])
        ax.set_title(title)
        ax.axis("off")
    return fig


def summary(data):
    scores = data.pivot(index="variant", columns="seed", values="accuracy").loc[VARIANTS, SEEDS]
    scores["Średnia (%)"] = scores.mean(axis=1)
    scores["Δ wobec kopii (p.p.)"] = scores["Średnia (%)"] - scores.loc[VARIANTS[1], "Średnia (%)"]
    return scores.rename_axis(index="Wariant", columns=None).round(2)


def plot_augmentation(data, variants=VARIANTS):
    import matplotlib.pyplot as plt
    names = data.model.unique()
    fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    for i, variant in enumerate(variants):
        part = data[data.variant == variant]
        stats = part.groupby("model").accuracy.agg(["mean", "min", "max"]).loc[names]
        x = [j + (i - (len(variants) - 1) / 2) * 0.21 for j in range(len(names))]
        ax.bar(x, stats["mean"], width=0.18, label=variant,
               yerr=[stats["mean"] - stats["min"], stats["max"] - stats["mean"]],
               capsize=4, color=["#8695a9", "#d5892e", "#058579", "#4459b8"][i])
        for pos, row in zip(x, stats.itertuples()):
            ax.annotate(f"{row.mean:.2f}", (pos, row.max), xytext=(0, 6),
                        textcoords="offset points", ha="center", fontsize=9)
    ax.set_xticks(range(len(names)), names)
    ax.set_ylabel("Trafność na walidacji (%)")
    ax.set_title("Średnia z trzech losowań • kreski pokazują minimum i maksimum")
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)
    ax.margins(y=0.18)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=4)
    return fig


def compare_augmentation(folder=OUT, variants=VARIANTS):
    files = [folder / f"{name}.csv" for name in ("CNN", "TinyVGG", "ResNet18", "InceptionV3")]
    if not all(path.exists() for path in files):
        print("Do porównania potrzebne są wyniki augmentacji z czterech notebooków.")
        return
    fig = plot_augmentation(pd.concat([pd.read_csv(path) for path in files]), variants)
    fig.savefig(folder / "comparison.png", dpi=150)
    return fig


def preview_shear():
    import matplotlib.pyplot as plt
    train, _ = split_data()
    _, frame = shear_samples(train, SEEDS[0])
    label = "Tesla Model S Sedan 2012"
    example = frame[frame.class_name == label]
    photos = CarImageDataset(example, {label: 0}, lambda image: image)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    fig.suptitle(label)
    for ax, i, title in zip(axes, [2, 5], ["C • oryginał", "C • pochylenie o 6°"]):
        ax.imshow(photos[i][0])
        ax.set_title(title)
        ax.axis("off")
    return fig
