"""Trening i klasyfikacja bez uruchamiania notebooków."""
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from .bot_models import Net, TinyVGG
from .few_shot import ENCODERS, prepare_data, split_data

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "bot"
MODELS = {"inception": "InceptionV3", "resnet": "ResNet18", "vgg": "TinyVGG", "cnn": "CNN"}


def checkpoint(key):
    return OUT / f"{MODELS[key]}.pt"


def load(key):
    return torch.load(checkpoint(key), map_location="cpu", weights_only=True)


def classifier(name, count):
    if name in ENCODERS:
        return nn.Linear(2048 if name == "InceptionV3" else 512, count)
    return (Net if name == "CNN" else TinyVGG)(count)


def train(key, progress=print, epochs=5):
    name = MODELS[key]
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    progress(f"{name} • przygotowanie zdjęć")
    train_df, val = split_data()
    classes = sorted(train_df.class_name.unique().tolist())
    mapping = {label: i for i, label in enumerate(classes)}
    table = pd.concat([train_df, val], ignore_index=True)
    data = prepare_data(table, mapping, name, device)
    training = DataLoader(Subset(data, range(len(train_df))), batch_size=32, shuffle=True,
                          generator=torch.Generator().manual_seed(4021))
    validation = DataLoader(Subset(data, range(len(train_df), len(data))), batch_size=32)

    def inputs(x):
        x = x.to(device)
        return x if name in ENCODERS else x.float() / 127.5 - 1

    torch.manual_seed(4021)
    model = classifier(name, len(classes)).to(device)
    if name == "CNN":
        optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        progress(f"{name} • epoka {epoch + 1}/{epochs}")
        model.train()
        for x, y in training:
            optimizer.zero_grad()
            loss = criterion(model(inputs(x)), y.to(device))
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        correct = sum((model(inputs(x)).argmax(1).cpu() == y).sum().item() for x, y in validation)
    accuracy = 100 * correct / len(val)
    OUT.mkdir(exist_ok=True, parents=True)
    # Dopiero kompletny zapis może zastąpić poprzedni model.
    with NamedTemporaryFile(dir=OUT, suffix=".pt", delete=False) as file:
        tmp = Path(file.name)
    try:
        torch.save(dict(model=name, classes=classes, state=model.cpu().state_dict(),
                        accuracy=accuracy, epochs=epochs, val_size=len(val)), tmp)
        tmp.replace(checkpoint(key))
    finally:
        tmp.unlink(missing_ok=True)
    return f"{name} • {len(classes)} klas • walidacja {accuracy:.2f}% ({correct}/{len(val)})"


@torch.inference_mode()
def predict(key, raw):
    with Image.open(BytesIO(raw), formats=["JPEG", "PNG", "WEBP"]) as image:
        if image.width * image.height > 20_000_000:
            raise ValueError("Za duży obraz")
        image = ImageOps.exif_transpose(image).convert("RGB")
    saved = load(key)
    name, classes = saved["model"], saved["classes"]
    model = classifier(name, len(classes))
    model.load_state_dict(saved["state"])
    model.eval()
    if name in ENCODERS:
        factory, weights = ENCODERS[name]
        encoder = factory(weights=weights)
        encoder.fc = nn.Identity()
        x = encoder.eval()(weights.transforms()(image).unsqueeze(0))
    else:
        size = 64 if name == "TinyVGG" else 256
        x = transforms.ToTensor()(transforms.Resize((size, size))(image)).unsqueeze(0) * 2 - 1
    scores, ids = model(x)[0].softmax(0).topk(min(3, len(classes)))
    return [(classes[i], float(score)) for i, score in zip(ids.tolist(), scores)]


def brand(label):
    for make in ("AM General", "Aston Martin", "Land Rover"):
        if label.startswith(make + " "):
            return make
    return label.split()[0]
