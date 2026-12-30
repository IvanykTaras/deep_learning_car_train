from math import radians, tan
import pandas as pd
from PIL import Image, ImageEnhance, ImageOps
from torch.utils.data import Dataset

from .image_crop import crop_image


def build_image_table(directory, annotation_file, images_per_class=None, classes_sample_size=None):
    columns = ["file_name", "x_min", "y_min", "x_max", "y_max", "class_id"]
    annotations = pd.read_csv(annotation_file, names=columns, index_col="file_name")
    boxes = annotations.drop(columns="class_id").to_dict(orient="index")

    records = []
    folders = sorted(folder for folder in directory.iterdir() if folder.is_dir())
    for folder in folders[:classes_sample_size]:
        for path in sorted(folder.glob("*.jpg"))[:images_per_class]:
            records.append({
                "image_path": str(path),
                "class_name": folder.name,
                "box": boxes[path.name],
            })
    return pd.DataFrame(records)


class CarImageDataset(Dataset):
    def __init__(self, dataframe, class_to_idx, transform):
        self.dataframe = dataframe
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]

        with Image.open(row["image_path"]) as image:
            if "box" in row:
                image = crop_image(image, **row["box"])
            image = image.convert("RGB")
            change = row.get("change")
            if change == "mirror":
                image = ImageOps.mirror(image)
            elif change == "brighten":
                image = ImageEnhance.Brightness(image).enhance(1.15)
            elif change == "shear":
                # Ścinanie poziome wokół środka. Odbite brzegi zamiast czarnych klinów.
                width, height = image.size
                slope = tan(radians(6))
                margin = int(height * slope / 2) + 2
                padded = Image.new("RGB", (width + 2 * margin, height))
                padded.paste(image, (margin, 0))
                flipped = ImageOps.mirror(image)
                padded.paste(flipped, (margin - width, 0))
                padded.paste(flipped, (margin + width, 0))
                image = padded.transform(
                    image.size, Image.Transform.AFFINE,
                    (1, slope, margin - slope * height / 2, 0, 1, 0),
                    resample=Image.Resampling.BICUBIC,
                )
            image_tensor = self.transform(image)

        label = self.class_to_idx[row["class_name"]]
        return image_tensor, label
