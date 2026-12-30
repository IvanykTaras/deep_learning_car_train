import pandas as pd
from PIL import Image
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
            image_tensor = self.transform(image.convert("RGB"))

        label = self.class_to_idx[row["class_name"]]
        return image_tensor, label
