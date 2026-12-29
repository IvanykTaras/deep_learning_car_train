from PIL import Image
from torch.utils.data import Dataset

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
            image_tensor = self.transform(image.convert("RGB"))

        label = self.class_to_idx[row["class_name"]]
        return image_tensor, label