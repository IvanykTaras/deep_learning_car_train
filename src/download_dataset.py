import kagglehub
from pathlib import Path
from dataclasses import dataclass
# from typing import TypedDict

@dataclass
class DatasetPaths:
    root: Path
    train: Path
    test: Path


def download_car_images_dataset() -> DatasetPaths:
    current_file_path = Path(__file__).parent.absolute()
    dataset_path = (current_file_path / "../data").resolve()

    was_dataset_downloaded = any(dataset_path.iterdir())

    if was_dataset_downloaded:
        print("Dataset already downloaded")

    else:
        downloaded_dataset_path = kagglehub.dataset_download(
            "jutrera/stanford-car-dataset-by-classes-folder",
            output_dir="./data"
        )

        print(f"Dataset downloaded to {downloaded_dataset_path}")

    return DatasetPaths(
        root = dataset_path,
        train = dataset_path / "car_data/car_data/train",
        test = dataset_path / "car_data/car_data/test",
    )

