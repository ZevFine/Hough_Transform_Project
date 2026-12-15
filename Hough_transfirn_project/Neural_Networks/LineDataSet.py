
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from skimage.io import imread


PROJECT_DIR = Path(__file__).resolve().parents[1]
IMAGE_DIR = PROJECT_DIR / "Synthetic_Data"
LABEL_DIR = PROJECT_DIR / "Line_Labels"

MAX_LINES = 30


class LineDataset(Dataset):

    def __init__(self, split_file):
        self.split_file = Path(split_file)

        if not self.split_file.is_absolute():
            self.split_file = PROJECT_DIR / self.split_file

        with open(self.split_file, "r") as f:
            self.files = [line.strip() for line in f if line.strip()]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        filename = self.files[index]

        image = imread(IMAGE_DIR / filename, as_gray=True)
        image = (image < 0.5).astype(np.float32)

        label_path = LABEL_DIR / (Path(filename).stem + ".npz")

        with np.load(label_path) as labels:
            rho = labels["rho"].astype(np.float32)
            theta = labels["theta"].astype(np.float32)

        count = len(rho)

        if count < 1 or count > MAX_LINES:
            raise ValueError(
                f"{filename} has invalid line count: {count}"
            )

        if len(theta) != count:
            raise ValueError(f"Rho/theta mismatch in {filename}")

        rho = rho / 360.0
        theta = theta / np.pi

        rho_padded = np.zeros(MAX_LINES, dtype=np.float32)
        theta_padded = np.zeros(MAX_LINES, dtype=np.float32)

        rho_padded[:count] = rho
        theta_padded[:count] = theta

        image = torch.from_numpy(image).unsqueeze(0)

        return (
            image,
            torch.tensor(count - 1, dtype=torch.long),
            torch.from_numpy(rho_padded),
            torch.from_numpy(theta_padded)
        )
