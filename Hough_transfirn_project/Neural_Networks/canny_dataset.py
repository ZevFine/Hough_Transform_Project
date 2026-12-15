
import pickle
import torch
import numpy as np
import cv2

from pathlib import Path
from torch.utils.data import Dataset


class CannyDataset(Dataset):

    def __init__(self, padded_dir, canny_dir):

        self.padded_dir = Path(padded_dir)
        self.canny_dir = Path(canny_dir)

        self.files = sorted(self.padded_dir.glob("*.pkl"))

        # Keep only images with corresponding Canny targets
        self.files = [
            file for file in self.files
            if (self.canny_dir / f"{file.stem}.png").exists()
        ]

        print("Number of image pairs:", len(self.files))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):

        file_path = self.files[index]
        canny_path = self.canny_dir / f"{file_path.stem}.png"

        # Load original image
        with open(file_path, "rb") as f:
            data = pickle.load(f)

        image = np.asarray(data["img"])

        # Convert to grayscale
        if image.ndim == 3:
            if image.shape[0] in (1, 3, 4):
                image = np.moveaxis(image, 0, -1)

            if image.shape[-1] == 3:
                image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            elif image.shape[-1] == 4:
                image = cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)
            elif image.shape[-1] == 1:
                image = image[:, :, 0]

        # Convert original image to float
        image = image.astype(np.float32)

        if image.max() > 1:
            image /= 255.0

        # Load Canny target
        edges = cv2.imread(str(canny_path), cv2.IMREAD_GRAYSCALE)
        edges = (edges > 0).astype(np.float32)

        # Convert to tensors
        image = torch.from_numpy(image).unsqueeze(0)
        edges = torch.from_numpy(edges).unsqueeze(0)

        return image, edges


if __name__ == "__main__":

    PROJECT_DIR = Path(__file__).resolve().parent.parent

    dataset = CannyDataset(
        PROJECT_DIR / "Wire_Frame_Data" / "Padded",
        PROJECT_DIR / "Wire_Frame_Data" / "Canny"
    )

    image, edges = dataset[0]

    print("Image shape:", image.shape)
    print("Edges shape:", edges.shape)
    print("Image minimum:", image.min().item())
    print("Image maximum:", image.max().item())
    print("Edge values:", torch.unique(edges))
