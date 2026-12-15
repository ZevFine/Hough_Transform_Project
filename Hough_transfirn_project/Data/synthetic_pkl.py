from pathlib import Path
import pickle

import numpy as np
from skimage.io import imread


PROJECT_DIR = Path(__file__).resolve().parent.parent

IMAGE_DIR = PROJECT_DIR / "Synthetic_Data"
LABEL_DIR = PROJECT_DIR / "Line_Labels"
OUTPUT_DIR = PROJECT_DIR / "synthetic_pkl"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(
        path for path in IMAGE_DIR.iterdir()
        if path.is_file() and path.suffix.lower() == ".png"
    )

    processed = 0

    for image_path in image_paths:
        label_path = LABEL_DIR / f"{image_path.stem}.npz"

        if not label_path.exists():
            print(f"Skipping {image_path.name}: missing labels")
            continue

        image = imread(image_path, as_gray=True)
        image = (image < 0.5).astype(np.float32)

        with np.load(label_path) as labels:
            rhos = np.asarray(labels["rho"], dtype=np.float32).reshape(-1)
            thetas = np.asarray(labels["theta"], dtype=np.float32).reshape(-1)

        if len(rhos) != len(thetas):
            raise ValueError(f"Mismatched rho/theta labels: {image_path.name}")

        sample = {
            "filename": image_path.name,
            "image": image,
            "count": len(rhos),
            "rhos": rhos,
            "thetas": thetas
        }

        output_file = OUTPUT_DIR / f"{image_path.stem}.pkl"

        with open(output_file, "wb") as file:
            pickle.dump(sample, file, protocol=pickle.HIGHEST_PROTOCOL)

        processed += 1

    print(f"Images processed: {processed}")
    print(f"Individual pickle files saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()