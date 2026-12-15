
import pickle
import cv2
import numpy as np
from pathlib import Path

# Project directories
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "Wire_Frame_Data" / "Padded"
OUTPUT_DIR = PROJECT_DIR / "Wire_Frame_Data" / "Canny"

# Canny parameters
CANNY_LOW = 100
CANNY_HIGH = 200

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

files = sorted(DATA_DIR.glob("*.pkl"))

print(f"Found {len(files)} pickle files")

for i, file_path in enumerate(files, start=1):

    # Load pickle
    with open(file_path, "rb") as f:
        data = pickle.load(f)

    image = np.asarray(data["img"])

    # Convert image to grayscale
    if image.ndim == 3:
        if image.shape[0] in (1, 3, 4):
            image = np.moveaxis(image, 0, -1)

        if image.shape[-1] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        elif image.shape[-1] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)
        elif image.shape[-1] == 1:
            image = image[:, :, 0]

    # Convert to uint8
    if image.dtype != np.uint8:
        if image.max() <= 1.0:
            image = image * 255.0

        image = np.clip(image, 0, 255).astype(np.uint8)

    # Run Canny
    edges = cv2.Canny(image, CANNY_LOW, CANNY_HIGH)

    # Save binary edge map
    output_path = OUTPUT_DIR / f"{file_path.stem}.png"
    cv2.imwrite(str(output_path), edges)

    if i % 100 == 0 or i == len(files):
        print(f"Processed {i}/{len(files)}")

print("\nFinished!")
print(f"Saved {len(files)} edge maps to:")
print(OUTPUT_DIR)
