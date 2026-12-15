
import numpy as np
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
IMAGE_DIR = PROJECT_DIR / "Synthetic_Data"

Train = 12000
Validation = 1500
Test = 1500

NUM_IMAGES = Train + Validation + Test

files = sorted(
    file.name for file in IMAGE_DIR.glob("*.png")
)

if len(files) != NUM_IMAGES:
    raise ValueError(
        f"Expected {NUM_IMAGES} images, found {len(files)}"
    )

np.random.seed(5100)
np.random.shuffle(files)

train_files = files[:Train]

val_files = files[
    Train:Train + Validation
]

test_files = files[
    Train + Validation:
]

(SCRIPT_DIR / "train.txt").write_text(
    "\n".join(train_files) + "\n"
)

(SCRIPT_DIR / "val.txt").write_text(
    "\n".join(val_files) + "\n"
)

(SCRIPT_DIR / "test.txt").write_text(
    "\n".join(test_files) + "\n"
)

print("Dataset splits complete.")
print(f"Training images:   {len(train_files)}")
print(f"Validation images: {len(val_files)}")
print(f"Testing images:    {len(test_files)}")
print(f"Total images:      {len(files)}")
