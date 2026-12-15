
import numpy as np
from pathlib import Path
from skimage.io import imread
from skimage.transform import hough_line

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent

IMAGE_DIR = PROJECT_DIR / "Synthetic_Data"
HOUGH_DIR = PROJECT_DIR / "Hough"

NUM_IMAGES = 15000
THETA_BINS = 180
RHO_BINS = 1451

HOUGH_DIR.mkdir(parents=True, exist_ok=True)

theta_values = np.linspace(
    -np.pi / 2,
    np.pi / 2,
    THETA_BINS,
    endpoint=False
)

image_files = sorted(IMAGE_DIR.glob("*.png"))

if len(image_files) != NUM_IMAGES:
    raise ValueError(
        f"Expected {NUM_IMAGES} images, found {len(image_files)}"
    )

print("Generating Hough accumulators...")

for index, image_path in enumerate(image_files):

    image = imread(str(image_path), as_gray=True)

    binary_image = image < 0.5

    hspace, angles, distances = hough_line(
        binary_image,
        theta=theta_values
    )

    if hspace.shape[1] != THETA_BINS:
        raise ValueError(
            f"Unexpected theta dimension: {hspace.shape}"
        )

    if hspace.shape[0] < RHO_BINS:
        difference = RHO_BINS - hspace.shape[0]
        before = difference // 2
        after = difference - before

        hspace = np.pad(
            hspace,
            ((before, after), (0, 0)),
            mode="constant"
        )

    elif hspace.shape[0] > RHO_BINS:
        difference = hspace.shape[0] - RHO_BINS
        before = difference // 2

        hspace = hspace[
            before:before + RHO_BINS,
            :
        ]

    if hspace.shape != (RHO_BINS, THETA_BINS):
        raise ValueError(
            f"Incorrect Hough shape for {image_path.name}: "
            f"{hspace.shape}"
        )

    output_path = HOUGH_DIR / f"{image_path.stem}.npy"

    np.save(output_path, hspace)

    if (index + 1) % 500 == 0:
        print(f"Generated {index + 1}/{NUM_IMAGES}")

print("\nHough generation complete.")
print(f"Accumulators generated: {NUM_IMAGES}")
print(f"Accumulator dimensions: {RHO_BINS}x{THETA_BINS}")
