
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent

IMAGE_DIR = PROJECT_DIR / "Synthetic_Data"
LABEL_DIR = PROJECT_DIR / "Line_Labels"

NUM_IMAGES = 15000
IMAGE_SIZE = 512
MAX_LINES = 30
SEED = 5100

IMAGE_DIR.mkdir(parents=True, exist_ok=True)
LABEL_DIR.mkdir(parents=True, exist_ok=True)

np.random.seed(SEED)

counts = np.zeros(NUM_IMAGES, dtype=np.int64)
rhos = np.zeros((NUM_IMAGES, MAX_LINES), dtype=np.float32)
thetas = np.zeros((NUM_IMAGES, MAX_LINES), dtype=np.float32)

fig = plt.figure(figsize=(5.12, 5.12), dpi=100)
ax = fig.add_axes([0, 0, 1, 1])

print("Generating synthetic images...")

for image_id in range(NUM_IMAGES):

    ax.clear()
    ax.set_xlim(0, IMAGE_SIZE)
    ax.set_ylim(IMAGE_SIZE, 0)
    ax.set_axis_off()
    ax.set_facecolor("white")

    num_lines = np.random.randint(1, MAX_LINES + 1)

    sample_rhos = []
    sample_thetas = []

    for _ in range(num_lines):

        theta = np.random.uniform(0, np.pi)

        rho_limit = (
            0.9
            * (IMAGE_SIZE / 2)
            * (abs(np.cos(theta)) + abs(np.sin(theta)))
        )

        rho = np.random.uniform(-rho_limit, rho_limit)

        x0 = IMAGE_SIZE / 2 + rho * np.cos(theta)
        y0 = IMAGE_SIZE / 2 + rho * np.sin(theta)

        dx = -np.sin(theta)
        dy = np.cos(theta)

        x1 = x0 - 1000 * dx
        y1 = y0 - 1000 * dy

        x2 = x0 + 1000 * dx
        y2 = y0 + 1000 * dy

        ax.plot(
            [x1, x2],
            [y1, y2],
            color="black",
            linewidth=1.0,
            antialiased=True
        )

        sample_rhos.append(rho)
        sample_thetas.append(theta)

    order = np.lexsort((sample_rhos, sample_thetas))

    sample_rhos = np.asarray(
        sample_rhos, dtype=np.float32
    )[order]

    sample_thetas = np.asarray(
        sample_thetas, dtype=np.float32
    )[order]

    counts[image_id] = num_lines
    rhos[image_id, :num_lines] = sample_rhos
    thetas[image_id, :num_lines] = sample_thetas

    filename = f"{image_id:05d}"

    output_path = IMAGE_DIR / f"{filename}.png"

    fig.savefig(
        output_path,
        dpi=100,
        facecolor="white",
        edgecolor="white"
    )

    label_path = LABEL_DIR / f"{filename}.npz"

    np.savez_compressed(
        label_path,
        count=np.asarray(num_lines, dtype=np.int64),
        rho=sample_rhos,
        theta=sample_thetas
    )

    if (image_id + 1) % 500 == 0:
        print(f"Generated {image_id + 1}/{NUM_IMAGES}")

plt.close(fig)

np.savez_compressed(
    SCRIPT_DIR / "line_labels.npz",
    counts=counts,
    rhos=rhos,
    thetas=thetas
)

print("\nSynthetic dataset complete.")
print(f"Images generated: {NUM_IMAGES}")
print(f"Image dimensions: {IMAGE_SIZE}x{IMAGE_SIZE}")
print(f"Maximum lines: {MAX_LINES}")
print(f"Images saved to: {IMAGE_DIR}")
print(f"Individual labels saved to: {LABEL_DIR}")
print(f"Combined labels saved to: {SCRIPT_DIR / 'line_labels.npz'}")
