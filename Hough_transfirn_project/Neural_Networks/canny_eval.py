
import csv
import pickle
from pathlib import Path

import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from canny_net import CannyNet


ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "Wire_Frame_Data" / "Padded"
MODEL_PATH = ROOT / "runs" / "canny_run_001" / "best_model.pth"
OUTPUT_DIR = ROOT / "canny_comparison"

CANNY_LOW = 50
CANNY_HIGH = 150

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)

model = CannyNet().to(DEVICE)
checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

files = sorted(DATA_DIR.glob("*.pkl"))
results = []

total = np.zeros(4, dtype=np.int64)
pixel_count = 0


with torch.no_grad():

    for i, path in enumerate(files):

        with open(path, "rb") as f:
            data = pickle.load(f)

        image = np.asarray(data["img"], dtype=np.float32)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        image = image / 255.0 if image.max() > 1 else image

        canny = cv2.Canny(
            (image * 255).astype(np.uint8),
            CANNY_LOW,
            CANNY_HIGH
        )
        canny = (canny > 0)

        image_tensor = torch.from_numpy(image).float()
        image_tensor = image_tensor.unsqueeze(0).unsqueeze(0).to(DEVICE)

        prediction = model(image_tensor)
        prediction = (prediction > 0.5)[0, 0].cpu().numpy()

        reference = canny

        tp = np.sum(reference & prediction)
        tn = np.sum(~reference & ~prediction)
        fp = np.sum(~reference & prediction)
        fn = np.sum(reference & ~prediction)

        mse = np.mean((reference.astype(float) - prediction.astype(float)) ** 2)
        mae = mse
        psnr = float("inf") if mse == 0 else 10 * np.log10(1 / mse)

        accuracy = (tp + tn) / (tp + tn + fp + fn)
        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        specificity = tn / (tn + fp) if tn + fp else 0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
        iou = tp / (tp + fp + fn) if tp + fp + fn else 0

        results.append({
            "image": path.stem,
            "MSE": mse,
            "MAE": mae,
            "PSNR": psnr,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "Specificity": specificity,
            "F1": f1,
            "IoU": iou
        })

        total += [tp, tn, fp, fn]
        pixel_count += reference.size

        fig, axes = plt.subplots(1, 4, figsize=(15, 4))

        axes[0].imshow(image, cmap="gray")
        axes[0].set_title("Original")

        axes[1].imshow(canny, cmap="gray")
        axes[1].set_title("OpenCV Canny")

        axes[2].imshow(prediction, cmap="gray")
        axes[2].set_title("Canny Network")

        axes[3].imshow(np.abs(reference.astype(float) - prediction.astype(float)), cmap="gray")
        axes[3].set_title("Difference")

        for ax in axes:
            ax.axis("off")

        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f"{path.stem}.png", dpi=150)
        plt.close()

        if (i + 1) % 100 == 0:
            print(f"Processed {i + 1}/{len(files)}")


with open(OUTPUT_DIR / "image_metrics.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)


tp, tn, fp, fn = total

mse = (fp + fn) / pixel_count
mae = mse
psnr = float("inf") if mse == 0 else 10 * np.log10(1 / mse)

accuracy = (tp + tn) / pixel_count
precision = tp / (tp + fp) if tp + fp else 0
recall = tp / (tp + fn) if tp + fn else 0
specificity = tn / (tn + fp) if tn + fp else 0
f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
iou = tp / (tp + fp + fn) if tp + fp + fn else 0

summary = {
    "MSE": mse,
    "MAE": mae,
    "PSNR": psnr,
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "Specificity": specificity,
    "F1": f1,
    "IoU": iou
}

with open(OUTPUT_DIR / "summary_metrics.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Metric", "Result"])

    for key, value in summary.items():
        writer.writerow([key, value])


print("\nImages evaluated:", len(results))

for key, value in summary.items():
    print(f"{key:<18} {value:.6f}")

print("\nSaved to:", OUTPUT_DIR)
