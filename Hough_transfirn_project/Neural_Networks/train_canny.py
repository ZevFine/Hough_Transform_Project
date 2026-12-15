import csv
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from canny_dataset import CannyDataset
from canny_net import CannyNet

ROOT = Path(__file__).resolve().parent.parent
BATCH = 4
EPOCHS = 10
LR = 1e-4
POS_WEIGHT = 10.0  # edge pixels are rare, so weight them up

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

runs = ROOT / "runs"
runs.mkdir(exist_ok=True)
n = 1
while (runs / f"canny_run_{n:03d}").exists():
    n += 1
run_dir = runs / f"canny_run_{n:03d}"
(run_dir / "composites").mkdir(parents=True)
print("device:", DEVICE, " saving to:", run_dir)

dataset = CannyDataset(ROOT / "Wire_Frame_Data" / "Padded", ROOT / "Wire_Frame_Data" / "Canny")

# 80% train, then the other 20% split in half for val/test
n_train = int(0.8 * len(dataset))
n_val = (len(dataset) - n_train) // 2
train_set, val_set, test_set = random_split(
    dataset, [n_train, n_val, len(dataset) - n_train - n_val],
    generator=torch.Generator().manual_seed(42))

train_loader = DataLoader(train_set, batch_size=BATCH, shuffle=True)
val_loader = DataLoader(val_set, batch_size=BATCH)
test_loader = DataLoader(test_set, batch_size=BATCH)
print(f"train {len(train_set)}  val {len(val_set)}  test {len(test_set)}")

model = CannyNet().to(DEVICE)
bce = nn.BCELoss(reduction="none")
opt = torch.optim.Adam(model.parameters(), lr=LR)


def weighted_loss(pred, edges):
    w = torch.where(edges > 0.5, POS_WEIGHT, 1.0)
    return (bce(pred, edges) * w).mean()


@torch.no_grad()
def evaluate(loader):
    model.eval()
    total, tp, fp, fn = 0.0, 0, 0, 0
    for images, edges in loader:
        images, edges = images.to(DEVICE), edges.to(DEVICE)
        pred = model(images)
        total += weighted_loss(pred, edges).item() * len(images)

        p, t = pred > 0.5, edges > 0.5
        tp += (p & t).sum().item()
        fp += (p & ~t).sum().item()
        fn += (~p & t).sum().item()

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    return total / len(loader.dataset), precision, recall, f1


@torch.no_grad()
def save_composite(epoch):
    # one val image: original, canny, prediction, overlay
    model.eval()
    image, edges = val_set[0]
    pred = (model(image[None].to(DEVICE)) > 0.5)[0, 0].cpu().numpy()

    orig = (image[0].numpy() * 255).clip(0, 255).astype(np.uint8)
    canny = (edges[0].numpy() * 255).clip(0, 255).astype(np.uint8)
    pred = pred.astype(np.uint8) * 255

    overlay = cv2.cvtColor(orig, cv2.COLOR_GRAY2BGR)
    overlay[pred > 0] = (0, 0, 255)

    panels = []
    for img, label in [(orig, "Original"), (canny, "OpenCV Canny"),
                       (pred, "CNN Prediction"), (overlay, "CNN Overlay")]:
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        cv2.putText(img, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        panels.append(img)

    grid = np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])])
    cv2.imwrite(str(run_dir / "composites" / f"epoch_{epoch:03d}.png"), grid)


with open(run_dir / "losses.csv", "w", newline="") as f:
    csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "train_prec", "train_rec",
                            "train_f1", "val_prec", "val_rec", "val_f1"])

best_val = float("inf")
train_hist, val_hist = [], []

for epoch in range(1, EPOCHS + 1):
    model.train()
    for images, edges in train_loader:
        images, edges = images.to(DEVICE), edges.to(DEVICE)
        opt.zero_grad()
        weighted_loss(model(images), edges).backward()
        opt.step()

    # metrics are computed in eval mode over the full train and val sets
    tr = evaluate(train_loader)
    va = evaluate(val_loader)
    train_hist.append(tr[0])
    val_hist.append(va[0])

    with open(run_dir / "losses.csv", "a", newline="") as f:
        csv.writer(f).writerow([epoch, *tr, *va])

    if va[0] < best_val:
        best_val = va[0]
        torch.save(model.state_dict(), run_dir / "best_model.pth")

    save_composite(epoch)
    print(f"epoch {epoch}/{EPOCHS}  train {tr[0]:.5f}  val {va[0]:.5f}  "
          f"train f1 {tr[3]:.3f}  val f1 {va[3]:.3f}", flush=True)

plt.figure(figsize=(8, 5))
plt.plot(range(1, EPOCHS + 1), train_hist, label="train")
plt.plot(range(1, EPOCHS + 1), val_hist, label="val")
plt.xlabel("epoch")
plt.ylabel("loss")
plt.legend()
plt.savefig(run_dir / "losses.png", dpi=200, bbox_inches="tight")

model.load_state_dict(torch.load(run_dir / "best_model.pth", map_location=DEVICE,
                                 weights_only=True))
loss, prec, rec, f1 = evaluate(test_loader)
print(f"test loss {loss:.5f}  precision {prec:.3f}  recall {rec:.3f}  f1 {f1:.3f}")

with open(run_dir / "test_results.txt", "w") as f:
    f.write(f"best val loss: {best_val:.5f}\ntest loss: {loss:.5f}\n"
            f"precision: {prec:.4f}\nrecall: {rec:.4f}\nf1: {f1:.4f}\n")