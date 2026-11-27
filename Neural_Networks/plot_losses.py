import os
import csv
import matplotlib.pyplot as plt

from hough_core import run_dir

epochs, train_loss, val_loss = [], [], []
with open(os.path.join(run_dir, "losses.csv")) as f:
    for row in csv.DictReader(f):
        epochs.append(int(row["epoch"]))
        train_loss.append(float(row["train_loss"]))
        val_loss.append(float(row["val_loss"]))

plt.figure(figsize=(8, 5))
plt.plot(epochs, train_loss, label="train")
plt.plot(epochs, val_loss, label="validation")
plt.xlabel("epoch")
plt.ylabel("MSE loss (log1p votes)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(run_dir, "loss_curves.png"), dpi=150)
print("Saved loss_curves.png in", run_dir)