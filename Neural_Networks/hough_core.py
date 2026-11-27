import os
import csv
import time
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from skimage.transform import hough_line, hough_line_peaks


here = os.path.dirname(os.path.abspath(__file__))
pkl_dir = os.path.join(here, "..", "Wire_Frame_Data", "pointlines")
hough_dir = os.path.join(here, "..", "Wire_Frame_Data", "hough")
run_dir = os.path.join(here, "runs", "run_01")
os.makedirs(run_dir, exist_ok=True)

CANVAS = 512
EPOCHS = 2
BATCH = 8
LR = 3e-4
SNAPSHOT_EVERY = 5
NUM_WORKERS = 4
SEED = 5100

torch.manual_seed(SEED)
np.random.seed(SEED)


#Checks for a GPU
device = ("cuda" if torch.cuda.is_available()
          else "mps" if torch.backends.mps.is_available() else "cpu")


def read_split(name):
    with open(os.path.join(here, "..", "Data", f"{name}.txt")) as f:
        return [line.strip() for line in f if line.strip()]


def load_pkl(name):
    with open(os.path.join(pkl_dir, name), "rb") as f:
        try:
            return pickle.load(f)
        except UnicodeDecodeError:
            f.seek(0)
            return pickle.load(f, encoding="latin1")
        


class HoughDataset(Dataset):
    def __init__(self, names):
        self.names = names

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        d = load_pkl(name)

        img = np.asarray(d["img"], dtype=np.float32) / 255.0
        h, w = img.shape[:2]
        canvas = np.zeros((CANVAS, CANVAS, 3), dtype=np.float32)
        canvas[:min(h, CANVAS), :min(w, CANVAS)] = img[:CANVAS, :CANVAS]
        x = torch.from_numpy(canvas).permute(2, 0, 1)           

        acc = np.load(os.path.join(hough_dir, name.replace(".pkl", ".npy")))
        y = torch.from_numpy(np.log1p(acc.astype(np.float32)))[None]   
        return x, y
    



def block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1), nn.GroupNorm(8, c_out), nn.ReLU(),
        nn.Conv2d(c_out, c_out, 3, padding=1), nn.GroupNorm(8, c_out), nn.ReLU(),
    )


class ImageToVotingSpace(nn.Module):
    def __init__(self, out_shape):
        super().__init__()
        self.out_shape = out_shape
        self.enc1 = block(3, 16)
        self.enc2 = block(16, 32)
        self.enc3 = block(32, 64)
        self.enc4 = block(64, 128)
        self.pool = nn.MaxPool2d(2)
        self.mix = nn.Sequential(
            nn.Conv2d(128, 128, 3, padding=2, dilation=2), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=4, dilation=4), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=8, dilation=8), nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 1, 1),
        )

    def forward(self, x):
        x = self.enc1(x)
        x = self.enc2(self.pool(x))
        x = self.enc3(self.pool(x))
        x = self.enc4(self.pool(x))
        x = self.mix(x)
        x = self.head(x)
        x = F.interpolate(x, size=self.out_shape, mode="bilinear", align_corners=False)
        return F.softplus(x)
    


_, ANGLES, DISTS = hough_line(np.zeros((CANVAS, CANVAS), dtype=np.uint8),
                              theta=np.linspace(0, np.pi, 180, endpoint=False))


def lines_from_voting_space(pred, num_peaks=40, threshold_frac=0.3):
    acc = np.expm1(pred)                             
    _, angles, dists = hough_line_peaks(acc, ANGLES, DISTS,
                                        num_peaks=num_peaks,
                                        threshold=threshold_frac * acc.max())
    return list(zip(dists, angles))                


def draw_hough_line(ax, rho, theta, **kwargs):
    x0, y0 = rho * np.cos(theta), rho * np.sin(theta)
    dx, dy = -np.sin(theta), np.cos(theta)
    ax.plot([x0 - 1000 * dx, x0 + 1000 * dx],
            [y0 - 1000 * dy, y0 + 1000 * dy], **kwargs)


def save_snapshot(epoch, img, target, pred, points, lines):
    img = img.permute(1, 2, 0).numpy()
    pred_lines = lines_from_voting_space(pred)
    vmax = target.max()

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    axes[0].imshow(img)
    for i, j in lines:
        axes[0].plot([points[i][0], points[j][0]], [points[i][1], points[j][1]],
                     color="lime", linewidth=2)
    axes[0].set_title("Annotated lines")

    axes[1].imshow(target, aspect="auto", cmap="hot", vmin=0, vmax=vmax)
    axes[1].set_title("Target voting space")

    axes[2].imshow(pred, aspect="auto", cmap="hot", vmin=0, vmax=vmax)
    axes[2].set_title(f"Prediction (epoch {epoch})")

    axes[3].imshow(img)
    for rho, theta in pred_lines:
        draw_hough_line(axes[3], rho, theta, color="red", linewidth=1.5)
    axes[3].set_title(f"Predicted lines ({len(pred_lines)})")

    for ax in (axes[0], axes[3]):        
        ax.set_xlim(0, CANVAS)
        ax.set_ylim(CANVAS, 0)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, f"epoch_{epoch:03d}.png"), dpi=100)
    plt.close(fig)