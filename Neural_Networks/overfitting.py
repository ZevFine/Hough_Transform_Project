import os
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from skimage.draw import line
from skimage.transform import hough_line

here = os.path.dirname(os.path.abspath(__file__))
pkl_dir = os.path.join(here, "..", "Wire_Frame_Data", "pointlines")
hough_dir = os.path.join(here, "..", "Wire_Frame_Data", "hough")
os.makedirs(hough_dir, exist_ok=True)

CANVAS = 512
THETA = np.linspace(0, np.pi, 180, endpoint=False)
N_IMAGES = 10
EPOCHS = 1500
BATCH = 2
LR = 3e-4

device = ("cuda" if torch.cuda.is_available()
          else "mps" if torch.backends.mps.is_available() else "cpu")
print("Device:", device)


def load_pkl(name):
    with open(os.path.join(pkl_dir, name), "rb") as f:
        try:
            return pickle.load(f)
        except UnicodeDecodeError:
            f.seek(0)
            return pickle.load(f, encoding="latin1")


def get_target(name, d):
    # load the saved voting space, or build it from the annotated lines
    path = os.path.join(hough_dir, name.replace(".pkl", ".npy"))
    if os.path.exists(path):
        return np.load(path)
    points, lines = np.asarray(d["points"]), np.asarray(d["lines"])
    canvas = np.zeros((CANVAS, CANVAS), dtype=np.uint8)
    for i, j in lines:
        x1, y1 = points[i]
        x2, y2 = points[j]
        rr, cc = line(int(round(y1)), int(round(x1)), int(round(y2)), int(round(x2)))
        keep = (rr >= 0) & (rr < CANVAS) & (cc >= 0) & (cc < CANVAS)
        canvas[rr[keep], cc[keep]] = 1
    acc, _, _ = hough_line(canvas, theta=THETA)
    acc = acc.astype(np.uint16)
    np.save(path, acc)
    return acc


class HoughDataset(Dataset):
    def __init__(self, names):
        self.names = names
        self.items = []
        for name in names:
            d = load_pkl(name)
            img = np.asarray(d["img"], dtype=np.float32) / 255.0
            padded = np.zeros((CANVAS, CANVAS, 3), dtype=np.float32)
            h, w = img.shape[:2]
            padded[:min(h, CANVAS), :min(w, CANVAS)] = img[:CANVAS, :CANVAS]
            x = torch.from_numpy(padded).permute(2, 0, 1)
            y = torch.from_numpy(np.log1p(get_target(name, d).astype(np.float32)))[None]
            self.items.append((x, y))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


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


# data
names = sorted(n for n in os.listdir(pkl_dir) if n.endswith(".pkl"))[:N_IMAGES]
print("Loading", len(names), "images...")
dataset = HoughDataset(names)
loader = DataLoader(dataset, batch_size=BATCH, shuffle=True)

x0, y0 = dataset[0]
print("Input shape:", tuple(x0.shape), "| Target shape:", tuple(y0.shape))

# loss from just predicting the average target
all_y = torch.stack([dataset[i][1] for i in range(len(dataset))])
baseline = ((all_y - all_y.mean(dim=0, keepdim=True)) ** 2).mean().item()
print(f"Baseline loss: {baseline:.6f}")

# model
model = ImageToVotingSpace(out_shape=tuple(y0.shape[1:])).to(device)
with torch.no_grad():
    out = model(x0[None].to(device))
print("Output shape:", tuple(out.shape[1:]))

optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
loss_fn = nn.MSELoss()

# train
losses = []
for epoch in range(EPOCHS):
    model.train()
    total = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
        total += loss.item() * x.size(0)
    scheduler.step()
    losses.append(total / len(dataset))
    if epoch % 20 == 0 or epoch == EPOCHS - 1:
        print(f"epoch {epoch:3d}  loss {losses[-1]:.6f}")

# plots
model.eval()
plt.figure("Loss")
plt.plot(losses)
plt.axhline(baseline, color="red", linestyle="--", label="baseline")
plt.yscale("log")
plt.xlabel("epoch")
plt.ylabel("MSE loss")
plt.legend()

fig, axes = plt.subplots(3, 2, figsize=(10, 12), num="Prediction vs target")
for row in range(3):
    x, y = dataset[row]
    with torch.no_grad():
        pred = model(x[None].to(device))[0, 0].cpu().numpy()
    vmax = y[0].max().item()
    axes[row, 0].imshow(y[0], aspect="auto", cmap="hot", vmin=0, vmax=vmax)
    axes[row, 0].set_title(f"Target ({names[row]})")
    axes[row, 1].imshow(pred, aspect="auto", cmap="hot", vmin=0, vmax=vmax)
    axes[row, 1].set_title("Prediction")
plt.tight_layout()
plt.show()