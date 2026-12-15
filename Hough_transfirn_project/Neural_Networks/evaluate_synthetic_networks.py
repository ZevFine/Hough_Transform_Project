import csv
import pickle
from pathlib import Path
 
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
 
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "synthetic_pkl"
RUNS_DIR = ROOT / "runs"
OUT_DIR = RUNS_DIR / "evaluation_three_networks"
MAX_LINES = 30
RHO_SCALE = 360.0
BATCH = 8
SEED = 5100
 
torch.manual_seed(SEED)
np.random.seed(SEED)
 
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")
 
 
# attribute names below have to match the saved checkpoints, don't rename them
class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2))
 
    def forward(self, x):
        return self.block(x)
 
 
class LineCountNet(nn.Module):
    def __init__(self, max_lines=30):
        super().__init__()
        self.features = nn.Sequential(ConvBlock(1, 32), ConvBlock(32, 64),
                                      ConvBlock(64, 128), ConvBlock(128, 256))
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 16, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, max_lines))
 
    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))
 
 
class ResBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(8, cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(8, cout)
        if cin != cout:
            self.shortcut = nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False),
                                          nn.GroupNorm(8, cout))
        else:
            self.shortcut = nn.Identity()
        self.pool = nn.MaxPool2d(2)
 
    def forward(self, x):
        res = self.shortcut(x)
        x = torch.relu(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        return self.pool(torch.relu(x + res))
 
 
def res_features():
    return nn.Sequential(ResBlock(1, 32), ResBlock(32, 64), ResBlock(64, 128), ResBlock(128, 256))
 
 
class RhoNet(nn.Module):
    def __init__(self, max_lines=30, emb=32):
        super().__init__()
        self.features = res_features()
        self.pool = nn.AdaptiveAvgPool2d((8, 8))
        self.count_embedding = nn.Embedding(max_lines + 1, emb)
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 64 + emb, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(512, max_lines))
 
    def forward(self, images, counts):
        f = self.pool(self.features(images)).flatten(1)
        return self.regressor(torch.cat((f, self.count_embedding(counts)), 1))
 
 
class ThetaNet(nn.Module):
    def __init__(self, max_lines=30, emb=32):
        super().__init__()
        self.max_lines = max_lines
        self.features = res_features()
        self.pool = nn.AdaptiveAvgPool2d((8, 8))
        self.count_embedding = nn.Embedding(max_lines + 1, emb)
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 64 + emb + max_lines, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(512, max_lines * 2))
 
    def forward(self, images, counts, rhos):
        f = self.pool(self.features(images)).flatten(1)
        f = torch.cat((f, self.count_embedding(counts), rhos), 1)
        return self.regressor(f).view(-1, self.max_lines, 2)
 
 
def load_state(model, path):
    model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    model.eval()
    return model
 
 
def newest_checkpoint(patterns):
    found = [p for pat in patterns for p in RUNS_DIR.glob(pat) if p.name == "best_model.pth"]
    if not found:
        raise FileNotFoundError(f"no checkpoint in {RUNS_DIR} for {patterns}")
    return max(found, key=lambda p: p.stat().st_mtime)
 
 
def theta_to_radians(v):
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    top = np.abs(v).max() if len(v) else 0.0
    if top > 2 * np.pi + 0.1:    # degrees
        v = np.radians(v)
    elif top <= 1.01:            # normalised
        v = v * np.pi
    return np.mod(v, np.pi)
 
 
class SyntheticDataset(Dataset):
    def __init__(self, data_dir):
        self.files = sorted(data_dir.glob("*.pkl"))
        if not self.files:
            raise FileNotFoundError(f"no pickles in {data_dir}")
 
    def __len__(self):
        return len(self.files)
 
    def __getitem__(self, i):
        with open(self.files[i], "rb") as f:
            s = pickle.load(f)
 
        image = np.asarray(s["image"], dtype=np.float32)
        count = int(s["count"])
        rhos = np.asarray(s["rhos"], dtype=np.float32).reshape(-1)
        thetas = theta_to_radians(s["thetas"])
        assert image.shape == (512, 512), f"{self.files[i].name}: bad image shape"
        assert 1 <= count <= MAX_LINES and len(rhos) == len(thetas) == count, \
            f"{self.files[i].name}: bad labels"
 
        order = np.argsort(rhos)
        if image.max() > 1:
            image /= 255.0
        return (torch.from_numpy(image)[None], torch.tensor(count),
                torch.from_numpy(rhos[order] / RHO_SCALE),
                torch.from_numpy(thetas[order].astype(np.float32)), self.files[i].stem)
 
 
def collate(batch):
    images, counts, rhos, thetas, names = zip(*batch)
    pr = torch.zeros(len(batch), MAX_LINES)
    pt = torch.zeros(len(batch), MAX_LINES)
    for i, (r, t) in enumerate(zip(rhos, thetas)):
        pr[i, :len(r)] = r
        pt[i, :len(t)] = t
    return torch.stack(images), torch.stack(counts), pr, pt, names
 
 
def angle_diff_deg(a, b):
    d = np.abs(a - b) % 180
    return np.minimum(d, 180 - d)
 
 
def draw_lines(ax, rhos, thetas, color, linewidth=1.5):
    for r, t in zip(rhos, thetas):
        x0, y0 = 256 + r * np.cos(t), 256 + r * np.sin(t)
        dx, dy = -np.sin(t), np.cos(t)
        ax.plot([x0 - 1000 * dx, x0 + 1000 * dx], [y0 - 1000 * dy, y0 + 1000 * dy],
                color=color, linewidth=linewidth)
 
 
def summarize(rho_err, theta_err, count_acc, n_images):
    m = {"images_evaluated": n_images, "count_accuracy_percent": count_acc}
    for name, err, unit, cuts in (("rho", rho_err, "px", (5, 10, 15)),
                                  ("theta", theta_err, "deg", (1, 2, 5, 10))):
        m[f"{name}_mae_{unit}"] = err.mean()
        m[f"{name}_rmse_{unit}"] = np.sqrt((err ** 2).mean())
        m[f"{name}_median_{unit}"] = np.median(err)
        for c in cuts:
            m[f"{name}_within_{c}{unit}_percent"] = 100 * (err <= c).mean()
    return m
 
 
def main():
    comp_dir = OUT_DIR / "best_composites"
    comp_dir.mkdir(parents=True, exist_ok=True)
 
    count_net = load_state(LineCountNet(MAX_LINES).to(DEVICE), newest_checkpoint(
        ["line_count_run_*/best_model.pth", "linecount_run_*/best_model.pth",
         "count_run_*/best_model.pth"]))
    rho_net = load_state(RhoNet(MAX_LINES).to(DEVICE),
                         newest_checkpoint(["rho_run_*/best_model.pth"]))
    theta_net = load_state(ThetaNet(MAX_LINES).to(DEVICE),
                           newest_checkpoint(["theta_run_*/best_model.pth"]))
 
    dataset = SyntheticDataset(DATA_DIR)
    loader = DataLoader(dataset, batch_size=BATCH, collate_fn=collate)
 
    n_true_all, n_pred_all, rho_err, theta_err, records = [], [], [], [], []
 
    with torch.no_grad():
        for b, (images, counts, true_rhos, true_thetas, names) in enumerate(loader, 1):
            images = images.to(DEVICE)
            n_t = (count_net(images).argmax(1) + 1).clamp(1, MAX_LINES)
            rho_out = rho_net(images, n_t).clamp(-1.5, 1.5)
            th_out = theta_net(images, n_t, rho_out)
            # outputs are (sin 2t, cos 2t)
            theta = torch.remainder(0.5 * torch.atan2(th_out[..., 0], th_out[..., 1]), np.pi)
 
            for i, name in enumerate(names):
                nt, npred = int(counts[i]), int(n_t[i])
                p_rho = rho_out[i, :npred].cpu().numpy() * RHO_SCALE
                p_th = theta[i, :npred].cpu().numpy()
                g_rho = true_rhos[i, :nt].numpy() * RHO_SCALE
                g_th = true_thetas[i, :nt].numpy()
 
                # compare the first min(nt, npred) lines, both are sorted by rho
                k = min(nt, npred)
                re = np.abs(p_rho[:k] - g_rho[:k])
                te = angle_diff_deg(np.degrees(p_th[:k]), np.degrees(g_th[:k]))
                rho_err += re.tolist()
                theta_err += te.tolist()
                n_true_all.append(nt)
                n_pred_all.append(npred)
 
                records.append(dict(name=name, image=images[i, 0].cpu().numpy(),
                                    nt=nt, npred=npred, g_rho=g_rho, g_th=g_th,
                                    p_rho=p_rho, p_th=p_th,
                                    rho_mae=re.mean(), theta_mae=te.mean()))
 
            if b % 100 == 0:
                print(f"{min(b * BATCH, len(dataset))}/{len(dataset)}", flush=True)
 
    acc = 100 * np.mean(np.array(n_true_all) == np.array(n_pred_all))
    m = summarize(np.array(rho_err), np.array(theta_err), acc, len(dataset))
    for k, v in m.items():
        print(f"{k}: {v:.3f}")
 
    with open(OUT_DIR / "metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        w.writerows(m.items())
 
    # best example for each true line count
    rows = []
    for n in range(1, MAX_LINES + 1):
        cands = [r for r in records if r["nt"] == n]
        if not cands:
            print("no samples with", n, "lines")
            continue
        r = min(cands, key=lambda r: (r["npred"] != n, abs(r["npred"] - n),
                                      r["rho_mae"] / RHO_SCALE + r["theta_mae"] / 180))
 
        fig, ax = plt.subplots(1, 3, figsize=(18, 6))
        ax[0].imshow(r["image"], cmap="gray", vmin=0, vmax=1)
        ax[0].set_title(f"input ({n} lines)")
        ax[1].imshow(r["image"], cmap="gray", vmin=0, vmax=1)
        draw_lines(ax[1], r["g_rho"], r["g_th"], "lime", 2.0)
        draw_lines(ax[1], r["p_rho"], r["p_th"], "red", 1.5)
        ax[1].set_title("truth (green) / prediction (red)")
        for a in ax[:2]:
            a.set_xlim(-0.5, 511.5)  # long lines would stretch the axes otherwise
            a.set_ylim(511.5, -0.5)
            a.axis("off")
        ax[2].scatter(np.degrees(r["g_th"]), r["g_rho"], label="truth", s=28)
        ax[2].scatter(np.degrees(r["p_th"]), r["p_rho"], label="prediction", marker="x", s=34)
        ax[2].set(xlim=(0, 180), xlabel="theta (deg)", ylabel="rho (px)")
        ax[2].grid(alpha=0.25)
        ax[2].legend()
        fig.suptitle(f"{r['name']} | true {n} | predicted {r['npred']} | "
                     f"rho MAE {r['rho_mae']:.1f}px | theta MAE {r['theta_mae']:.1f} deg")
        fig.tight_layout()
        path = comp_dir / f"best_{n:02d}_lines.png"
        fig.savefig(path, dpi=180, facecolor="white", bbox_inches="tight")
        plt.close(fig)
 
        rows.append([n, r["name"], r["npred"], r["rho_mae"], r["theta_mae"], str(path)])
 
    with open(comp_dir / "best_composites.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["true_count", "sample", "pred_count", "rho_mae_px", "theta_mae_deg", "path"])
        w.writerows(rows)
    print(f"{len(rows)} composites saved in {comp_dir}")
 
 
if __name__ == "__main__":
    main()