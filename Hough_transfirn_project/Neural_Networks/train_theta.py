import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split

from ThetaNet import ThetaNet

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "synthetic_pkl"
RUNS_DIR = ROOT / "runs"

BATCH = 8
EPOCHS = 200
LR = 1e-4
WEIGHT_DECAY = 1e-4
MAX_LINES = 30
RHO_SCALE = 360.0
RHO_NOISE = 12.0 / RHO_SCALE  # training-time noise on rho input, in scaled units
PATIENCE = 35
SEED = 5100

GROUPS = {"1-5": (1, 5), "6-10": (6, 10), "11-15": (11, 15),
          "16-20": (16, 20), "21-30": (21, 30)}

torch.manual_seed(SEED)
np.random.seed(SEED)

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


class ThetaDataset(Dataset):
    def __init__(self, data_dir):
        self.files = sorted(data_dir.glob("*.pkl"))
        if not self.files:
            raise FileNotFoundError(f"no pickles in {data_dir}")

        # thetas are either already in radians or normalised to [-1, 1]
        max_theta = max(np.abs(load(p)["thetas"]).max() for p in self.files)
        self.theta_scale = np.pi if max_theta <= 1.5 else 1.0

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        s = load(self.files[i])
        image = np.asarray(s["image"], dtype=np.float32)
        count = int(s["count"])
        rhos = np.asarray(s["rhos"], dtype=np.float32).reshape(-1)
        thetas = np.asarray(s["thetas"], dtype=np.float32).reshape(-1)

        assert image.shape == (512, 512), f"{self.files[i].name}: bad image shape"
        assert 1 <= count <= MAX_LINES and len(rhos) == len(thetas) == count, \
            f"{self.files[i].name}: bad count"

        if image.max() > 1.0:
            image /= 255.0

        order = np.argsort(rhos)
        rhos, thetas = rhos[order], thetas[order]
        thetas = np.remainder(thetas * self.theta_scale, np.pi)

        rho_t = np.zeros(MAX_LINES, dtype=np.float32)
        theta_t = np.zeros((MAX_LINES, 2), dtype=np.float32)
        rho_t[:count] = rhos / RHO_SCALE
        theta_t[:count, 0] = np.sin(2 * thetas)
        theta_t[:count, 1] = np.cos(2 * thetas)

        return (torch.from_numpy(image)[None], torch.tensor(count),
                torch.from_numpy(rho_t), torch.from_numpy(theta_t))


def line_mask(counts):
    return torch.arange(MAX_LINES, device=counts.device)[None] < counts[:, None]


def theta_loss(pred, target, counts):
    mask = line_mask(counts)
    loss = F.smooth_l1_loss(pred, target, reduction="none", beta=0.1).mean(2)
    return (loss * mask).sum() / mask.sum().clamp_min(1)


def decode(out):
    return torch.remainder(0.5 * torch.atan2(out[..., 0], out[..., 1]), np.pi)


def angle_error(pred, true):
    # theta has period pi, so wrap the difference into [-pi/2, pi/2)
    d = torch.remainder(pred - true + np.pi / 2, np.pi) - np.pi / 2
    return d.abs() * 180 / np.pi


def metrics(errors):
    e = np.concatenate(errors) if errors else np.zeros(0)
    if e.size == 0:
        return None
    return {"mae": e.mean(), "rmse": np.sqrt((e ** 2).mean()),
            "median": np.median(e), "within5": (e <= 5).mean() * 100,
            "within10": (e <= 10).mean() * 100, "lines": e.size}


def train_epoch(model, opt, loader):
    model.train()
    total = 0.0
    for img, counts, rhos, tgt in loader:
        img, counts, rhos, tgt = (x.to(DEVICE) for x in (img, counts, rhos, tgt))
        rhos = torch.where(line_mask(counts), rhos + torch.randn_like(rhos) * RHO_NOISE, rhos)

        opt.zero_grad()
        loss = theta_loss(model(img, counts, rhos), tgt, counts)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        total += loss.item() * len(img)
    return total / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    total, records = 0.0, []
    for img, counts, rhos, tgt in loader:
        img, counts, rhos, tgt = (x.to(DEVICE) for x in (img, counts, rhos, tgt))
        out = model(img, counts, rhos)
        total += theta_loss(out, tgt, counts).item() * len(img)

        true, pred = decode(tgt), decode(out)
        err = angle_error(pred, true)
        for i, c in enumerate(counts.tolist()):
            records.append({"count": c,
                            "true": true[i, :c].cpu().numpy(),
                            "pred": pred[i, :c].cpu().numpy(),
                            "err": err[i, :c].cpu().numpy()})
    return total / len(loader.dataset), records


def all_errors(records):
    return [r["err"] for r in records]


dataset = ThetaDataset(DATA_DIR)
n = len(dataset)
n_train, n_val = int(n * 0.8), int(n * 0.1)
splits = random_split(dataset, [n_train, n_val, n - n_train - n_val],
                      generator=torch.Generator().manual_seed(SEED))
train_loader = DataLoader(splits[0], batch_size=BATCH, shuffle=True)
val_loader = DataLoader(splits[1], batch_size=BATCH)
test_loader = DataLoader(splits[2], batch_size=BATCH)

RUNS_DIR.mkdir(exist_ok=True)
run = 1
while (RUNS_DIR / f"theta_run_{run:03d}").exists():
    run += 1
run_dir = RUNS_DIR / f"theta_run_{run:03d}"
run_dir.mkdir()

model = ThetaNet(MAX_LINES).to(DEVICE)
opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
sched = optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=8, min_lr=1e-6)

best_mae, best_epoch, stale = float("inf"), 0, 0
train_hist, val_hist, mae_hist = [], [], []

for epoch in range(1, EPOCHS + 1):
    train_loss = train_epoch(model, opt, train_loader)
    val_loss, val_records = evaluate(model, val_loader)
    m = metrics(all_errors(val_records))
    sched.step(m["mae"])

    train_hist.append(train_loss)
    val_hist.append(val_loss)
    mae_hist.append(m["mae"])
    print(f"epoch {epoch}/{EPOCHS}  lr {opt.param_groups[0]['lr']:.2e}  "
          f"train {train_loss:.5f}  val {val_loss:.5f}  "
          f"mae {m['mae']:.2f}  rmse {m['rmse']:.2f}  "
          f"<5deg {m['within5']:.1f}%  <10deg {m['within10']:.1f}%", flush=True)

    if m["mae"] < best_mae:
        best_mae, best_epoch, stale = m["mae"], epoch, 0
        torch.save(model.state_dict(), run_dir / "best_model.pth")
    else:
        stale += 1
        if stale >= PATIENCE:
            print("early stop")
            break

model.load_state_dict(torch.load(run_dir / "best_model.pth", map_location=DEVICE,
                                 weights_only=True))
test_loss, test_records = evaluate(model, test_loader)
test = metrics(all_errors(test_records))

with open(run_dir / "test_predictions.csv", "w") as f:
    f.write("line_count,line_index,actual_deg,predicted_deg,abs_error_deg\n")
    for r in test_records:
        for j, (t, p, e) in enumerate(zip(r["true"], r["pred"], r["err"]), 1):
            f.write(f"{r['count']},{j},{np.degrees(t):.4f},{np.degrees(p):.4f},{e:.4f}\n")

with open(run_dir / "test_results.txt", "w") as f:
    f.write(f"best epoch: {best_epoch}\nval mae: {best_mae:.3f}\ntest loss: {test_loss:.5f}\n")
    for k, v in test.items():
        f.write(f"{k}: {v:.3f}\n")
    f.write("\nby line count\n")
    for name, (lo, hi) in GROUPS.items():
        g = metrics([r["err"] for r in test_records if lo <= r["count"] <= hi])
        if g is None:
            f.write(f"{name}: no images\n")
        else:
            f.write(f"{name}: mae {g['mae']:.3f}  rmse {g['rmse']:.3f}  "
                    f"<5deg {g['within5']:.1f}%  lines {g['lines']}\n")

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(train_hist, label="train")
ax[0].plot(val_hist, label="val")
ax[0].set(xlabel="epoch", ylabel="smooth L1 loss")
ax[0].legend()
ax[1].plot(mae_hist)
ax[1].set(xlabel="epoch", ylabel="val MAE (deg)")
fig.tight_layout()
fig.savefig(run_dir / "training.png")

print(f"best epoch {best_epoch}  test MAE {test['mae']:.3f}  RMSE {test['rmse']:.3f}  "
      f"<5deg {test['within5']:.1f}%  <10deg {test['within10']:.1f}%")
print("saved to", run_dir)