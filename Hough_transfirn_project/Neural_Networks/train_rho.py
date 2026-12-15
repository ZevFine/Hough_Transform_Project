import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset

from RhoNet import RhoNet

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "synthetic_pkl"
RUNS_DIR = ROOT / "runs"

BATCH = 8
EPOCHS = 200
LR = 1e-4
WEIGHT_DECAY = 1e-4
MAX_LINES = 30
RHO_SCALE = 360.0
BETA = 0.02
PATIENCE = 30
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


class RhoDataset(Dataset):
    def __init__(self, data_dir):
        self.files = sorted(data_dir.glob("*.pkl"))
        if not self.files:
            raise FileNotFoundError(f"no pickles in {data_dir}")
        self.counts = [int(load(p)["count"]) for p in self.files]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        s = load(self.files[i])
        image = np.asarray(s["image"], dtype=np.float32)
        count = int(s["count"])
        rhos = np.sort(np.asarray(s["rhos"], dtype=np.float32).reshape(-1))

        assert image.shape == (512, 512), f"{self.files[i].name}: bad image shape"
        assert 1 <= count <= MAX_LINES and len(rhos) == count, \
            f"{self.files[i].name}: bad count"

        if image.max() > 1.0:
            image /= 255.0

        target = np.zeros(MAX_LINES, dtype=np.float32)
        target[:count] = rhos / RHO_SCALE
        return torch.from_numpy(image)[None], torch.tensor(count), torch.from_numpy(target)


def stratified_split(counts):
    # split 80/10/10 within each line count so every count shows up in every split
    rng = np.random.default_rng(SEED)
    counts = np.asarray(counts)
    train, val, test = [], [], []

    for c in range(1, MAX_LINES + 1):
        idx = rng.permutation(np.where(counts == c)[0])
        n = len(idx)
        if n == 0:
            continue
        if n == 1:
            train += list(idx)
        elif n == 2:
            train.append(idx[0])
            test.append(idx[1])
        else:
            n_train = max(1, int(n * 0.8))
            n_val = max(1, int(n * 0.1))
            if n - n_train - n_val < 1:
                n_train -= 1
            train += list(idx[:n_train])
            val += list(idx[n_train:n_train + n_val])
            test += list(idx[n_train + n_val:])

    for part in (train, val, test):
        rng.shuffle(part)
    return train, val, test


def rho_loss(pred, target, counts):
    mask = torch.arange(MAX_LINES, device=counts.device)[None] < counts[:, None]
    return F.smooth_l1_loss(pred[mask], target[mask], beta=BETA)


def metrics(targets, preds):
    if not targets:
        return None
    t, p = np.concatenate(targets), np.concatenate(preds)
    err = p - t
    abs_err = np.abs(err)
    var = ((t - t.mean()) ** 2).sum()
    return {"mae": abs_err.mean(), "rmse": np.sqrt((err ** 2).mean()),
            "median": np.median(abs_err), "within5": (abs_err <= 5).mean() * 100,
            "within10": (abs_err <= 10).mean() * 100, "within15": (abs_err <= 15).mean() * 100,
            "r2": 1 - (err ** 2).sum() / var if var > 0 else 0.0, "n": t.size}


def train_epoch(model, opt, loader):
    model.train()
    total, n = 0.0, 0
    for img, counts, tgt in loader:
        img, counts, tgt = img.to(DEVICE), counts.to(DEVICE), tgt.to(DEVICE)
        opt.zero_grad()
        loss = rho_loss(model(img, counts), tgt, counts)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        k = counts.sum().item()
        total += loss.item() * k
        n += k
    return total / max(n, 1)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    total, n = 0.0, 0
    counts_all, targets, preds = [], [], []
    for img, counts, tgt in loader:
        img, counts, tgt = img.to(DEVICE), counts.to(DEVICE), tgt.to(DEVICE)
        out = model(img, counts)
        k = counts.sum().item()
        total += rho_loss(out, tgt, counts).item() * k
        n += k

        out = out.cpu().numpy() * RHO_SCALE
        tgt = tgt.cpu().numpy() * RHO_SCALE
        for i, c in enumerate(counts.cpu().tolist()):
            counts_all.append(c)
            targets.append(tgt[i, :c])
            preds.append(out[i, :c])
    return total / max(n, 1), np.array(counts_all), targets, preds


def subset_metrics(counts, targets, preds, keep):
    idx = [i for i, c in enumerate(counts) if keep(c)]
    return metrics([targets[i] for i in idx], [preds[i] for i in idx]), len(idx)


def main():
    dataset = RhoDataset(DATA_DIR)
    train_idx, val_idx, test_idx = stratified_split(dataset.counts)
    train_loader = DataLoader(Subset(dataset, train_idx), batch_size=BATCH, shuffle=True)
    val_loader = DataLoader(Subset(dataset, val_idx), batch_size=BATCH)
    test_loader = DataLoader(Subset(dataset, test_idx), batch_size=BATCH)
    print(f"device {DEVICE}  train {len(train_idx)}  val {len(val_idx)}  test {len(test_idx)}")

    RUNS_DIR.mkdir(exist_ok=True)
    run = 1
    while (RUNS_DIR / f"rho_run_{run:03d}").exists():
        run += 1
    run_dir = RUNS_DIR / f"rho_run_{run:03d}"
    run_dir.mkdir()

    model = RhoNet(MAX_LINES).to(DEVICE)
    opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=8, min_lr=1e-6)

    best_mae, best_epoch, stale = float("inf"), 0, 0
    train_hist, val_hist, mae_hist = [], [], []

    for epoch in range(1, EPOCHS + 1):
        train_loss = train_epoch(model, opt, train_loader)
        val_loss, _, vt, vp = evaluate(model, val_loader)
        m = metrics(vt, vp)
        sched.step(val_loss)

        train_hist.append(train_loss)
        val_hist.append(val_loss)
        mae_hist.append(m["mae"])
        print(f"epoch {epoch}/{EPOCHS}  lr {opt.param_groups[0]['lr']:.2e}  "
              f"train {train_loss:.5f}  val {val_loss:.5f}  "
              f"mae {m['mae']:.2f}px  rmse {m['rmse']:.2f}px  "
              f"<5px {m['within5']:.1f}%  <10px {m['within10']:.1f}%  r2 {m['r2']:.4f}",
              flush=True)

        if m["mae"] < best_mae:
            best_mae, best_epoch, stale = m["mae"], epoch, 0
            torch.save(model.state_dict(), run_dir / "best_model.pth")
        else:
            stale += 1
            if stale >= PATIENCE:
                print("early stop")
                break

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(train_hist, label="train")
    ax[0].plot(val_hist, label="val")
    ax[0].set(xlabel="epoch", ylabel="smooth L1 loss")
    ax[0].legend()
    ax[1].plot(mae_hist)
    ax[1].set(xlabel="epoch", ylabel="val MAE (px)")
    fig.tight_layout()
    fig.savefig(run_dir / "training.png")

    model.load_state_dict(torch.load(run_dir / "best_model.pth", map_location=DEVICE,
                                     weights_only=True))
    test_loss, counts, tt, tp = evaluate(model, test_loader)
    test = metrics(tt, tp)

    with open(run_dir / "test_results.txt", "w") as f:
        f.write(f"best epoch: {best_epoch}\ntest loss: {test_loss:.5f}\n")
        for k, v in test.items():
            f.write(f"{k}: {v:.3f}\n")
        f.write("\nby line count\n")
        for name, (lo, hi) in GROUPS.items():
            g, n_img = subset_metrics(counts, tt, tp, lambda c: lo <= c <= hi)
            if g is None:
                f.write(f"{name}: no images\n")
            else:
                f.write(f"{name}: mae {g['mae']:.3f}  rmse {g['rmse']:.3f}  "
                        f"<10px {g['within10']:.1f}%  r2 {g['r2']:.4f}  images {n_img}\n")

    print(f"best epoch {best_epoch}  test MAE {test['mae']:.3f}px  RMSE {test['rmse']:.3f}px  "
          f"<10px {test['within10']:.1f}%  r2 {test['r2']:.4f}")
    print("saved to", run_dir)


if __name__ == "__main__":
    main()