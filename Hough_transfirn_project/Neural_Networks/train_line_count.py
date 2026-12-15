import csv
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split

from LineCountNet import LineCountNet

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "synthetic_pkl"
RUNS_DIR = ROOT / "runs"

BATCH_SIZE = 8
EPOCHS = 100
LR = 0.0001
MAX_LINES = 30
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
print("Device:", DEVICE)


class LineCountDataset(Dataset):
    def __init__(self, data_dir):
        self.files = sorted(data_dir.glob("*.pkl"))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        with open(self.files[i], "rb") as f:
            s = pickle.load(f)
        image = torch.from_numpy(np.asarray(s["image"], dtype=np.float32)).unsqueeze(0)
        return image, torch.tensor(int(s["count"]) - 1, dtype=torch.long)


def get_metrics(targets, preds, losses):
    # per-class precision / recall / f1
    prec, rec, f1 = [], [], []
    for c in range(MAX_LINES):
        tp = np.sum((targets == c) & (preds == c))
        fp = np.sum((targets != c) & (preds == c))
        fn = np.sum((targets == c) & (preds != c))
        p = tp / (tp + fp) if tp + fp > 0 else 0.0
        r = tp / (tp + fn) if tp + fn > 0 else 0.0
        prec.append(p)
        rec.append(r)
        f1.append(2 * p * r / (p + r) if p + r > 0 else 0.0)

    overall = {
        "loss": np.mean(losses),
        "accuracy": np.mean(targets == preds),
        "precision": np.mean(prec),
        "recall": np.mean(rec),
        "f1": np.mean(f1),
        "precision_values": prec,
        "recall_values": rec,
        "f1_values": f1,
    }

    # same thing but for the line count groups
    groups = {}
    for name, (lo, hi) in GROUPS.items():
        actual = (targets >= lo) & (targets <= hi)
        if actual.sum() == 0:
            groups[name] = dict(loss=0, accuracy=0, precision=0, recall=0, f1=0, support=0)
            continue
        pred = (preds >= lo) & (preds <= hi)
        tp = np.sum(actual & pred)
        fp = np.sum(~actual & pred)
        fn = np.sum(actual & ~pred)
        p = tp / (tp + fp) if tp + fp > 0 else 0
        r = tp / (tp + fn) if tp + fn > 0 else 0
        groups[name] = {
            "loss": np.mean(losses[actual]),
            "accuracy": np.mean(targets[actual] == preds[actual]),
            "precision": p,
            "recall": r,
            "f1": 2 * p * r / (p + r) if p + r > 0 else 0,
            "support": int(actual.sum()),
        }

    return overall, groups


def evaluate_model(model, loader):
    model.eval()
    targets, preds, losses = [], [], []
    criterion = nn.CrossEntropyLoss(reduction="none")

    with torch.no_grad():
        for images, counts in loader:
            images, counts = images.to(DEVICE), counts.to(DEVICE)
            out = model(images)
            targets.extend((counts.cpu().numpy() + 1).tolist())
            preds.extend((out.argmax(dim=1).cpu().numpy() + 1).tolist())
            losses.extend(criterion(out, counts).cpu().numpy().tolist())

    return np.asarray(targets), np.asarray(preds), np.asarray(losses)


dataset = LineCountDataset(DATA_DIR)

total = len(dataset)
n_train = int(total * 0.8)
n_val = int(total * 0.1)
n_test = total - n_train - n_val

train_set, val_set, test_set = random_split(
    dataset, [n_train, n_val, n_test],
    generator=torch.Generator().manual_seed(SEED))

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print("Total images:", total)
print("Training:", len(train_set))
print("Validation:", len(val_set))
print("Testing:", len(test_set))

RUNS_DIR.mkdir(parents=True, exist_ok=True)
run_number = 1
while (RUNS_DIR / f"line_count_run_{run_number:03d}").exists():
    run_number += 1
RUN_DIR = RUNS_DIR / f"line_count_run_{run_number:03d}"
RUN_DIR.mkdir()
print("Run directory:", RUN_DIR)

model = LineCountNet(MAX_LINES).to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=LR)
criterion = nn.CrossEntropyLoss()

best_val_loss = float("inf")
train_losses, val_losses = [], []

loss_fields = ["epoch", "train_loss", "val_loss", "val_accuracy",
               "val_precision", "val_recall", "val_f1"]
for g in GROUPS:
    loss_fields += [f"group_{g}_loss", f"group_{g}_accuracy", f"group_{g}_f1"]

with open(RUN_DIR / "losses.csv", "w", newline="") as lf, \
     open(RUN_DIR / "group_metrics.csv", "w", newline="") as gf, \
     open(RUN_DIR / "per_class_metrics.csv", "w", newline="") as cf:

    loss_w = csv.DictWriter(lf, fieldnames=loss_fields)
    group_w = csv.DictWriter(gf, fieldnames=["epoch", "group", "loss", "accuracy",
                                             "precision", "recall", "f1", "support"])
    class_w = csv.DictWriter(cf, fieldnames=["epoch", "line_count", "loss",
                                             "precision", "recall", "f1", "support"])
    loss_w.writeheader()
    group_w.writeheader()
    class_w.writeheader()

    for epoch in range(EPOCHS):
        # train
        model.train()
        total_loss, n = 0, 0
        for images, counts in train_loader:
            images, counts = images.to(DEVICE), counts.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(images), counts)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * images.size(0)
            n += images.size(0)
        train_loss = total_loss / n

        # validate
        v_targets, v_preds, v_losses = evaluate_model(model, val_loader)
        m, group_results = get_metrics(v_targets, v_preds, v_losses)

        train_losses.append(train_loss)
        val_losses.append(m["loss"])

        row = {"epoch": epoch + 1, "train_loss": train_loss, "val_loss": m["loss"],
               "val_accuracy": m["accuracy"], "val_precision": m["precision"],
               "val_recall": m["recall"], "val_f1": m["f1"]}

        for name, v in group_results.items():
            row[f"group_{name}_loss"] = v["loss"]
            row[f"group_{name}_accuracy"] = v["accuracy"]
            row[f"group_{name}_f1"] = v["f1"]
            group_w.writerow({"epoch": epoch + 1, "group": name, **v})

        for c in range(MAX_LINES):
            mask = v_targets == c + 1
            support = int(mask.sum())
            class_w.writerow({
                "epoch": epoch + 1,
                "line_count": c + 1,
                "loss": np.mean(v_losses[mask]) if support > 0 else 0,
                "precision": m["precision_values"][c],
                "recall": m["recall_values"][c],
                "f1": m["f1_values"][c],
                "support": support,
            })

        loss_w.writerow(row)
        lf.flush()
        gf.flush()
        cf.flush()

        print(f"Epoch [{epoch + 1}/{EPOCHS}] Train Loss: {train_loss:.5f} "
              f"Val Loss: {m['loss']:.5f} Accuracy: {m['accuracy'] * 100:.2f}% "
              f"F1: {m['f1']:.4f}")

        if m["loss"] < best_val_loss:
            best_val_loss = m["loss"]
            torch.save(model.state_dict(), RUN_DIR / "best_model.pth")

torch.save(model.state_dict(), RUN_DIR / "final_model.pth")

# test with the best model
model.load_state_dict(torch.load(RUN_DIR / "best_model.pth", map_location=DEVICE, weights_only=True))
t_targets, t_preds, t_losses = evaluate_model(model, test_loader)
test, test_groups = get_metrics(t_targets, t_preds, t_losses)

confusion = np.zeros((MAX_LINES, MAX_LINES), dtype=np.int64)
for actual, predicted in zip(t_targets, t_preds):
    confusion[actual - 1, predicted - 1] += 1
np.savetxt(RUN_DIR / "confusion_matrix.csv", confusion, delimiter=",", fmt="%d")

with open(RUN_DIR / "test_results.txt", "w") as f:
    f.write(f"Test Loss: {test['loss']:.6f}\n")
    f.write(f"Test Accuracy: {test['accuracy'] * 100:.2f}%\n")
    f.write(f"Test Precision: {test['precision']:.6f}\n")
    f.write(f"Test Recall: {test['recall']:.6f}\n")
    f.write(f"Test Macro F1: {test['f1']:.6f}\n\n")
    for name, v in test_groups.items():
        f.write(f"{name} lines: Loss={v['loss']:.5f}, Accuracy={v['accuracy']:.5f}, "
                f"Precision={v['precision']:.5f}, Recall={v['recall']:.5f}, "
                f"F1={v['f1']:.5f}, Support={v['support']}\n")

plt.figure(figsize=(10, 6))
plt.plot(train_losses, label="Training Loss")
plt.plot(val_losses, label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Cross Entropy Loss")
plt.title("Line Count NN Training Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(RUN_DIR / "loss_plot.png")
plt.close()

print("\nTest Accuracy:", round(test["accuracy"] * 100, 2), "%")
print("Test Macro F1:", round(test["f1"], 4))
print("Best Validation Loss:", round(best_val_loss, 5))
print("Results saved to:", RUN_DIR)