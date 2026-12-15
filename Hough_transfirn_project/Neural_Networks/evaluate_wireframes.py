import csv
import pickle
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from evaluate_synthetic_networks import (
    LineCountNet, RhoNet, ThetaNet, DEVICE, MAX_LINES, RHO_SCALE,
    load_state, newest_checkpoint, draw_lines
)

ROOT = Path(__file__).resolve().parent.parent
PADDED = ROOT / "Wire_Frame_Data" / "Padded"
CANNY = ROOT / "Wire_Frame_Data" / "Canny"
OUT = ROOT / "runs" / "evaluation_wireframes"
(OUT / "best_composites").mkdir(parents=True, exist_ok=True)


def load_pair(path):
    with open(path, "rb") as f:
        img = np.asarray(pickle.load(f)["img"])
    if img.ndim == 3:
        if img.shape[0] in (1, 3, 4):  # channels first
            img = np.moveaxis(img, 0, -1)
        img = img[..., 0] if img.shape[-1] == 1 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    img = img.astype(np.float32)
    if img.max() > 1:
        img /= 255

    gt = cv2.imread(str(CANNY / f"{path.stem}.png"), cv2.IMREAD_GRAYSCALE)
    gt = (gt > 0).astype(np.uint8)

    if img.shape != (512, 512):
        img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA)
        gt = cv2.resize(gt, (512, 512), interpolation=cv2.INTER_NEAREST)
    return img, gt


def draw_pred(rhos, thetas, shape=(512, 512)):
    # rho is from the image centre
    canvas = np.zeros(shape, dtype=np.uint8)
    cx, cy = (shape[1] - 1) / 2, (shape[0] - 1) / 2
    for r, t in zip(rhos, thetas):
        x0, y0 = cx + r * np.cos(t), cy + r * np.sin(t)
        dx, dy = 2000 * np.sin(t), 2000 * np.cos(t)
        cv2.line(canvas, (round(x0 + dx), round(y0 - dy)), (round(x0 - dx), round(y0 + dy)), 1, 1)
    return canvas


def hough(edges):
    found = cv2.HoughLines((edges * 255).astype(np.uint8), 1, np.pi / 180, 100)
    if found is None:
        return np.array([]), np.array([])
    found = found[:MAX_LINES, 0, :]
    cx, cy = (edges.shape[1] - 1) / 2, (edges.shape[0] - 1) / 2
    rho, theta = found[:, 0], found[:, 1]
    return rho - cx * np.cos(theta) - cy * np.sin(theta), theta


def prf(pred, gt):
    pred, gt = pred.astype(bool), gt.astype(bool)
    tp = (pred & gt).sum()
    p = tp / max(pred.sum(), 1)
    r = tp / max(gt.sum(), 1)
    return p, r, 2 * p * r / max(p + r, 1e-12)


count_net = load_state(LineCountNet(MAX_LINES).to(DEVICE),
                       newest_checkpoint(["line_count_run_*/best_model.pth"]))
rho_net = load_state(RhoNet(MAX_LINES).to(DEVICE),
                     newest_checkpoint(["rho_run_*/best_model.pth"]))
theta_net = load_state(ThetaNet(MAX_LINES).to(DEVICE),
                       newest_checkpoint(["theta_run_*/best_model.pth"]))

files = [p for p in sorted(PADDED.glob("*.pkl")) if (CANNY / f"{p.stem}.png").exists()]
print(len(files), "images")

rows, results = [], []

with torch.no_grad():
    for path in files:
        img, gt = load_pair(path)
        x = torch.from_numpy(img)[None, None].to(DEVICE)

        n_t = (count_net(x).argmax(1) + 1).clamp(1, MAX_LINES)
        rho_out = rho_net(x, n_t).clamp(-1.5, 1.5)
        th_out = theta_net(x, n_t, rho_out)
        # (sin 2t, cos 2t) -> t, same as in training
        theta = torch.remainder(0.5 * torch.atan2(th_out[..., 0], th_out[..., 1]), np.pi)

        n = int(n_t[0])
        rhos = rho_out[0, :n].cpu().numpy() * RHO_SCALE
        thetas = theta[0, :n].cpu().numpy()

        canny = (cv2.Canny((img * 255).clip(0, 255).astype(np.uint8), 50, 150) > 0).astype(np.uint8)
        lines = draw_pred(rhos, thetas, gt.shape)
        cp, cr, cf = prf(canny, gt)
        lp, lr, lf = prf(lines, gt)

        rows.append([path.stem, n, cp, cr, cf, lp, lr, lf])
        results.append(dict(name=path.stem, img=img, gt=gt, canny=canny, rhos=rhos,
                            thetas=thetas, n=n, cf=cf, lf=lf, true=hough(gt)))

with open(OUT / "wireframe_metrics.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["image", "pred_count", "canny_p", "canny_r", "canny_f1",
                "net_p", "net_r", "net_f1"])
    w.writerows(rows)

means = np.mean([r[2:] for r in rows], axis=0)
print("canny   p %.4f  r %.4f  f1 %.4f" % tuple(means[:3]))
print("network p %.4f  r %.4f  f1 %.4f" % tuple(means[3:]))

# two best network results
results.sort(key=lambda r: r["lf"], reverse=True)
for k, r in enumerate(results[:2], 1):
    fig, ax = plt.subplots(2, 2, figsize=(14, 14))
    ax = ax.ravel()
    ax[0].imshow(r["img"], cmap="gray")
    ax[0].set_title("input", fontsize=16)
    ax[1].imshow(r["gt"], cmap="gray")
    ax[1].set_title("stored canny", fontsize=16)
    ax[2].imshow(r["canny"], cmap="gray")
    ax[2].set_title(f"opencv canny  f1 {r['cf']:.3f}", fontsize=16)
    ax[3].imshow(r["img"], cmap="gray")
    draw_lines(ax[3], *r["true"], "black", 1.5)
    draw_lines(ax[3], r["rhos"], r["thetas"], "red", 2.0)
    ax[3].set_title(f"hough (black) vs predicted (red)  n={r['n']}  f1 {r['lf']:.3f}", fontsize=16)
    for a in ax:
        a.set_xlim(-0.5, 511.5)  # keep long lines from stretching the axes
        a.set_ylim(511.5, -0.5)
        a.axis("off")
    fig.suptitle(r["name"], fontsize=18)
    fig.tight_layout()
    fig.savefig(OUT / "best_composites" / f"best_{k}_{r['name']}.png", dpi=200,
                facecolor="white", bbox_inches="tight")
    plt.close(fig)