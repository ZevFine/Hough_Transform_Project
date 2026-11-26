import os
import pickle
import numpy as np
from skimage.draw import line
from skimage.transform import hough_line

here = os.path.dirname(os.path.abspath(__file__))
folder = os.path.join(here, "..", "Wire_Frame_Data", "pointlines")
out_dir = os.path.join(here, "..", "Wire_Frame_Data", "hough")
os.makedirs(out_dir, exist_ok=True)

CANVAS = 512
THETA = np.linspace(0, np.pi, 180, endpoint=False)

names = sorted(n for n in os.listdir(folder) if n.endswith(".pkl"))
print("Found", len(names), "files")
print("Saving to:", os.path.abspath(out_dir))

for k, name in enumerate(names):
    out_path = os.path.join(out_dir, name.replace(".pkl", ".npy"))
    if os.path.exists(out_path):
        continue

    with open(os.path.join(folder, name), "rb") as f:
        try:
            d = pickle.load(f)
        except UnicodeDecodeError:
            f.seek(0)
            d = pickle.load(f, encoding="latin1")

    points, lines = np.asarray(d["points"]), np.asarray(d["lines"])

    canvas = np.zeros((CANVAS, CANVAS), dtype=np.uint8)
    for i, j in lines:
        x1, y1 = points[i]
        x2, y2 = points[j]
        rr, cc = line(int(round(y1)), int(round(x1)), int(round(y2)), int(round(x2)))
        keep = (rr >= 0) & (rr < CANVAS) & (cc >= 0) & (cc < CANVAS)
        canvas[rr[keep], cc[keep]] = 1

    acc, angles, dists = hough_line(canvas, theta=THETA)
    np.save(out_path, acc.astype(np.uint16))

    if k % 200 == 0:
        print(f"{k}/{len(names)}")

