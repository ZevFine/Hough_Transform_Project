##AI GENERATED TO HELP UNDERSAND THE DATASET


import os
import pickle
import numpy as np
import matplotlib.pyplot as plt

def segment_to_rho_theta(x1, y1, x2, y2):
    theta = np.arctan2(x2 - x1, -(y2 - y1))
    rho = x1 * np.cos(theta) + y1 * np.sin(theta)
    if theta < 0:
        theta += np.pi
        rho = -rho
    return rho, theta

here = os.path.dirname(os.path.abspath(__file__))
folder = os.path.join(here, "..", "Wire_Frame_Data", "pointlines")

pkl_names = sorted(n for n in os.listdir(folder) if n.endswith(".pkl"))
path = os.path.join(folder, pkl_names[0])
print("Loading:", path)
with open(path, "rb") as f:
    try:
        d = pickle.load(f)
    except UnicodeDecodeError:
        f.seek(0)
        d = pickle.load(f, encoding="latin1")

points = np.asarray(d["points"])
lines = np.asarray(d["lines"])
img = np.asarray(d["img"])
print("points:", len(points), "| lines:", len(lines))

plt.figure("Original", figsize=(8, 6))
plt.imshow(img)
plt.title("Original")
plt.axis("off")

plt.figure("With lines", figsize=(8, 6))
plt.imshow(img)
for i, j in lines:
    x1, y1 = points[i]
    x2, y2 = points[j]
    plt.plot([x1, x2], [y1, y2], color="lime", linewidth=2)
plt.scatter(points[:, 0], points[:, 1], color="red", s=12, zorder=3)
plt.title(f"Wireframe ({len(lines)} lines, {len(points)} points)")
plt.axis("off")

hough_lines = np.array([
    segment_to_rho_theta(*points[i], *points[j]) for i, j in lines
])
print("First 5 (rho, theta in degrees):")
for rho, theta in hough_lines:
    print(f"  rho={rho:.1f}  theta={np.degrees(theta):.1f}")

plt.show()


sizes = set()
for name in pkl_names:
    with open(os.path.join(folder, name), "rb") as f:
        try:
            dd = pickle.load(f)
        except UnicodeDecodeError:
            f.seek(0)
            dd = pickle.load(f, encoding="latin1")
    sizes.add(np.asarray(dd["img"]).shape[:2])   # (height, width)

print("Checked", len(pkl_names), "files")
print("Image sizes found:", sizes)