
import numpy as np
import os
import pickle

here = os.path.dirname(os.path.abspath(__file__))

folder = os.path.join(here, "..", "Wire_Frame_Data", "pointlines")
output_folder = os.path.join(here, "..", "Wire_Frame_Data", "Padded")

os.makedirs(output_folder, exist_ok=True)

for name in sorted(os.listdir(folder)):
    if not name.endswith(".pkl"):
        continue

    with open(os.path.join(folder, name), "rb") as f:
        try:
            d = pickle.load(f)
        except UnicodeDecodeError:
            f.seek(0)
            d = pickle.load(f, encoding="latin1")

    img = np.asarray(d["img"])
    h, w = img.shape[:2]

    top = 0
    bottom = 512 - h
    left = 0
    right = 512 - w
    if img.ndim == 3:
        padding = ((top, bottom), (left, right), (0, 0))
    else:
        padding = ((top, bottom), (left, right))

    d["img"] = np.pad(
        img,
        padding,
        mode="constant",
        constant_values=0
    )

    output_path = os.path.join(output_folder, name)

    with open(output_path, "wb") as f:
        pickle.dump(d, f)

print("Finished padding dataset.")
print("Saved files to:", os.path.abspath(output_folder))
