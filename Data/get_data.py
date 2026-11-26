import os
import pickle
import numpy as np

def get_data():
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Wire_Frame_Data", "pointlines")

    images = []
    points = []
    lines = []

    for name in sorted(os.listdir(folder)):
        if name.endswith(".pkl"):
            with open(os.path.join(folder, name), "rb") as f:
                try:
                    d = pickle.load(f)
                except UnicodeDecodeError:
                    f.seek(0)
                    d = pickle.load(f, encoding="latin1")

            images.append(np.asarray(d["img"]))
            points.append(np.asarray(d["points"]))
            lines.append(np.asarray(d["lines"]))

    return images, points, lines


images, points, lines = get_data()