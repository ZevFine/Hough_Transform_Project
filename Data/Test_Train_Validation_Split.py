import os
import random



random.seed("I LOVE EULER!!!!")
here = os.path.dirname(os.path.abspath(__file__))
folder = os.path.join(here, "..", "Wire_Frame_Data", "padded")

# 1. Collect filenames (the "pointers"), sorted so the order is reproducible
names = sorted(n for n in os.listdir(folder) if n.endswith(".pkl"))
print("Total files:", len(names))

# 2. Shuffle with a fixed seed so the split is the same every run
random.seed(42)
random.shuffle(names)

# 3. Split 80 / 10 / 10
n = len(names)
n_train = int(0.8 * n)
n_val = int(0.1 * n)

train_names = names[:n_train]
val_names = names[n_train:n_train + n_val]
test_names = names[n_train + n_val:]

print(f"train: {len(train_names)} | val: {len(val_names)} | test: {len(test_names)}")

# 4. Full paths, if you want them
train_paths = [os.path.join(folder, nm) for nm in train_names]
val_paths = [os.path.join(folder, nm) for nm in val_names]
test_paths = [os.path.join(folder, nm) for nm in test_names]


with open("train.txt", "w") as file:
    file.write("\n".join(train_paths))

with open("test.txt", "w") as file:
    file.write("\n".join(test_paths))

with open("val.txt", "w") as file:
    file.write("\n".join(val_paths))