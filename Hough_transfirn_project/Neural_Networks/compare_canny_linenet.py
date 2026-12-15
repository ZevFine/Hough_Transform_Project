
import csv
from pathlib import Path
import matplotlib.pyplot as plt


def plot_training_losses():
    project_dir = Path("/Users/zevfine/Desktop/CS/AI_Foundations/Hough_transfirn_project_2")
    runs_dir = project_dir / "runs"

    line_csv = runs_dir / "line_net_run_014" / "losses.csv"

    # Find the Canny Run 004 folder
    canny_dirs = [
        folder for folder in runs_dir.iterdir()
        if folder.is_dir() and "canny" in folder.name.lower()
        and "004" in folder.name
    ]

    if len(canny_dirs) != 1:
        raise FileNotFoundError(
            f"Expected one Canny Run 004 folder, found: {canny_dirs}"
        )

    canny_csv = canny_dirs[0] / "losses.csv"

    def read_losses(csv_path):
        epochs, train_losses, val_losses = [], [], []

        with open(csv_path, newline="") as file:
            reader = csv.DictReader(file)

            for row in reader:
                # Handles both lowercase and title-case CSV headers
                row = {key.strip().lower().replace(" ", "_"): value
                       for key, value in row.items()}

                epochs.append(int(row.get("epoch", len(epochs) + 1)))
                train_losses.append(float(row["train_loss"]))
                val_losses.append(float(
                    row.get("val_loss", row.get("validation_loss"))
                ))

        return epochs, train_losses, val_losses

    line_epochs, line_train, line_val = read_losses(line_csv)
    canny_epochs, canny_train, canny_val = read_losses(canny_csv)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # LineNet
    axes[0].plot(line_epochs, line_train, label="Training Loss")
    axes[0].plot(line_epochs, line_val, label="Validation Loss")
    axes[0].set_title("LineNet")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True)

    # Canny
    axes[1].plot(canny_epochs, canny_train, label="Training Loss")
    axes[1].plot(canny_epochs, canny_val, label="Validation Loss")
    axes[1].set_title("Canny")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()

    output_path = runs_dir / "loss_comparison.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Saved graph to: {output_path}")


plot_training_losses()
