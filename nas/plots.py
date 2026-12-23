"""Export validation diagnostics without requiring an interactive display."""

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt


def save_curves(history, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for metric, axis in zip(("loss", "macro_f1"), axes):
        for split in ("train", "validation"):
            measured = [row for row in history if row[split] is not None]
            axis.plot([row["epoch"] for row in measured],
                      [row[split][metric] for row in measured], label=split)
        axis.set(xlabel="Epoch", ylabel=metric)
        axis.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_confusion(matrix, path):
    fig, axis = plt.subplots()
    image = axis.imshow(matrix, cmap="Blues")
    axis.set(xlabel="Predicted class", ylabel="True class")
    fig.colorbar(image, ax=axis)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
