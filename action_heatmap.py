from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def save_action_heatmap(
    action_counts: np.ndarray,
    output_path: str | Path = "action_counts_heatmap.png",
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    figure_width = max(6.0, action_counts.shape[1] * 1.4 + 2.5)
    figure_height = max(4.5, action_counts.shape[0] * 0.55 + 1.8)
    figure, axis = plt.subplots(figsize=(figure_width, figure_height))
    image = axis.imshow(action_counts, aspect="auto", cmap="viridis")

    axis.set_title("Action selections by batch")
    axis.set_xlabel("Action")
    axis.set_ylabel("Batch")
    axis.set_xticks(np.arange(action_counts.shape[1]))
    axis.set_xticklabels([str(action) for action in range(action_counts.shape[1])])
    axis.set_yticks(np.arange(action_counts.shape[0]))
    axis.set_yticklabels([str(batch + 1) for batch in range(action_counts.shape[0])])

    midpoint = (float(action_counts.min()) + float(action_counts.max())) / 2
    for batch, action in np.ndindex(action_counts.shape):
        value = int(action_counts[batch, action])
        axis.text(
            action,
            batch,
            f"{value:,}",
            ha="center",
            va="center",
            color="white" if value <= midpoint else "black",
        )

    colorbar = figure.colorbar(image, ax=axis)
    colorbar.set_label("Number of selections")
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return output_path
