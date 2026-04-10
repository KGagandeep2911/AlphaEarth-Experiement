from typing import Union
import numpy as np
import torch
import matplotlib.pyplot as plt


def plot_predictions(
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    save_path: Union[str, bytes],
    log_transform: bool = False,
) -> None:
    """
    Plot predicted vs observed comparison (time series + scatter).

    Parameters
    ----------
    y_pred : torch.Tensor
        Predicted values, shape [N, 1].
    y_true : torch.Tensor
        Ground truth values, shape [N, 1].
    save_path : str
        Output image save path.
    log_transform : bool, default False
        If True, applies expm1 inverse transform before plotting.
    """
    if log_transform:
        y_pred = torch.expm1(y_pred)
        y_true = torch.expm1(y_true)

    y_pred = y_pred.detach().float().cpu().squeeze().numpy()
    y_true = y_true.detach().float().cpu().squeeze().numpy()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Time series comparison
    x = np.arange(len(y_pred))
    axes[0].plot(x, y_true, label="Observed", alpha=0.7, linewidth=1.2)
    axes[0].plot(x, y_pred, label="Predicted", alpha=0.7, linewidth=1.2)
    axes[0].set_xlabel("Sample Index")
    axes[0].set_ylabel("Streamflow (mm/day)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Scatter plot
    axes[1].scatter(y_true, y_pred, s=8, alpha=0.5)
    min_val, max_val = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
    axes[1].plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1)
    axes[1].set_xlabel("Observed (mm/day)")
    axes[1].set_ylabel("Predicted (mm/day)")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=96)
    plt.close()
