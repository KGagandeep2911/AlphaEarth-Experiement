from typing import Any, Callable, Optional
from pathlib import Path
import time
import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler

from code_model.train_epoch import train_epoch
from code_model.validate import validate
from code_model.plot_predictions import plot_predictions


def train_model(
    model: nn.Module,
    train_loader: Any,
    valid_loader: Any,
    y_std: Any,
    criterion: nn.Module,
    optimizer: Optimizer,
    scheduler: _LRScheduler,
    device: torch.device,
    epochs: int,
    log_transform_y: bool,
    loss_uses_std: bool = False,
    plot_every: int = 5,
    log_print: Callable[[str], None] = None,
    ckpt_dir: Path = None,
    plot_dir: Path = None,
    batch_to_aef: Optional[Callable] = None,
) -> None:
    """
    Main training loop: train, validate, log, save checkpoints, and plot.

    Parameters
    ----------
    model : nn.Module
        Model to train.
    train_loader, valid_loader : DataLoader
        Training and validation data loaders.
    y_std : array-like, pd.Series, or None
        Per-basin y standard deviations (used only when loss_uses_std=True).
    criterion : nn.Module
        Loss function.
    optimizer : Optimizer
        PyTorch optimizer.
    scheduler : _LRScheduler
        Learning rate scheduler.
    device : torch.device
        Training / validation device.
    epochs : int
        Total number of training epochs.
    log_transform_y : bool
        Whether log1p was applied to y (affects plot inverse transform).
    loss_uses_std : bool, default False
        If True, pass per-basin std to criterion.
    plot_every : int, default 5
        Plot validation predictions every N epochs; <=0 disables plotting.
    log_print : callable, optional
        Logging function; defaults to built-in print.
    ckpt_dir : Path, optional
        Checkpoint save directory; None disables saving.
    plot_dir : Path, optional
        Plot output directory.
    batch_to_aef : callable, optional
        Callback to extract AEF triplet from a batch.
    """
    if log_print is None:
        log_print = print

    log_print("Epoch |   Train Loss   |   Valid Loss   |     LR     |  Time(s)")

    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    if plot_dir is not None:
        plot_dir.mkdir(parents=True, exist_ok=True)

    model = model.to(device)

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        train_loss = train_epoch(
            epoch=epoch,
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            y_std=y_std,
            device=device,
            loss_uses_std=loss_uses_std,
            batch_to_aef=batch_to_aef,
        )

        valid_loss, (y_pred_all, y_true_all) = validate(
            model=model,
            loader=valid_loader,
            criterion=criterion,
            y_std=y_std,
            device=device,
            loss_uses_std=loss_uses_std,
            batch_to_aef=batch_to_aef,
        )

        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]
        t1 = time.perf_counter()
        log_print(f"{epoch:5d} | {train_loss:13.6f} | {valid_loss:13.6f} | {current_lr:9.3e} | {t1 - t0:7.2f}")

        if ckpt_dir is not None:
            ckpt_path = ckpt_dir / f"model_epoch_{epoch:03d}.pt"
            torch.save(model.state_dict(), ckpt_path)

        if (plot_every is not None) and (plot_every > 0) and (epoch % plot_every == 0) and (plot_dir is not None):
            plot_path = plot_dir / f"predictions_epoch_{epoch:03d}.jpg"
            plot_predictions(y_pred_all, y_true_all, plot_path, log_transform=log_transform_y)
