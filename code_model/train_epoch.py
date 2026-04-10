from typing import Any, Iterable, Tuple, Optional, Callable
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim import Optimizer
from tqdm import tqdm


def _to_ndarray_ystd(y_std):
    """Convert y_std to a basin-ordered ndarray; None passthrough."""
    if y_std is None:
        return None
    if isinstance(y_std, pd.Series):
        return y_std.values
    return np.asarray(y_std)


def train_epoch(
    epoch: int,
    model: nn.Module,
    loader: Iterable[Tuple[torch.Tensor, ...]],
    criterion: nn.Module,
    optimizer: Optimizer,
    y_std: Any,
    device: torch.device,
    loss_uses_std: bool = False,
    max_norm: float = 1.0,
    batch_to_aef: Optional[Callable] = None,
) -> float:
    """
    Run a single training epoch.

    Parameters
    ----------
    epoch : int
        Current epoch number (for logging only).
    model : nn.Module
        Model already on `device`.
    loader : Iterable
        DataLoader yielding (x, y, s, b, year, month, day) tuples.
    criterion : nn.Module
        Loss function; accepts (y_pred, y_true, q_stds) when loss_uses_std=True.
    optimizer : Optimizer
        PyTorch optimizer.
    y_std : array-like or pd.Series
        Per-basin y standard deviations (length = N_basins).
    device : torch.device
        Training device.
    loss_uses_std : bool, default False
        If True, pass per-basin std to criterion (e.g. NSELoss).
    max_norm : float, default 1.0
        Gradient clipping threshold (L2 norm).

    Returns
    -------
    float
        Mean loss over the epoch.
    """
    model.train()
    total_loss = 0.0

    num_batches = len(loader)
    if num_batches == 0:
        raise RuntimeError("Empty DataLoader")

    if loss_uses_std:
        y_std_arr = _to_ndarray_ystd(y_std)
        assert y_std_arr is not None, "y_std is required when loss_uses_std=True"
        n_basins = loader.dataset.static_attr.shape[0]
        assert len(y_std_arr) == n_basins, \
            f"y_std length {len(y_std_arr)} != DataLoader basin count {n_basins}"
        assert np.isfinite(y_std_arr).all(), "y_std contains NaN or inf"
        y_std_tensor = torch.as_tensor(y_std_arr, device=device, dtype=torch.float32)
    else:
        y_std_tensor = None

    for batch in tqdm(loader, desc=f"Epoch {epoch}", leave=False):
        x, y, s, b, year, month, day = batch

        x = x.to(device)
        y = y.to(device)
        s = s.to(device)
        b = b.to(device=device, dtype=torch.long)

        optimizer.zero_grad(set_to_none=True)

        use_amp = x.is_cuda
        with torch.cuda.amp.autocast(enabled=use_amp, dtype=torch.bfloat16):
            if batch_to_aef is not None:
                Xb, XM, Mb = batch_to_aef(batch, device)
                y_pred = model(x, s, aef_triplet=(Xb, XM, Mb))
            else:
                y_pred = model(x, s)

            if loss_uses_std:
                batch_y_std = y_std_tensor.index_select(0, b).unsqueeze(1).to(dtype=y.dtype)
                loss = criterion(y_pred, y, batch_y_std)
            else:
                loss = criterion(y_pred, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if max_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
        optimizer.step()

        total_loss += float(loss.item())

    avg_loss = total_loss / len(loader)

    return avg_loss
