from typing import Any, Iterable, Tuple, Optional, Callable
import numpy as np
import pandas as pd
import torch
from torch import nn


def _to_ndarray_ystd(y_std: Any):
    """Convert y_std to a basin-ordered ndarray; None passthrough."""
    if y_std is None:
        return None
    if isinstance(y_std, pd.Series):
        return y_std.values
    return np.asarray(y_std)


def validate(
        model: nn.Module,
        loader: Iterable[Tuple[torch.Tensor, ...]],
        criterion: nn.Module,
        y_std: Any,
        device: torch.device,
        loss_uses_std: bool = False,
        batch_to_aef: Optional[Callable] = None,
) -> tuple[float, tuple[Any, Any]]:
    """
    Run a single validation/test pass.

    Parameters
    ----------
    model : nn.Module
        Model already on `device`.
    loader : Iterable
        DataLoader yielding (x, y, s, b, year, month, day) tuples.
    criterion : nn.Module
        Loss function; accepts (y_pred, y_true, q_stds) when loss_uses_std=True.
    y_std : array-like, pd.Series, or None
        Per-basin y standard deviations (used only when loss_uses_std=True).
    device : torch.device
        Evaluation device.
    loss_uses_std : bool, default False
        If True, pass per-basin std to criterion (e.g. NSELoss).
    batch_to_aef : callable, optional
        Callback to extract AEF triplet from a batch.

    Returns
    -------
    (float, (torch.Tensor, torch.Tensor))
        Mean loss and (y_pred_all, y_true_all) concatenated CPU tensors of shape [N, 1].
    """
    model.eval()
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

    preds, trues = [], []

    with torch.no_grad():
        for batch in loader:
            x, y, s, b, year, month, day = batch

            x = x.to(device)
            y = y.to(device)
            s = s.to(device)
            b = b.to(device=device, dtype=torch.long)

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

            total_loss += float(loss.item())
            preds.append(y_pred.detach().cpu())
            trues.append(y.detach().cpu())

            del y_pred, x, y, s, b
            if 'Xb' in locals(): del Xb
            if 'XM' in locals(): del XM
            if 'Mb' in locals(): del Mb

    avg_loss = total_loss / num_batches
    y_pred_all = torch.cat(preds, dim=0)
    y_true_all = torch.cat(trues, dim=0)

    return avg_loss, (y_pred_all, y_true_all)
