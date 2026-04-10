import numpy as np
from typing import List
import torch
from torch.utils.data import Dataset


def create_X(input_data,tw,):
    """
    Build input windows via a sliding window.

    Parameters
    ----------
    input_data : np.ndarray
        Shape [T, V]. - T: total length, V: num features
    tw : int
        Window (sequence) length.

    Returns
    -------
    List[np.ndarray]
        A list of windows, each with shape [tw, V].
    """
    assert input_data.ndim == 2, "input_data should be [T, V]"
    assert len(input_data) >= tw, "T must be >= tw"

    X = []
    L = len(input_data)
    for i in range(L - tw + 1):
        X.append(input_data[i : i + tw])
    return X


def create_Y(target, tw,):
    """
    Build targets aligned to input windows (use window-end value).

    Parameters
    ----------
    target : np.ndarray
        Shape [T,].
    tw : int
        Must match the window size used in create_X.

    Returns
    -------
    List[np.ndarray]
        A list of shape-[1] arrays, each holding y at the window end.
    """
    assert target.ndim == 1, "target should be 1D array [T,]"
    assert len(target) >= tw, "T must be >= tw"

    Y = []
    L = len(target)
    for i in range(L - tw + 1):
        Y.append(target[i + tw - 1 : i + tw])
    return Y


class TimeseriesDataset(Dataset):
    """
    Regional LSTM dataset returning a 7-tuple:
    (x, y, s, b, year, month, day)

    x: float32 [tw, V]
    y: float32 [1]
    s: float32 [S]        (static attributes for basin b)
    b: int64   []         (basin index)
    year/month/day: int16 [] (window-end date)
    """
    def __init__(
            self,
            X_windows: np.ndarray,                 # [N, tw, V]    - All input sequences
            Y_targets: np.ndarray,                 # [N, 1]        - All target values
            static_attr_matrix: np.ndarray,        # [N_basins, S] - Static attributes per basin
            basin_idx_per_sample: np.ndarray,      # [N,]          - Basin ID for each sample
            years: np.ndarray,                     # [N,]
            months: np.ndarray,                    # [N,]
            days: np.ndarray,                      # [N,]
    ):
        assert X_windows.ndim == 3, "X_windows should be [N, tw, V]"
        assert Y_targets.ndim == 2 and Y_targets.shape[1] == 1, "Y_targets should be [N, 1]"
        assert static_attr_matrix.ndim == 2, "static_attr_matrix should be [N_basins, S]"
        assert basin_idx_per_sample.ndim == 1, "basin_idx_per_sample should be [N]"

        N = X_windows.shape[0]
        assert Y_targets.shape[0] == N
        assert basin_idx_per_sample.shape[0] == N
        assert years.shape[0] == months.shape[0] == days.shape[0] == N

        self.X = torch.from_numpy(X_windows.astype(np.float32, copy=False))
        self.Y = torch.from_numpy(Y_targets.astype(np.float32, copy=False))
        self.static_attr = torch.from_numpy(static_attr_matrix.astype(np.float32, copy=False))
        self.basin_idx = torch.from_numpy(basin_idx_per_sample.astype(np.int64, copy=False))

        # Store date components as integer tensors (CPU by default)
        self.years = torch.from_numpy(years.astype(np.int16, copy=False))
        self.months = torch.from_numpy(months.astype(np.int16, copy=False))
        self.days = torch.from_numpy(days.astype(np.int16, copy=False))

        self._N = N

    def __len__(self) -> int:
        return self._N

    def __getitem__(self, idx: int):
        x = self.X[idx]          # [tw, V]
        y = self.Y[idx]          # [1]
        b = self.basin_idx[idx]  # []
        s = self.static_attr[b]  # [S]

        yr = self.years[idx]
        mo = self.months[idx]
        dy = self.days[idx]

        return x, y, s, b, yr, mo, dy


    @property
    def num_samples(self) -> int:
        return self._N

    @property
    def num_basins(self) -> int:
        return self.static_attr.shape[0]
