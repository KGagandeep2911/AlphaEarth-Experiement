import numpy as np
import pandas as pd
from math import ceil
from pathlib import Path
import torch
from torch.utils.data import DataLoader, BatchSampler

from code_dataloader.load_basin import load_basin_ids
from code_dataloader.create_dataloader import create_X, create_Y, TimeseriesDataset
from code_dataloader.get_attribute import get_attribute
from code_dataloader.load_streamflow import load_streamflow
from code_dataloader.compute_mean_std_forcing import compute_mean_std_forcing
from code_dataloader.load_forcing import load_forcing


class BasinYearBatchSampler(BatchSampler):
    """
    Each mini-batch comes from a single (basin, year) group.

    Groups by (basin, year), then chunks indices within each group by batch_size.
    """

    def __init__(
        self,
        basin_idx,   # np.ndarray [N,]  basin index per sample (int)
        years,       # np.ndarray [N,]  year per sample (int)
        batch_size=16,
        shuffle=False,
        drop_last=False,
        seed=None,
    ):
        assert basin_idx.shape[0] == years.shape[0], "basin_idx and years length mismatch"
        self.batch_size = int(max(1, batch_size))
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)

        # Build groups: (b, y) -> [sample indices...]
        self.groups = {}
        for i, (b, y) in enumerate(zip(basin_idx.tolist(), years.tolist())):
            self.groups.setdefault((int(b), int(y)), []).append(int(i))
        self.group_keys = list(self.groups.keys())

        # RNG (reproducible)
        self._base_seed = int(seed) if seed is not None else int(np.random.SeedSequence().entropy)
        self._epoch = 0
        self._rng = np.random.default_rng(self._base_seed)

    def set_batch_size(self, batch_size):
        """Dynamically change group chunk size without rebuilding DataLoader."""
        self.batch_size = int(max(1, batch_size))

    def set_epoch(self, epoch):
        """Reset RNG per epoch for shuffling."""
        self._epoch = int(epoch)
        self._rng = np.random.default_rng(int(self._base_seed) ^ int(self._epoch))

    def __iter__(self):
        keys = self.group_keys[:]
        if self.shuffle:
            self._rng.shuffle(keys)

        for k in keys:
            idxs = self.groups[k][:]

            if self.shuffle:
                self._rng.shuffle(idxs)

            n = len(idxs)
            step = self.batch_size
            end = (n // step) * step if self.drop_last else n

            for i in range(0, end, step):
                chunk = idxs[i : i + step]
                if len(chunk) == 0:
                    continue
                yield chunk

    def __len__(self):
        def chunks(n):
            if n <= 0:
                return 0
            return (n // self.batch_size) if self.drop_last else ceil(n / self.batch_size)

        return sum(chunks(len(v)) for v in self.groups.values())


def _check_split_keys(date_ranges):
    """
    Validate and normalize date_ranges: {'start': 'YYYY-MM-DD', 'end': 'YYYY-MM-DD'}.

    Returns (start_str, end_str) in ISO format.
    """
    if date_ranges is None:
        raise ValueError("date_ranges must not be None.")
    if "start" not in date_ranges or "end" not in date_ranges:
        raise KeyError(
            "date_ranges must include 'start' and 'end'. "
            f"Got keys: {list(date_ranges.keys())}"
        )

    try:
        s = pd.to_datetime(date_ranges["start"])
        e = pd.to_datetime(date_ranges["end"])
    except Exception:
        raise ValueError(
            f"Unparseable dates: start={date_ranges['start']}, end={date_ranges['end']}"
        )

    if s > e:
        raise ValueError(f"'start' must be <= 'end' (got {s} > {e})")

    return s.strftime("%Y-%m-%d"), e.strftime("%Y-%m-%d")


def _build_samples_with_static(
    X_mat,                 # np.ndarray [T, N, V]
    y_mat,                 # np.ndarray [T, N]
    static_attr,           # np.ndarray [N, S]
    time_step,             # int window length
    date_index,            # pandas.DatetimeIndex (len T) or None
):
    """
    Convert aligned matrices into sliding-window samples for regional LSTM.

    Returns:
      X_all [Ns, tw, V], Y_all [Ns, 1], B_all [Ns], S_mat [N, S],
      (years [Ns], months [Ns], days [Ns])
    """
    T, N, V = X_mat.shape
    assert X_mat.ndim == 3, f"X_mat must be 3D [T,N,V], got {X_mat.shape}"
    assert y_mat.ndim == 2, f"y_mat must be 2D [T,N], got {y_mat.shape}"
    assert y_mat.shape == (T, N), f"y_mat shape {y_mat.shape} != ({T},{N})"
    assert static_attr.ndim == 2 and static_attr.shape[0] == N, f"static_attr first dim {static_attr.shape[0]} != N={N}"
    assert date_index is not None, "date_index is required"
    assert isinstance(date_index, pd.DatetimeIndex), "date_index must be a pandas.DatetimeIndex"
    assert len(date_index) == T, f"date_index length {len(date_index)} != T={T}"
    assert isinstance(time_step, int) and time_step >= 1, "time_step must be an integer >= 1"
    if T < time_step:
        raise ValueError(f"T={T} < time_step={time_step}: cannot build sliding windows")

    X_list, Y_list, B_list = [], [], []
    Yr_list, Mo_list, Dy_list = [], [], []

    # Per-basin sliding windows
    for b in range(N):
        X_b = X_mat[:, b, :]               # [T, V]
        y_b = y_mat[:, b]                  # [T]

        Xw = create_X(X_b, time_step)      # [T - tw + 1, tw, V]
        Yw = create_Y(y_b, time_step)      # [T - tw + 1, 1]

        n_win = len(Yw)
        if n_win == 0:
            continue

        X_list.append(np.stack(Xw, axis=0))                     # [n_win, tw, V]
        y_arr = np.asarray(Yw, dtype=np.float32).reshape(-1)    # -> 1D
        Y_list.append(y_arr[:, None])                           # -> [n_win, 1]
        B_list.append(np.full((n_win,), b, dtype=np.int64))     # [n_win]

        end_ids = np.arange(time_step - 1, time_step - 1 + n_win, dtype=np.int64)
        years = date_index.year.values[end_ids].astype(np.int16, copy=False)
        months = date_index.month.values[end_ids].astype(np.int16, copy=False)
        days = date_index.day.values[end_ids].astype(np.int16, copy=False)
        Yr_list.append(years)
        Mo_list.append(months)
        Dy_list.append(days)

    if len(X_list) == 0:
        raise RuntimeError("No sliding-window samples. Check date ranges and time_step.")

    X_all = np.concatenate(X_list, axis=0).astype(np.float32, copy=False)
    Y_all = np.concatenate(Y_list, axis=0).astype(np.float32, copy=False)
    B_all = np.concatenate(B_list, axis=0).astype(np.int64, copy=False)
    Yr_all = np.concatenate(Yr_list, axis=0)
    Mo_all = np.concatenate(Mo_list, axis=0)
    Dy_all = np.concatenate(Dy_list, axis=0)

    return X_all, Y_all, B_all, static_attr.astype(np.float32, copy=False), (Yr_all, Mo_all, Dy_all)


def pre_data(
    *,
    batch_size,
    is_train,
    mean_std_forcings,  # dict or None; training stats {var: {"mean": float, "std": float}}
    date_ranges,        # dict {'start': 'YYYY-MM-DD', 'end': 'YYYY-MM-DD'}
    time_step,
    log_transform_y,
    dynamic_dir,
    streamflow_fp,
    attributes_fp,
    basin_list_fp,
    attributes,         # attributes can be: None, str path, Path, pandas.DataFrame, or numpy.ndarray
    cat_vars,           # list[str]
    variables,          # list[str]
):
    """
    Returns:
      loader: DataLoader (each batch from a single (basin, year), yielding 7-tuples)
      y_std_per_basin: np.ndarray or None (training only)
      mean_std_forcings: dict of training stats (echoed through for eval)
      basin_ids: list[str]
    """
    basin_ids = load_basin_ids(str(basin_list_fp))
    if not isinstance(basin_ids, list) or len(basin_ids) == 0:
        raise ValueError(f"No basin IDs loaded from {basin_list_fp!s}")
    if not all(isinstance(b, str) and b.strip() for b in basin_ids):
        raise TypeError("All basin IDs must be non-empty strings")

    # 1) Forcing normalization statistics (STRICT: eval must provide stats)
    if mean_std_forcings is None:
        if is_train:
            stats_range = {"start": date_ranges["start"], "end": date_ranges["end"]}
            mean_std_forcings = compute_mean_std_forcing(
                dynamic_dir=dynamic_dir,
                basin_ids=basin_ids,
                date_ranges=stats_range,
                variables=variables,
            )
        else:
            raise ValueError(
                "mean_std_forcings is required when is_train=False. "
                "Do NOT compute stats on eval splits; pass training statistics explicitly."
            )

    # 2) Normalize/validate requested date range
    s_norm, e_norm = _check_split_keys(date_ranges)
    date_ranges = {"start": s_norm, "end": e_norm}

    # 3) Load static attributes (either preprocess CSV or use provided/serialized data)
    if attributes is None:
        static_attr = get_attribute(
            basin_list=basin_ids,
            file_attribute=str(attributes_fp),
            cat_vars=cat_vars,
        )  # -> float32 [N, S], row order == basin_ids
    else:
        if isinstance(attributes, (str, Path)):
            df_attr = pd.read_csv(attributes, index_col=0)
            missing = [bid for bid in basin_ids if bid not in df_attr.index]
            if missing:
                raise KeyError(
                    f"Pre-saved attributes missing basin IDs (up to 5): {missing[:5]}"
                )
            df_attr = df_attr.loc[basin_ids]
            static_attr = df_attr.to_numpy(dtype=np.float32, copy=False)
        elif isinstance(attributes, pd.DataFrame):
            missing = [bid for bid in basin_ids if bid not in attributes.index]
            if missing:
                raise KeyError(
                    f"Provided DataFrame attributes missing basin IDs (up to 5): {missing[:5]}"
                )
            static_attr = attributes.loc[basin_ids].to_numpy(dtype=np.float32, copy=False)
        elif isinstance(attributes, np.ndarray):
            static_attr = attributes.astype(np.float32, copy=False)
            if static_attr.shape[0] != len(basin_ids):
                raise ValueError(
                    f"`attributes` rows ({static_attr.shape[0]}) must equal number of basins ({len(basin_ids)})."
                )
        else:
            raise TypeError(
                "Unsupported type for `attributes`. Expected None | str | Path | pandas.DataFrame | numpy.ndarray."
            )

    # 4) Streamflow std (training only) to avoid leakage
    if is_train:
        y_train_for_std, _ = load_streamflow(
            streamflow_fp=streamflow_fp,
            basin_ids=basin_ids,
            date_ranges=date_ranges,
            log_transform=log_transform_y,
        )
        y_std_arr = np.std(y_train_for_std, axis=0).astype(np.float32)        # [N,]
        y_std_per_basin = pd.Series(y_std_arr, index=basin_ids, name="y_std") # [N] with index
    else:
        y_std_per_basin = None

    # 5) Load streamflow for requested split
    y_mat, date_index_sf = load_streamflow(
        streamflow_fp=streamflow_fp,
        basin_ids=basin_ids,
        date_ranges=date_ranges,
        log_transform=log_transform_y,
    )

    # 6) Load forcings for requested split (normalized with training stats)
    X_mat, date_index_fx = load_forcing(
        dynamic_dir=dynamic_dir,
        basin_ids=basin_ids,
        date_ranges=date_ranges,
        mean_std=mean_std_forcings,
        variables=variables,
        date_index=date_index_sf,  # force alignment to streamflow
    )  # X_mat: [T, N, V]

    T_x, N_x, V_x = X_mat.shape
    T_y, N_y = y_mat.shape

    assert T_x == T_y, f"Time length mismatch: forcing T={T_x} vs streamflow T={T_y}"
    assert N_x == N_y == len(basin_ids), f"Basin count mismatch: X:{N_x}, y:{N_y}, ids:{len(basin_ids)}"
    assert V_x == len(variables), f"Variable count mismatch: X has {V_x}, but variables={len(variables)}"
    assert T_x >= time_step, f"time_step={time_step} exceeds available timesteps T={T_x}"

    if (date_index_sf is not None) and (date_index_fx is not None):
        if not date_index_fx.equals(date_index_sf):
            raise AssertionError(
                "DatetimeIndex mismatch between forcings and streamflow. "
                "Pass streamflow dates into load_forcing (date_index=...) to align explicitly."
            )

    # 7) Build samples (sliding windows + static attributes)
    X_all, Y_all, B_all, S_mat, (Yrs, Mos, Dys) = _build_samples_with_static(
        X_mat=X_mat,
        y_mat=y_mat,
        static_attr=static_attr,
        time_step=time_step,
        date_index=date_index_sf,
    )
    Ns, tw, V = X_all.shape

    assert Y_all.shape == (Ns, 1), f"Y_all shape mismatch: expected {(Ns, 1)}, got {Y_all.shape}"
    assert B_all.shape == (Ns,), f"B_all shape mismatch: expected {(Ns,)}, got {B_all.shape}"
    assert S_mat.shape[0] == N_x, f"Static attr rows {S_mat.shape[0]} != num basins {N_x}"

    # 8) Build dataset
    dataset = TimeseriesDataset(
        X_windows=X_all,
        Y_targets=Y_all,
        static_attr_matrix=S_mat,
        basin_idx_per_sample=B_all,
        years=Yrs,
        months=Mos,
        days=Dys,
    )

    # Sanity: basin idx range
    assert int(dataset.basin_idx.min()) >= 0 and int(dataset.basin_idx.max()) < dataset.static_attr.shape[0], \
        "basin_idx out of range for static_attr"

    # 9) DataLoader with basin-year sampler
    # sampler = BasinYearBatchSampler(
    #     basin_idx=B_all,
    #     years=Yrs,
    #     shuffle=is_train,
    #     batch_size=batch_size,
    # )
    # loader = DataLoader(
    #     dataset,
    #     batch_sampler=sampler,
    #     pin_memory=True,
    # )
    # 9) DataLoader (no basin–year grouping; batches mix basins and years)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,  # shuffle for training; False for eval/test
        drop_last=False,  # set True if uniform batch size is needed
        pin_memory=True,
    )

    return loader, y_std_per_basin, mean_std_forcings, basin_ids
