from pathlib import Path
import numpy as np
import pandas as pd


def load_forcing(dynamic_dir, basin_ids, date_ranges, mean_std, variables, date_index,):
    """
    Load and standardize multiple meteorological forcing variables for regional modeling.

    Parameters
    ----------
    dynamic_dir : str or pathlib.Path
        Directory containing CSVs named "<var>.csv" with columns 'year','month','day' and one column per basin ID.
    basin_ids : list[str]
        Basin IDs to extract in the given order.
    date_ranges : dict or None
        {'start': 'YYYY-MM-DD', 'end': 'YYYY-MM-DD'}; inclusive. Ignored if `date_index` is provided.
    mean_std : dict
        Per-variable normalization stats from TRAIN only: {var: {'mean': float, 'std': float}}.
    variables : list[str]
        Variable names; order defines the last dim of output.
    date_index : pandas.DatetimeIndex or None
        External master timeline; overrides `date_ranges`. All variable CSVs must cover it.

    Returns
    -------
    (np.ndarray, pandas.DatetimeIndex)
        X of shape [T, N, V] and the aligned DatetimeIndex.
    """
    dynamic_dir = Path(dynamic_dir)

    if not isinstance(variables, (list, tuple)) or len(variables) == 0:
        raise ValueError("variables must be a non-empty list/tuple")
    if not all(isinstance(v, str) and v.strip() for v in variables):
        raise TypeError("variables must be non-empty strings")

    if mean_std is None:
        raise ValueError("mean_std required (per-variable {mean, std}), computed from training period only.")
    missing_stats = [v for v in variables if v not in mean_std]
    if missing_stats:
        raise KeyError(f"mean_std missing variables: {missing_stats}")

    # Reference file for temporal index and sanity checks
    first_fp = dynamic_dir / f"{variables[0]}.csv"
    if not first_fp.exists():
        raise FileNotFoundError(f"Missing file: {first_fp}")
    df0 = pd.read_csv(first_fp)

    # Build or adopt the timeline
    if date_index is not None:
        sel_index = pd.DatetimeIndex(date_index)
    else:
        required = {"year", "month", "day"}
        if not required.issubset(df0.columns):
            raise ValueError(f"{first_fp.name} missing required date columns: {required}")
        dates0 = pd.to_datetime(df0[["year", "month", "day"]])
        df0.index = dates0

        if date_ranges is not None:
            start, end = date_ranges["start"], date_ranges["end"]
            sel_index = df0.loc[start:end].index
        else:
            sel_index = df0.index

    # Verify basins exist in the first file
    missing_basin_cols = [bid for bid in basin_ids if bid not in df0.columns]
    if missing_basin_cols:
        raise KeyError(
            f"{first_fp.name} missing basin columns: {missing_basin_cols[:5]} ... total {len(missing_basin_cols)} missing"
        )

    # Initialize output tensor
    T = len(sel_index)
    N = len(basin_ids)
    V = len(variables)
    X = np.empty((T, N, V), dtype=np.float32)

    # Process each variable
    for k, var in enumerate(variables):
        fp = dynamic_dir / f"{var}.csv"
        if not fp.exists():
            raise FileNotFoundError(f"Missing file: {fp}")
        df = pd.read_csv(fp)

        # Create datetime index for alignment
        required = {"year", "month", "day"}
        if not required.issubset(df.columns):
            raise ValueError(f"{fp.name} missing required date columns: {required}")
        dti = pd.to_datetime(df[["year", "month", "day"]])
        df.index = dti

        # Align to shared timeline
        df = df.loc[sel_index]

        # Check missing after alignment (prevents silent NaNs)
        if df[basin_ids].isna().any().any():
            raise ValueError(f"{fp.name} has missing values for selected index after alignment")

        # Basin existence check
        miss = [bid for bid in basin_ids if bid not in df.columns]
        if miss:
            raise KeyError(f"{fp.name} missing basin columns: {miss[:5]} ... total {len(miss)} missing")

        # Extract [T, N] in specified order
        arr = df[basin_ids].to_numpy(dtype=np.float32)

        # Z-score using TRAIN stats
        mu = float(mean_std[var]["mean"])
        sd = float(mean_std[var]["std"])
        if sd == 0.0:
            sd = 1.0  # avoid division by zero; constant series after normalization -> zeros

        X[:, :, k] = (arr - mu) / sd

    return X, sel_index
