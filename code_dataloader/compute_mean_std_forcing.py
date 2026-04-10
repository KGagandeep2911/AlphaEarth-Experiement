import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict

def compute_mean_std_forcing(dynamic_dir, basin_ids, date_ranges, variables):
    """Compute global mean and std for each forcing variable over the TRAIN period.

    Parameters
    ----------
    dynamic_dir : str or pathlib.Path
        Folder containing one CSV per variable named "{variable}.csv". CSVs must have
        columns "year", "month", "day" and one column per basin id.
    basin_ids : List[str]
        Basin IDs to include. Each must exist as a column in every CSV.
    date_ranges : Dict[str, str]
        Keys "start" and "end" in ISO format (YYYY-MM-DD). Inclusive slice.
    variables : List[str]
        Variable basenames (without ".csv").

    Returns
    -------
    Dict[str, Dict[str, float]]
        Mapping {variable: {"mean": float, "std": float}} using population std (ddof=0).
        If std is 0 or non‑finite, it is set to 1.0.
    """
    if not variables:
        raise ValueError("`variables` must be a non-empty list.")
    if "start" not in date_ranges or "end" not in date_ranges:
        raise ValueError("`date_ranges` must contain keys 'start' and 'end'.")

    start = pd.to_datetime(date_ranges["start"])
    end = pd.to_datetime(date_ranges["end"])
    if start > end:
        raise ValueError(f"'start' must be <= 'end' (got {start} > {end}).")

    root = Path(dynamic_dir)
    stats: Dict[str, Dict[str, float]] = {}

    for var in variables:
        # Resolve path and read
        path = root / f"{var}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing file: {path}")
        df = pd.read_csv(path)

        # Validate required date columns
        required = {"year", "month", "day"}
        missing = required - set(df.columns)
        if missing:
            req = ", ".join(sorted(required))
            mis = ", ".join(sorted(missing))
            raise KeyError(
                f"{path.name} missing date columns: {mis} (need: {req})"
            )

        # Build datetime index
        dt = pd.to_datetime(df[["year", "month", "day"]], errors="raise")
        df.index = dt

        # Slice TRAIN period and validate
        df_train = df.loc[start:end]
        if df_train.empty:
            raise RuntimeError(
                f"{path.name}: empty TRAIN slice [{start.date()} .. {end.date()}]."
            )

        # Ensure all basins exist
        missing_basins = [b for b in basin_ids if b not in df_train.columns]
        if missing_basins:
            preview = ", ".join(missing_basins[:5])
            raise KeyError(
                f"{path.name} missing basin columns ({len(missing_basins)}). First: {preview}"
            )

        # Extract and flatten values
        arr = df_train[basin_ids].to_numpy(dtype=np.float32, copy=False).ravel()

        # Basic sanity checks
        if np.isnan(arr).any():
            raise AssertionError(
                f"{path.name}: NaN in TRAIN slice for variable '{var}'."
            )
        if not np.isfinite(arr).all():
            raise AssertionError(
                f"{path.name}: non-finite values (inf/-inf) in TRAIN slice for '{var}'."
            )

        # Compute stats
        mu = float(np.mean(arr))
        sd = float(np.std(arr, ddof=0))
        if sd == 0.0 or not np.isfinite(sd):
            sd = 1.0

        stats[var] = {"mean": mu, "std": sd}

    return stats
