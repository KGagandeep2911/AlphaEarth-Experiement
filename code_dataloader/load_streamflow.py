import numpy as np
import pandas as pd
from pathlib import Path


def load_streamflow(streamflow_fp, basin_ids, date_ranges=None, log_transform=False,):
    """
    Load multi-basin streamflow and (optionally) apply log1p.

    Parameters
    ----------
    streamflow_fp : str
        CSV path with columns: 'year', 'month', 'day', and one column per basin ID.
    basin_ids : list[str]
        Basin IDs to extract in the given order.
    date_ranges : dict or None
        {'start': 'YYYY-MM-DD', 'end': 'YYYY-MM-DD'}; inclusive slice.
    log_transform : bool
        If True, use np.log1p on non-negative values.

    Returns
    -------
    (np.ndarray, pandas.DatetimeIndex)
        y of shape [T, N] and the aligned DatetimeIndex.
    """
    if not Path(streamflow_fp).exists():
        raise FileNotFoundError(f"Missing file: {streamflow_fp}")
    df = pd.read_csv(streamflow_fp)

    # Date index
    required = {"year", "month", "day"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV missing required date columns: {required}")
    dates = pd.to_datetime(df[["year", "month", "day"]])
    df.index = dates

    # Basin columns
    missing = [bid for bid in basin_ids if bid not in df.columns]
    if missing:
        raise KeyError(
            f"Streamflow CSV missing basin columns: {missing[:5]} ... total {len(missing)} missing"
        )

    # Time slice
    if date_ranges is not None:
        start, end = date_ranges["start"], date_ranges["end"]
        df = df.loc[start:end]

    # Extract matrix [T, N]
    y = df[basin_ids].to_numpy(dtype=np.float32)

    # Apply log transformation if requested
    # log(1+x) ensures all values remain non-negative and handles zero streamflow
    # This transformation reduces the impact of extreme flood events
    if log_transform:
        if (y < 0).any():
            raise ValueError("log1p requested but streamflow contains negative values.")
        y = np.log1p(y)

    return y, df.index
