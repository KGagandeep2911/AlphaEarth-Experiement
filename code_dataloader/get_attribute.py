import numpy as np
import pandas as pd


def get_attribute(basin_list, file_attribute, cat_vars=None):
    """
    Load and preprocess basin's static attributes.

    Parameters
    ----------
    basin_list : list[str]
        Ordered basin IDs to align attributes with.
    file_attribute : str
        Path to CSV containing attributes with a 'station_id' column.
    cat_vars : list[str] or None
        Categorical columns to one-hot encode (only those present are used).

    Returns
    -------
    np.ndarray
        Float32 array of shape [N, S], aligned with `basin_list`.
    """
    df = pd.read_csv(file_attribute)

    # Ensure station_id is present and unique
    if "station_id" not in df.columns:
        raise KeyError(f"'station_id' column not found in {file_attribute}")
    if df["station_id"].duplicated().any():
        dup = df["station_id"][df["station_id"].duplicated()].unique().tolist()[:5]
        raise ValueError(f"Duplicate station_id detected: {dup}")

    df = df.set_index("station_id")

    # Verify basin_list coverage
    missing = [bid for bid in basin_list if bid not in df.index]
    if missing:
        raise KeyError(f"Attributes file missing basin IDs: {missing[:5]} ...")

    # Reorder to match basin_list
    df = df.loc[basin_list]

    # Split categorical and numeric
    if cat_vars:
        cat_vars = [c for c in cat_vars if c in df.columns]
    else:
        cat_vars = []
    num_vars = [c for c in df.columns if c not in cat_vars]

    # Normalize numeric columns (z-score, safe for zero std)
    X_num = df[num_vars].astype(np.float32)
    std = X_num.std(ddof=0)
    std_safe = std.replace(0, 1.0)
    X_num = (X_num - X_num.mean()) / std_safe
    X_num = X_num.fillna(0.0)

    # One-hot encode categorical columns
    if cat_vars:
        X_cat = pd.get_dummies(df[cat_vars].astype(str), dtype=np.float32)
        X = pd.concat([X_num, X_cat], axis=1)
    else:
        X = X_num

    return X.to_numpy(dtype=np.float32)
