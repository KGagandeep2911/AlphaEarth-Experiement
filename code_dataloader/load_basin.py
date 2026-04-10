def load_basin_ids(file_path="basin_list.txt"):
    """
    Load basin IDs from a plain text file.

    Parameters
    ----------
    file_path : str
        Path to a text file; each non-empty line is a basin ID.

    Returns
    -------
    list[str]
        Basin IDs in file order.
    """
    with open(file_path, "r", encoding="utf-8") as f:
        basin_ids = [s for s in (line.strip() for line in f) if s]
    return basin_ids
