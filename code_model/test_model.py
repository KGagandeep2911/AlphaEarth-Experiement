from typing import Dict, List, Tuple, Optional, Callable
from pathlib import Path
import numpy as np
import pandas as pd
import torch


def load_weights(
        model: torch.nn.Module,
        ckpt_path: Path,
        device: torch.device,
        strict: bool = True,
) -> None:
    state = torch.load(ckpt_path, map_location=device)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state, strict=strict)


def calc_nse(obs: np.ndarray, pred: np.ndarray) -> float:
    """Nash-Sutcliffe Efficiency (NSE)."""
    if obs.size == 0:
        return np.nan
    denom = np.sum((obs - obs.mean()) ** 2)
    if denom <= 0:
        return np.nan
    return 1.0 - np.sum((pred - obs) ** 2) / denom


def calc_kge(obs: np.ndarray, pred: np.ndarray) -> float:
    """Kling-Gupta Efficiency (KGE): 1 - sqrt((r-1)^2 + (alpha-1)^2 + (beta-1)^2)"""
    if obs.size == 0:
        return np.nan
    mu_o, mu_p = obs.mean(), pred.mean()
    std_o, std_p = obs.std(ddof=0), pred.std(ddof=0)
    if std_o <= 0 or std_p <= 0 or obs.size < 2:
        return np.nan
    r = np.corrcoef(obs, pred)[0, 1]
    alpha = std_p / std_o
    beta = mu_p / mu_o if mu_o != 0 else np.nan
    if not np.isfinite(r) or not np.isfinite(alpha) or not np.isfinite(beta):
        return np.nan
    return 1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2)


@torch.no_grad()
def test_model(
        model: torch.nn.Module,
        test_loader,
        basin_ids: List[str],
        out_dir: Path,
        device: torch.device,
        log_transform_y: bool = False,
        clamp_nonneg: bool = True,
        ckpt_path: Optional[Path] = None,
        log_print: Optional[Callable[[str], None]] = None,
        batch_to_aef: Optional[Callable] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run inference on test_loader, aggregate predictions per basin, and save results.
    Outputs per-basin obs/pred CSVs (with date), per-basin metrics (NSE, KGE),
    and a summary CSV.
    """
    if log_print is None:
        log_print = print

    out_dir = Path(out_dir)
    result_dir = out_dir / "test_results"
    pred_dir = result_dir / "per_basin_csv"
    metric_dir = result_dir / "metrics"
    pred_dir.mkdir(parents=True, exist_ok=True)
    metric_dir.mkdir(parents=True, exist_ok=True)

    model = model.to(device)
    if ckpt_path is not None:
        load_weights(model, ckpt_path, device=device, strict=True)
        log_print(f"Loaded weights from: {ckpt_path}")

    model.eval()
    num_basins = len(basin_ids)

    # z_attr output directory
    z_dir = out_dir / "per_basin_z_attr"
    z_dir.mkdir(parents=True, exist_ok=True)

    # basin -> { year -> [sum_vec, count] }
    per_basin_z: Dict[int, Dict[int, List]] = {i: {} for i in range(num_basins)}

    # Hook into LSTM to capture z_attr before temporal broadcasting
    _attr_dim = int(getattr(model, "attribute_embed"))
    _z_capture = {}

    def _lstm_pre_hook(mod, inp):
        x_cat = inp[0]
        z_b = x_cat[..., -_attr_dim:]
        _z_capture["batch"] = z_b[:, 0, :].detach().float().cpu()

    _hook = model.lstm.register_forward_pre_hook(_lstm_pre_hook)

    per_basin: Dict[int, Dict[str, List]] = {
        i: {"obs": [], "pred": [], "date": []} for i in range(num_basins)
    }

    # Inference and per-basin aggregation
    for batch in test_loader:
        x, y, s, b, year, month, day = batch
        # print("[CALLER] x var:", float(x.var()))
        # print("[CALLER] x_last_t var:", float(x[:, -1, :].var()))

        x = x.to(device)
        y = y.to(device)
        s = s.to(device)

        use_amp = x.is_cuda
        with torch.cuda.amp.autocast(enabled=use_amp, dtype=torch.bfloat16):
            if batch_to_aef is not None:
                Xb, XM, Mb = batch_to_aef(batch, device)
                y_hat = model(x, s, aef_triplet=(Xb, XM, Mb))
            else:
                y_hat = model(x, s)

        if log_transform_y:
            y_hat = torch.expm1(y_hat)
            y = torch.expm1(y)

        if clamp_nonneg:
            # y_before = y_hat.detach()
            # neg_ratio = (y_before < 0).float().mean().item()
            # print("[PRED] neg_ratio_before_clamp:", neg_ratio, "mean:", y_before.mean().item(), "std:", y_before.std().item())
            y_hat = torch.clamp(y_hat, min=0.0)

        y_hat_np = y_hat.detach().float().cpu().squeeze(1).numpy()
        y_true_np = y.detach().float().cpu().squeeze(1).numpy()
        b_idx_np = b.detach().cpu().numpy()

        y_np = year.detach().cpu().numpy().astype(int)
        m_np = month.detach().cpu().numpy().astype(int)
        d_np = day.detach().cpu().numpy().astype(int)
        date_np = np.array([f"{yy:04d}-{mm:02d}-{dd:02d}" for yy, mm, dd in zip(y_np, m_np, d_np)], dtype=object)

        # Accumulate z_attr per basin per year
        z_batch = _z_capture["batch"].numpy()
        for i in range(len(b_idx_np)):
            bi  = int(b_idx_np[i])
            yy  = int(y_np[i])
            vec = z_batch[i]
            slot = per_basin_z[bi].get(yy)
            if slot is None:
                per_basin_z[bi][yy] = [vec.copy(), 1]
            else:
                slot[0] += vec
                slot[1] += 1

        for i in range(len(b_idx_np)):
            bi = int(b_idx_np[i])
            per_basin[bi]["obs"].append(float(y_true_np[i]))
            per_basin[bi]["pred"].append(float(y_hat_np[i]))
            per_basin[bi]["date"].append(date_np[i])

    # 1) Save per-basin obs/pred CSV
    for bi in range(num_basins):
        basin = basin_ids[bi]
        obs_arr = np.array(per_basin[bi]["obs"], dtype=np.float32)
        pred_arr = np.array(per_basin[bi]["pred"], dtype=np.float32)
        date_arr = np.array(per_basin[bi]["date"], dtype=object)

        df_basin = pd.DataFrame({
            "date": date_arr,
            "obs": obs_arr,
            "pred": pred_arr,
        })
        df_basin.to_csv(pred_dir / f"{basin}.csv", index=False, encoding="utf-8")

        # Save per-basin z_attr matrix (attribute_embed x num_years)
        z_map = per_basin_z[bi]
        if len(z_map) > 0:
            years = sorted(z_map.keys())
            mat = np.column_stack([
                (z_map[yy][0] / max(z_map[yy][1], 1)).astype(np.float32)
                for yy in years
            ])
            df_z = pd.DataFrame(mat, columns=[str(yy) for yy in years])
            df_z.to_csv(z_dir / f"{basin}_z_attr.csv", index=False, encoding="utf-8")

    # 2) Compute per-basin NSE and KGE
    rows = []
    for bi in range(num_basins):
        basin = basin_ids[bi]
        obs_arr = np.asarray(per_basin[bi]["obs"], dtype=np.float64)
        pred_arr = np.asarray(per_basin[bi]["pred"], dtype=np.float64)
        nse = calc_nse(obs_arr, pred_arr)
        kge = calc_kge(obs_arr, pred_arr)
        rows.append({
            "basin_id": basin,
            "n_samples": int(obs_arr.size),
            "nse": np.float32(nse) if np.isfinite(nse) else np.nan,
            "kge": np.float32(kge) if np.isfinite(kge) else np.nan,
        })
    df_metrics = pd.DataFrame(rows).sort_values("basin_id")
    df_metrics.to_csv(metric_dir / "per_basin_metrics.csv", index=False, encoding="utf-8")

    # 3) Summary statistics (NSE & KGE)
    def _summarize(col: str) -> Dict[str, float]:
        arr = df_metrics[col].dropna().to_numpy()
        return {
            "metric": col,
            "count_total": int(len(df_metrics)),
            "count_valid": int(arr.size),
            "mean": float(np.mean(arr)) if arr.size else np.nan,
            "median": float(np.median(arr)) if arr.size else np.nan,
            "std": float(np.std(arr, ddof=0)) if arr.size else np.nan,
            "min": float(np.min(arr)) if arr.size else np.nan,
            "max": float(np.max(arr)) if arr.size else np.nan,
            "q25": float(np.percentile(arr, 25)) if arr.size else np.nan,
            "q75": float(np.percentile(arr, 75)) if arr.size else np.nan,
        }

    df_summary = pd.DataFrame([
        _summarize("nse"),
        _summarize("kge"),
    ])
    df_summary.to_csv(metric_dir / "summary.csv", index=False, encoding="utf-8")

    log_print("Saved:")
    log_print(f" - Per-basin predictions (CSV per basin): {pred_dir}")
    log_print(f" - Per-basin metrics (NSE & KGE): {metric_dir / 'per_basin_metrics.csv'}")
    log_print(f" - Summary (2 rows, NSE & KGE): {metric_dir / 'summary.csv'}")

    # Clean up hook
    try:
        _hook.remove()
    except Exception:
        pass

    return df_metrics, df_summary
