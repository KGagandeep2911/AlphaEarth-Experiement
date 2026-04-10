from pathlib import Path
from types import SimpleNamespace
import json
from contextlib import contextmanager
from datetime import datetime

def setup_run(cfg_exp: dict, cfg_model: dict, cfg_loss: dict, cfg_optim: dict, cfg_sched: dict) -> SimpleNamespace:
    """
    Create output directory structure, save all_configs.json, and return a
    SimpleNamespace with common paths: OUT_DIR, CKPT_DIR, PLOT_DIR, CONFIGS_DIR, LOG_PATH.
    """
    run_name = cfg_exp["name"]
    out_dir  = Path(cfg_exp["base_dir"]) / run_name
    ns = SimpleNamespace(
        OUT_DIR=out_dir,
        CKPT_DIR=out_dir / "models",
        PLOT_DIR=out_dir / "plots",
        CONFIGS_DIR=out_dir / "configs",
        LOG_PATH=out_dir / cfg_exp.get("log_name", "train.log"),
    )

    for p in (ns.OUT_DIR, ns.CKPT_DIR, ns.PLOT_DIR, ns.CONFIGS_DIR):
        p.mkdir(parents=True, exist_ok=True)

    cfg_file = ns.CONFIGS_DIR / "all_configs.json"
    with open(cfg_file, "w", encoding="utf-8") as f:
        json.dump(
            {
                "EXPERIMENT": cfg_exp,
                "MODEL": cfg_model,
                "LOSS": cfg_loss,
                "OPTIM": cfg_optim,
                "SCHED": cfg_sched,
            },
            f,
            ensure_ascii=False,
            indent=2,
            default=str,
        )
    return ns


@contextmanager
def open_log_append(log_path: Path, run_name: str):
    """
    Open log file in append mode, write a NEW RUN header, and yield a log_print(msg) callback.

    Usage:
        with open_log_append(paths.LOG_PATH, run_name) as log_print:
            log_print("hello")
    """
    log_path = Path(log_path)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"\n===== NEW RUN {run_name} @ {datetime.now():%Y-%m-%d %H:%M:%S} =====\n")
        f.flush()

        def log_print(msg: str):
            f.write(msg + "\n")
            f.flush()

        yield log_print
