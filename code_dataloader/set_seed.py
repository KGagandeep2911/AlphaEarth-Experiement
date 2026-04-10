import os
import random
import numpy as np
import torch


def set_seed(seed=42, deterministic=False, enable_tf32=True, set_pythonhashseed=True):
    """
    Set seeds for Python, NumPy, and PyTorch to improve reproducibility.

    Parameters
    ----------
    seed : int
        RNG seed for Python, NumPy, and PyTorch.
    deterministic : bool
        If True, enable deterministic behavior where possible.
    enable_tf32 : bool
        Controls TF32 on Ampere+ GPUs (matmul/convolution).
    set_pythonhashseed : bool
        If True, set os.environ['PYTHONHASHSEED'] = str(seed).
    """
    if set_pythonhashseed:
        os.environ["PYTHONHASHSEED"] = str(seed)

    # Python & NumPy
    random.seed(seed)
    np.random.seed(seed)

    # PyTorch (CPU + CUDA)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # cuDNN determinism
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            pass
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True

    # TF32 (Ampere+)
    try:
        torch.backends.cuda.matmul.allow_tf32 = bool(enable_tf32)
    except Exception:
        pass
    try:
        torch.backends.cudnn.allow_tf32 = bool(enable_tf32)
    except Exception:
        pass


def seed_worker(worker_id):
    """
    Seed a PyTorch DataLoader worker using torch.initial_seed().
    """
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def get_torch_generator(seed):
    """
    Create a CPU torch.Generator with the given seed.
    """
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    return g
