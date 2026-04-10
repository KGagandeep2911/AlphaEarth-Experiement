import numpy as np
import torch
from pathlib import Path
from typing import Dict, List, Tuple

class AEFTripletStore:
    def __init__(self, root):
        self.root = Path(root)
        self._X_np: Dict[Tuple[str,int], np.ndarray] = {}   # (basin,year) -> (32,32,64) float16
        self._M_np: Dict[str, np.ndarray] = {}              # basin -> (32,32) float16

        self._X_t: Dict[Tuple[str,int], torch.Tensor] = {}  # (64,32,32) on CPU, pinned
        self._M_t: Dict[str, torch.Tensor] = {}             # (1,32,32)  on CPU, pinned

    def _bands_path(self, basin: str, year: int) -> Path:
        return self.root / basin / str(year) / "bands.npy"

    def _mask_path(self, basin: str) -> Path:
        return self.root / basin / "mask.npy"

    def preload(self, basin_ids: List[str], years: List[int]) -> Tuple[int,int]:
        n_x = n_m = 0
        for b in basin_ids:
            # mask (coverage, float16, 32x32)
            if b not in self._M_np:
                m = np.load(self._mask_path(b))
                self._M_np[b] = m.astype(np.float16, copy=False); n_m += 1
            # bands
            for y in years:
                key = (b,y)
                if key in self._X_np: continue
                p = self._bands_path(b,y)
                if not p.exists(): continue
                x = np.load(p)
                self._X_np[key] = x.astype(np.float16, copy=False); n_x += 1
        return n_x, n_m

    def materialize_torch_cache(self, pin: bool=True) -> Tuple[int,int]:
        # masks -> (1,32,32)
        for b,m in self._M_np.items():
            if b not in self._M_t:
                t = torch.from_numpy(m).unsqueeze(0)  # (1,32,32)
                if pin: t = t.pin_memory()
                self._M_t[b] = t
        # bands -> (64,32,32)
        n = 0
        for key,x in self._X_np.items():
            if key in self._X_t: continue
            t = torch.from_numpy(x).permute(2,0,1).contiguous()  # (64,32,32)
            if pin: t = t.pin_memory()
            self._X_t[key] = t; n += 1
        return n, len(self._M_t)

    # getters (CPU pinned tensors; zero-copy references)
    def get_X_t(self, basin: str, year: int) -> torch.Tensor:
        return self._X_t[(basin,year)]
    def get_M_t(self, basin: str) -> torch.Tensor:
        return self._M_t[basin]
