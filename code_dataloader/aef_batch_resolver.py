import torch

def make_aef_resolver(store, basin_ids_order):
    """
    Return a function batch_to_aef(batch, device) that resolves AEF tensors per sample:
      Input:  batch = (x, y, s, b, year, month, day)
      Output:
          Xb: [B, 64, 32, 32]  raw AEF
          XM: [B, 64, 32, 32]  soft-gated AEF = Xb * Mb
          Mb: [B,  1, 32, 32]  coverage mask
    """
    def batch_to_aef(batch, device: torch.device):
        _, _, _, b, year, _, _ = batch
        B = b.shape[0]

        X_list_cpu = []
        M_list_cpu = []
        for i in range(B):
            basin = basin_ids_order[int(b[i].item())]
            yr    = int(year[i].item())
            X_list_cpu.append(store.get_X_t(basin, yr))  # (64,32,32) CPU pinned
            M_list_cpu.append(store.get_M_t(basin))      # (1,32,32)  CPU pinned

        Xb = torch.stack(X_list_cpu, dim=0).to(device, non_blocking=True)  # [B,64,32,32]
        Mb = torch.stack(M_list_cpu, dim=0).to(device, non_blocking=True)  # [B, 1,32,32]
        XM = Xb * Mb

        return Xb, XM, Mb
    return batch_to_aef
