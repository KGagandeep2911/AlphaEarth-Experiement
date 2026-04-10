from typing import Dict, List, Tuple
import torch.nn as nn

__all__ = ["build_param_groups"]

def build_param_groups(
    model: nn.Module,
    weight_decay: float = 0.01,
) -> List[Dict]:
    """
    Create two parameter groups for AdamW:
      - decay:    parameters subject to weight decay (Conv/Linear weights, etc.)
      - no_decay: parameters exempt from weight decay (all Norm params, biases, scalars, etc.)

    Usage:
        param_groups = build_param_groups(model, weight_decay=0.01)
        optimizer = torch.optim.AdamW(param_groups, lr=..., betas=..., eps=...)
    """
    decay_map: Dict[int, nn.Parameter] = {}
    no_decay_map: Dict[int, nn.Parameter] = {}

    # Collect all trainable parameters into decay by default
    for name, p in model.named_parameters():
        if p.requires_grad:
            decay_map[id(p)] = p

    # Normalization layer params -> no_decay
    NORM_TYPES: Tuple[type, ...] = (
        nn.LayerNorm,
        nn.GroupNorm,
        nn.BatchNorm1d,
        nn.BatchNorm2d,
        nn.BatchNorm3d,
        nn.InstanceNorm1d,
        nn.InstanceNorm2d,
        nn.InstanceNorm3d,
    )
    for mod in model.modules():
        if isinstance(mod, NORM_TYPES):
            for p in mod.parameters(recurse=False):
                no_decay_map[id(p)] = p

    # All biases -> no_decay
    for name, p in model.named_parameters():
        if p.requires_grad and name.endswith(".bias"):
            no_decay_map[id(p)] = p

    # 1-D or scalar parameters -> no_decay
    for name, p in model.named_parameters():
        if p.requires_grad and p.ndim <= 1:
            no_decay_map[id(p)] = p

    # Explicit scalar gates -> no_decay
    for name in ("aef_gate", "static_gate"):
        if hasattr(model, name) and isinstance(getattr(model, name), nn.Parameter):
            p = getattr(model, name)
            no_decay_map[id(p)] = p

    # Remove no_decay items from decay
    for pid in list(no_decay_map.keys()):
        decay_map.pop(pid, None)

    decay_params = list(decay_map.values())
    no_decay_params = list(no_decay_map.values())

    # Sanity check: both groups should cover all trainable parameters
    all_trainable = {id(p) for p in model.parameters() if p.requires_grad}
    covered = {id(p) for p in decay_params} | {id(p) for p in no_decay_params}
    if covered != all_trainable:
        missing = len(all_trainable - covered)
        raise RuntimeError(f"[build_param_groups] {missing} trainable params not assigned to any group.")

    return [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]