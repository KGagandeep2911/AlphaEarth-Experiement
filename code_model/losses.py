import torch

class NSELoss(torch.nn.Module):
    """Batch-wise NSE-style weighted MSE loss.

    Each sample i is weighted by 1 / (std_i + eps)^2,
    where std_i is the discharge std of its basin.

    Parameters
    ----------
    eps : float, default=1.0
        Added to std for numerical stability and to smooth the weighting across basins.

    Returns
    -------
    torch.Tensor
        A scalar tensor containing the mean weighted MSE loss for the given batch.
    """
    def __init__(self, eps: float = 0.10):
        super(NSELoss, self).__init__()
        self.eps = eps

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor, q_stds: torch.Tensor):
        squared_error = (y_pred - y_true) ** 2
        weights = 1 / (q_stds + self.eps) ** 2
        weights = torch.clamp(weights, min=1e-3, max=1e3)
        scaled_loss = weights * squared_error
        return torch.mean(scaled_loss)
