import numpy as np
from monai.metrics import compute_dice, compute_hausdorff_distance

def calculate_dice(pred, gt):
    """
    pred, gt: [B, C, D, H, W] One-hot or Argmaxed?
    Monai compute_dice expects (B, C, ...) one-hot
    """
    return compute_dice(y_pred=pred, y=gt, include_background=False)

def calculate_uncertainty_metrics(uncertainty_map, error_map):
    """
    Placeholder for UCE (Uncertainty Calibration Error)
    Correlate uncertainty with error.
    """
    # Simple correlation
    return np.corrcoef(uncertainty_map.flatten(), error_map.flatten())[0, 1]
