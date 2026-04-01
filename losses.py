import torch
import torch.nn as nn
from monai.losses import DiceCELoss, DiceLoss

class MURASLoss(nn.Module):
    """
    Composite loss for segmentation.
    Can be extended for uncertainty regularization or reconstruction loss.
    """
    def __init__(self, include_background=True, softmax=True):
        super().__init__()
        # Standard Dice + Cross Entropy is very robust for BraTS
        self.seg_loss = DiceCELoss(
            include_background=include_background,
            softmax=softmax,
            squared_pred=True,
            smooth_nr=1e-5,
            smooth_dr=1e-5,
            batch=True, # Batch-wise dice aggregation
        )
        
    def forward(self, pred, target):
        return self.seg_loss(pred, target)
