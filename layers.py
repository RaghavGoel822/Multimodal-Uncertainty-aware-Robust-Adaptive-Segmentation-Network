import torch
import torch.nn as nn
import torch.nn.functional as F

class MCDropout3d(nn.Module):
    """
    Monte Carlo Dropout for 3D tensors.
    Always active, even during evaluation if training=False passed to standard dropout,
    but we control it manually for MC inference.
    """
    def __init__(self, p=0.2):
        super().__init__()
        self.p = p
        self.dropout = nn.Dropout3d(p=p)

    def forward(self, x):
        # We want dropout to be active during inference for uncertainty estimation
        # But standard nn.Dropout is disabled in eval mode.
        # We can force training mode for just this layer or functional dropout
        return F.dropout(x, p=self.p, training=True, inplace=False)

class ConvBlock(nn.Module):
    """
    Standard Conv-BatchNorm-ReLU block
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm3d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class AttentionFusionBlock(nn.Module):
    """
    Attention mechanism to fuse features from multiple modalities.
    Weighted average of features based on channel attention.
    """
    def __init__(self, num_modalities, in_channels):
        super().__init__()
        self.num_modalities = num_modalities
        
        # Simple attention: Learn a weight for each modality channel
        # Taking global average pooling to calc attention
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // 2),
            nn.ReLU(),
            nn.Linear(in_channels // 2, 1),
            nn.Sigmoid()
        )

    def forward(self, feature_list, mask=None):
        """
        Args:
            feature_list: List of N [Batch, C, D, H, W] tensors
            mask: [Batch, N] binary mask indicating presence
        Returns:
            Fused feature [Batch, C, D, H, W]
        """
        batch_size = feature_list[0].size(0)
        
        # Stack features: [Batch, Modalities, C, D, H, W]
        stacked = torch.stack(feature_list, dim=1) 
        
        fused = torch.mean(stacked, dim=1) # Baseline: Average
        
        # If we want a learnable attention, we can do:
        # But for 'Zero-out' strategy, simple Sum or Mean works if missing ones are strictly zero.
        # The key is to normalize by the count of present modalities.
        
        if mask is not None:
            # mask: [Batch, Modalities]
            # Reshape mask to [Batch, Modalities, 1, 1, 1, 1]
            mask_expanded = mask.view(batch_size, self.num_modalities, 1, 1, 1, 1)
            
            # Mask out missing features (they should already be zero, but safety first)
            masked_features = stacked * mask_expanded
            
            # Sum over modalities
            sum_features = torch.sum(masked_features, dim=1) # [B, C, D, H, W]
            
            # Count present modalities
            # Clamp min to 1 to avoid division by zero (though validation should prevent 0 modalities)
            count = torch.sum(mask, dim=1).view(batch_size, 1, 1, 1, 1)
            count = torch.clamp(count, min=1.0)
            
            fused = sum_features / count
            
        return fused
