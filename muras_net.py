import torch
import torch.nn as nn
from .encoders import ModalityEncoder
from .layers import AttentionFusionBlock
from .decoder import UncertaintyDecoder

class SurvivalHead(nn.Module):
    """
    Predicts survival days and tumor grade from bottleneck features.
    """
    def __init__(self, in_channels):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 2) # [0]: Survival Days (Regression), [1]: Grade (Binary Classification Logits)
        )
        
    def forward(self, x):
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


class MURASNet(nn.Module):
    """
    MURAS-Net: Modality-Uncertain and Reliability-Aware Segmentation Network.
    """
    def __init__(self, num_modalities=4, num_classes=3, base_filters=16):
        super().__init__()
        self.num_modalities = num_modalities
        
        # 1. Independent Encoders
        # We store them in a ModuleList. 
        # T1, T1c, T2, FLAIR
        self.encoders = nn.ModuleList([
            ModalityEncoder(in_channels=1, base_filters=base_filters) 
            for _ in range(num_modalities)
        ])
        
        # 2. Fusion Module
        # We need to fuse features at EACH scale if we want skip connections to be fused.
        # Otherwise, if we only fuse at bottleneck, we lose modality specific details at high res.
        # Strategy: Fuse at every scale.
        
        self.fusion_blocks = nn.ModuleList([
            # Scale 1: BF
            AttentionFusionBlock(num_modalities, base_filters),
            # Scale 2: BF*2
            AttentionFusionBlock(num_modalities, base_filters*2),
            # Scale 3: BF*4
            AttentionFusionBlock(num_modalities, base_filters*4),
            # Scale 4: BF*8 (Bottleneck)
            AttentionFusionBlock(num_modalities, base_filters*8),
        ])
        
        # 3. Decoder
        self.decoder = UncertaintyDecoder(base_filters=base_filters, num_classes=num_classes)
        
        # 4. Survival Head (Takes bottleneck features: BF*8)
        self.survival_head = SurvivalHead(in_channels=base_filters*8)

        
    def forward(self, x, missing_mask=None):
        """
        Args:
            x: [Batch, Modalities(4), D, H, W]
            missing_mask: [Batch, Modalities(4)] - 1=Present, 0=Missing
        """
        # Split input into list of [B, 1, D, H, W]
        # x is [B, C, D, H, W]
        modality_inputs = [x[:, i:i+1, ...] for i in range(self.num_modalities)]
        
        # Pass through encoders
        # Each encoder returns list of features [x1, x2, x3, x4]
        all_features = []
        for i, encoder in enumerate(self.encoders):
            # If modality is fully missing (all 0s in mask), we can optionally skip computation
            # But for simplicity, we just run it. The input might be zeroed out by data loader anyway.
            # AND the fusion layer helps ignore it.
            feats = encoder(modality_inputs[i])
            all_features.append(feats) 
        
        # all_features is a list of lists: [Modality][Scale]
        # We need to transpose to [Scale][Modality]
        
        fused_features_by_scale = []
        num_scales = len(all_features[0]) # 4
        
        for scale_idx in range(num_scales):
            # Gather features for this scale from all modalities
            scale_feats = [all_features[m][scale_idx] for m in range(self.num_modalities)]
            
            # Fuse
            fuser = self.fusion_blocks[scale_idx]
            fused = fuser(scale_feats, mask=missing_mask)
            fused_features_by_scale.append(fused)
            
        # fused_features_by_scale is now [x1_fused, x2_fused, x3_fused, x4_fused]
        
        # Decoder
        logits = self.decoder(fused_features_by_scale)
        
        # Decoder
        logits = self.decoder(fused_features_by_scale)
        
        # Survival Prediction (using bottleneck features x4)
        # x4 shape: [Batch, BF*8, D/8, H/8, W/8]
        survival_out = self.survival_head(fused_features_by_scale[3])
        
        return logits, survival_out


if __name__ == "__main__":
    # Test
    model = MURASNet()
    dummy_input = torch.randn(2, 4, 32, 32, 32)
    mask = torch.ones(2, 4)
    # Simulate missing T2 (index 2) for second sample
    mask[1, 2] = 0 
    
    out = model(dummy_input, mask)
    print(f"Output shape: {out.shape}")
