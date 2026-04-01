import torch
import torch.nn as nn
from .layers import ConvBlock, MCDropout3d

class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = ConvBlock(out_channels + skip_channels, out_channels)

    def forward(self, x, skip):
        x_up = self.up(x)
        # Assuming proper padding/sizing, or we crop. For now assume perfect factor of 2 sizing.
        # Concatenate skip connection
        concat = torch.cat([x_up, skip], dim=1)
        return self.conv(concat)

class UncertaintyDecoder(nn.Module):
    def __init__(self, base_filters=16, num_classes=3):
        super().__init__()
        
        # Encoder filters: [BF, BF*2, BF*4, BF*8] -> [16, 32, 64, 128]
        # Bottleneck is BF*8
        
        self.drop = MCDropout3d(p=0.3)
        
        # Decoder path
        # D4: Input 128. Skip 64. Output 64.
        self.dec4 = DecoderBlock(base_filters*8, base_filters*4, base_filters*4)
        
        # D3: Input 64. Skip 32. Output 32.
        self.dec3 = DecoderBlock(base_filters*4, base_filters*2, base_filters*2)
        
        # D2: Input 32. Skip 16. Output 16.
        self.dec2 = DecoderBlock(base_filters*2, base_filters, base_filters)
        
        # Output Head
        self.final_conv = nn.Conv3d(base_filters, num_classes, kernel_size=1)
        
    def forward(self, fused_features):
        """
        fused_features: list [x1, x2, x3, x4] from encoder
        x1: [BF, D, H, W]
        x2: [BF*2, D/2, H/2, W/2]
        ...
        x4: [BF*8, D/8, H/8, W/8] (Bottleneck)
        """
        x1, x2, x3, x4 = fused_features
        
        # Apply dropout at bottleneck for uncertainty
        x4 = self.drop(x4)
        
        d4 = self.dec4(x4, x3)
        d4 = self.drop(d4) # Dropout in decoder
        
        d3 = self.dec3(d4, x2)
        d3 = self.drop(d3)
        
        d2 = self.dec2(d3, x1)
        # d2 = self.drop(d2) # Optional: lightweight dropout near end
        
        logits = self.final_conv(d2)
        
        return logits
