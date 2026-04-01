import torch
import torch.nn as nn
from .layers import ConvBlock

class ModalityEncoder(nn.Module):
    """
    Encoder for a single modality.
    Structure: Generic shared encoder part.
    """
    def __init__(self, in_channels=1, base_filters=16):
        super().__init__()
        self.base_filters = base_filters
        
        self.enc1 = ConvBlock(in_channels, base_filters)
        self.enc2 = ConvBlock(base_filters, base_filters*2, stride=2)
        self.enc3 = ConvBlock(base_filters*2, base_filters*4, stride=2)
        self.enc4 = ConvBlock(base_filters*4, base_filters*8, stride=2)
        
    def forward(self, x):
        """
        Returns list of features: [HighRes, ..., LowRes]
        """
        x1 = self.enc1(x) # [BF, D, H, W]
        x2 = self.enc2(x1) # [BF*2, D/2, H/2, W/2]
        x3 = self.enc3(x2) # [BF*4, D/4, H/4, W/4]
        x4 = self.enc4(x3) # [BF*8, D/8, H/8, W/8]
        
        return [x1, x2, x3, x4]
