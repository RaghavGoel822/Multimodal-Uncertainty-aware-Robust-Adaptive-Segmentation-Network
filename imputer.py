
import torch
import torch.nn as nn

class ModalityImputer(nn.Module):
    """
    Lightweight U-Net-like Generator to hallucinate missing modalities.
    Input: [B, C, D, H, W] (Masked input)
    Output: [B, 1, D, H, W] (The missing modality)
    """
    def __init__(self, in_channels=4, base_filters=16):
        super().__init__()
        
        # Encoder
        self.enc1 = nn.Conv3d(in_channels, base_filters, 3, 1, 1)
        self.enc2 = nn.Conv3d(base_filters, base_filters*2, 3, 2, 1) # Down
        self.enc3 = nn.Conv3d(base_filters*2, base_filters*4, 3, 2, 1) # Down
        
        # Bottleneck
        self.bottle = nn.Sequential(
            nn.Conv3d(base_filters*4, base_filters*4, 3, 1, 1),
            nn.ReLU(),
            nn.Conv3d(base_filters*4, base_filters*4, 3, 1, 1),
            nn.ReLU()
        )
        
        # Decoder
        self.up3 = nn.ConvTranspose3d(base_filters*4, base_filters*2, 2, 2)
        self.dec3 = nn.Conv3d(base_filters*4, base_filters*2, 3, 1, 1) # + Skip
        
        self.up2 = nn.ConvTranspose3d(base_filters*2, base_filters, 2, 2)
        self.dec2 = nn.Conv3d(base_filters*2, base_filters, 3, 1, 1) # + Skip
        
        self.final = nn.Conv3d(base_filters, 1, 1)
        self.tanh = nn.Tanh() # Normalized -1 to 1 typically
        
        self.relu = nn.ReLU()

    def forward(self, x):
        # x is [B, 4, D, H, W] with 0s for missing
        e1 = self.relu(self.enc1(x))
        e2 = self.relu(self.enc2(e1))
        e3 = self.relu(self.enc3(e2))
        
        b = self.bottle(e3)
        
        d3 = self.up3(b)
        d3 = self.relu(self.dec3(torch.cat([d3, e2], dim=1)))
        
        d2 = self.up2(d3)
        d2 = self.relu(self.dec2(torch.cat([d2, e1], dim=1)))
        
        out = self.final(d2)
        return out # Linear output (intensity)
