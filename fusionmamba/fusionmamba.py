"""
FusionMamba: Main network architecture
"""

import torch
import torch.nn as nn
from .modules import DFFM, LearnableDescriptiveConvolution, EfficientChannelAttention


class FusionMamba(nn.Module):
    """
    FusionMamba: Multimodal Image Fusion with Mamba Architecture
    
    Architecture:
    - U-Net with 4 layers
    - Processes 4×4 patches at 96 default channels
    - Produces 256×256 output images
    """
    
    def __init__(self, in_channels=1, out_channels=1, base_channels=96, num_layers=4):
        super().__init__()
        self.base_channels = base_channels
        self.num_layers = num_layers
        
        # Encoder
        self.encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.dffms = nn.ModuleList()
        
        # Initial convolution
        self.enc_conv0 = nn.Conv2d(in_channels, base_channels, 3, padding=1)
        
        # Encoder layers
        for i in range(num_layers):
            in_ch = base_channels * (2 ** i)
            out_ch = base_channels * (2 ** (i + 1))
            self.encoders.append(
                nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, 3, stride=2, padding=1),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True)
                )
            )
            self.dffms.append(DFFM(out_ch))
        
        # Decoder layers
        for i in range(num_layers - 1, -1, -1):
            in_ch = base_channels * (2 ** (i + 1))
            out_ch = base_channels * (2 ** i)
            # Decoder receives concatenated features from skip connection
            if i < num_layers - 1:
                # Input is concatenation of upsampled decoder feat + skip connection
                in_ch = in_ch * 2  # Account for skip connection
            self.decoders.append(
                nn.Sequential(
                    nn.ConvTranspose2d(in_ch, out_ch, 3, stride=2, padding=1, output_padding=1),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True)
                )
            )
        
        # Final output
        self.final_conv = nn.Conv2d(base_channels, out_channels, 1)
        self.tanh = nn.Tanh()
    
    def forward(self, img1, img2):
        """
        Args:
            img1: (B, C, H, W) first modality image
            img2: (B, C, H, W) second modality image
        
        Returns:
            fused_img: (B, C, H, W) fused image
            features: dict with intermediate features for RL
        """
        # Initial encoding
        feat1 = self.enc_conv0(img1)
        feat2 = self.enc_conv0(img2)
        
        # Encoder with skip connections
        encoder_features = []
        enc_feat1 = feat1
        enc_feat2 = feat2
        
        for i, encoder in enumerate(self.encoders):
            enc_feat1 = encoder(enc_feat1)
            enc_feat2 = encoder(enc_feat2)
            
            # Coarse fusion
            feat_fused = (enc_feat1 + enc_feat2) / 2
            
            # Dynamic fusion
            fused = self.dffms[i](enc_feat1, enc_feat2, feat_fused)
            encoder_features.append(fused)
        
        # Decoder with skip connections
        # Start with the deepest encoder feature (no skip connection for first decoder)
        dec_feat = encoder_features[-1]  # Shape: (B, 1536, 16, 16) for 4 layers
        
        for i, decoder in enumerate(self.decoders):
            # For the first decoder (i=0), no skip connection
            # For subsequent decoders, concatenate with skip connection BEFORE upsampling
            if i > 0:  # Skip connection for all but the first decoder
                skip_idx = len(encoder_features) - 1 - i  # Get corresponding skip connection
                skip = encoder_features[skip_idx]
                # Skip connection should match current decoder feature size
                # Resize skip to match current decoder input size if needed
                if dec_feat.shape[2:] != skip.shape[2:]:
                    skip = torch.nn.functional.interpolate(
                        skip, size=dec_feat.shape[2:], mode='bilinear', align_corners=False
                    )
                # Concatenate along channel dimension
                dec_feat = torch.cat([dec_feat, skip], dim=1)
            
            # Decode (upsample)
            dec_feat = decoder(dec_feat)
        
        # Final output
        fused_img = self.final_conv(dec_feat)
        fused_img = self.tanh(fused_img)
        
        # Return features for RL
        features = {
            'mod1': enc_feat1,
            'mod2': enc_feat2,
            'fused': dec_feat
        }
        
        return fused_img, features

