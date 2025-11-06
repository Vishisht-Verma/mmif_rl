"""
Core FusionMamba modules: ESSM, LDC, ECA, DFEM, CMFM, DFFM
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class EfficientChannelAttention(nn.Module):
    """Efficient Channel Attention (ECA) module"""
    
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        # Efficient channel attention
        k = int(abs((torch.log2(torch.tensor(channels, dtype=torch.float32)) + 1) / 2))
        k = k if k % 2 else k + 1
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=(k - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # Global average pooling
        y_avg = self.avg_pool(x)
        y_max = self.max_pool(x)
        
        # Concatenate and process
        y = y_avg + y_max
        y = self.conv(y.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)
        
        # Attention weights
        y = self.sigmoid(y)
        
        return x * y


class LearnableDescriptiveConvolution(nn.Module):
    """Learnable Descriptive Convolution (LDC) for local texture"""
    
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size//2)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)
    
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class EfficientStateSpaceModule(nn.Module):
    """Efficient State Space Module (ESSM) for long-range dependencies
    
    Simplified implementation using depthwise separable convolutions
    for efficiency. In production, replace with proper S4/S6 implementation.
    """
    
    def __init__(self, dim, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.dim = dim
        d_inner = int(expand * dim)
        
        # Use depthwise separable convolution for efficiency
        # Use same padding to preserve spatial dimensions
        self.conv = nn.Sequential(
            nn.Conv2d(dim, d_inner, 1),  # Pointwise expansion
            nn.Conv2d(d_inner, d_inner, d_conv, padding='same', groups=d_inner),  # Depthwise with same padding
            nn.BatchNorm2d(d_inner),
            nn.SiLU(),
            nn.Conv2d(d_inner, dim, 1)  # Pointwise projection
        )
    
    def forward(self, x):
        """
        Args:
            x: (B, C, H, W)
        Returns:
            out: (B, C, H, W)
        """
        # Residual connection
        return x + self.conv(x)


class DynamicFeatureEnhancementModule(nn.Module):
    """Dynamic Feature Enhancement Module (DFEM) for texture/difference sensing"""
    
    def __init__(self, in_channels):
        super().__init__()
        self.ldc = LearnableDescriptiveConvolution(in_channels, in_channels)
        self.eca = EfficientChannelAttention(in_channels)
        self.essm = EfficientStateSpaceModule(in_channels)
        
    def forward(self, feat1, feat2, feat_fused):
        """
        Args:
            feat1: (B, C, H, W) primary features
            feat2: (B, C, H, W) secondary features
            feat_fused: (B, C, H, W) fused features
        """
        # Difference sensing
        diff = torch.abs(feat1 - feat2)
        
        # Texture enhancement
        enhanced = self.ldc(feat1)
        enhanced = self.eca(enhanced)
        
        # Long-range dependencies
        enhanced = self.essm(enhanced)
        
        # Combine with fused features
        output = enhanced + 0.5 * diff + 0.3 * feat_fused
        
        return output


class CrossModalityFusionMamba(nn.Module):
    """Cross-Modality Fusion Mamba Module (CMFM) for inter-modal correlation"""
    
    def __init__(self, in_channels):
        super().__init__()
        self.essm1 = EfficientStateSpaceModule(in_channels)
        self.essm2 = EfficientStateSpaceModule(in_channels)
        self.eca = EfficientChannelAttention(in_channels)
        self.fusion_conv = nn.Conv2d(in_channels * 2, in_channels, 1)
    
    def forward(self, feat1, feat2, feat_fused):
        """
        Args:
            feat1: (B, C, H, W) modality 1 features
            feat2: (B, C, H, W) modality 2 features
            feat_fused: (B, C, H, W) fused features
        """
        # Cross-modal processing
        feat1_enhanced = self.essm1(feat1)
        feat2_enhanced = self.essm2(feat2)
        
        # Cross-attention fusion
        cross_feat = torch.cat([feat1_enhanced, feat2_enhanced], dim=1)
        cross_feat = self.fusion_conv(cross_feat)
        
        # Channel attention
        cross_feat = self.eca(cross_feat)
        
        # Combine with fused features
        output = cross_feat + feat_fused
        
        return output


class DynamicFeatureFusionModule(nn.Module):
    """Dynamic Feature Fusion Module (DFFM)"""
    
    def __init__(self, in_channels):
        super().__init__()
        self.dfem1 = DynamicFeatureEnhancementModule(in_channels)
        self.dfem2 = DynamicFeatureEnhancementModule(in_channels)
        self.cmfm = CrossModalityFusionMamba(in_channels)
    
    def forward(self, feat1, feat2, feat_fused):
        """
        Args:
            feat1: (B, C, H, W) modality 1 features
            feat2: (B, C, H, W) modality 2 features
            feat_fused: (B, C, H, W) coarse fused features
        """
        # Enhance features
        enh1 = self.dfem1(feat1, feat2, feat_fused)
        enh2 = self.dfem2(feat2, feat1, feat_fused)
        
        # Cross-modal fusion
        fused_output = self.cmfm(enh1, enh2, feat_fused)
        
        return fused_output


# Aliases for convenience
DFFM = DynamicFeatureFusionModule
ESSM = EfficientStateSpaceModule
LDC = LearnableDescriptiveConvolution
ECA = EfficientChannelAttention
DFEM = DynamicFeatureEnhancementModule
CMFM = CrossModalityFusionMamba

