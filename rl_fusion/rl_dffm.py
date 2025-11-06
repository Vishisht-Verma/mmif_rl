"""
RL-Guided Dynamic Feature Fusion Module
"""

import torch
import torch.nn as nn
from fusionmamba.modules import DFEM, CMFM


class RLGuidedDFFM(nn.Module):
    """Dynamic Feature Fusion Module with RL control"""
    
    def __init__(self, in_channels):
        super().__init__()
        self.dfem1 = DFEM(in_channels)  # Existing DFEM
        self.dfem2 = DFEM(in_channels)
        self.cmfm = CMFM(in_channels)   # Existing CMFM
        
        # RL gate: convert action to fusion weight
        self.fusion_gate = nn.Sequential(
            nn.Linear(1, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid()  # Output in [0, 1]
        )
    
    def forward(self, feat1, feat2, feat_fused, rl_action):
        """
        Args:
            feat1, feat2: (B, C, H, W) from different modalities
            feat_fused: (B, C, H, W) coarse fusion
            rl_action: (B, 1) from policy network
        
        Returns:
            fused_output: (B, C, H, W)
        """
        # Compute fusion weight from RL action
        weight = self.fusion_gate(rl_action)  # (B, 1) -> (B, 1) in [0, 1]
        
        # Enhance features
        enh1 = self.dfem1(feat1, feat2, feat_fused)
        enh2 = self.dfem2(feat2, feat1, feat_fused)
        
        # RL-weighted fusion
        weighted_fusion = weight * enh1 + (1 - weight) * enh2
        
        # Cross-modal fusion
        fused_output = self.cmfm(weighted_fusion, enh1, enh2)
        
        return fused_output



