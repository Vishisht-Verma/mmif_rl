"""
State Extraction Module for RL
"""

import torch
import torch.nn as nn


class StateExtractor(nn.Module):
    """Extract state representation from fusion features"""
    
    def __init__(self, feature_dim=96):
        super().__init__()
        self.feature_dim = feature_dim
    
    def forward(self, features_mod1, features_mod2, fused_features):
        """
        Args:
            features_mod1, features_mod2: (B, C, H, W) from each modality
            fused_features: (B, C, H, W) coarse fusion
        
        Returns:
            state: (B, state_dim) normalized state vector
        """
        # Global statistics per modality
        stats_mod1 = self._compute_stats(features_mod1)  # (B, 6)
        stats_mod2 = self._compute_stats(features_mod2)  # (B, 6)
        
        # Confidence scores (via channel attention)
        conf_mod1 = self._compute_confidence(features_mod1)  # (B, 1)
        conf_mod2 = self._compute_confidence(features_mod2)  # (B, 1)
        
        # Edge/texture information
        if fused_features.dim() == 4:
            # Compute gradient along spatial dimensions
            grad_h = torch.abs(fused_features[:, :, 1:, :] - fused_features[:, :, :-1, :])
            grad_w = torch.abs(fused_features[:, :, :, 1:] - fused_features[:, :, :, :-1])
            edges = (grad_h.mean(dim=(2, 3)) + grad_w.mean(dim=(2, 3))) / 2
            edges = edges.mean(dim=1, keepdim=True)  # (B, 1)
        else:
            edges = torch.zeros(features_mod1.size(0), 1, device=features_mod1.device)
        
        # Concatenate all into state
        state = torch.cat([stats_mod1, stats_mod2, conf_mod1, conf_mod2, edges], dim=1)  # (B, 15)
        
        # Normalize state (handle zero variance case)
        state_mean = state.mean(dim=0, keepdim=True)
        state_std = state.std(dim=0, keepdim=True)
        # Replace zero std with 1.0 to avoid division by zero
        state_std = torch.where(state_std < 1e-8, torch.ones_like(state_std), state_std)
        state = (state - state_mean) / state_std
        
        # Replace any NaN or Inf values with zeros
        state = torch.where(torch.isfinite(state), state, torch.zeros_like(state))
        
        return state
    
    def _compute_stats(self, x):
        """Compute mean, std, entropy for each feature channel"""
        B, C, H, W = x.shape
        
        # Mean and std per channel
        mean = x.mean(dim=(2, 3))  # (B, C)
        std = x.std(dim=(2, 3))
        
        # Global statistics
        global_mean = mean.mean(dim=1, keepdim=True)  # (B, 1)
        global_std = std.mean(dim=1, keepdim=True)  # (B, 1)
        
        # Min and max
        x_flat = x.view(B, -1)
        global_min = x_flat.min(dim=1)[0].unsqueeze(1)  # (B, 1)
        global_max = x_flat.max(dim=1)[0].unsqueeze(1)  # (B, 1)
        
        # Channel-wise max and min
        channel_max = mean.max(dim=1)[0].unsqueeze(1)  # (B, 1)
        channel_min_std = std.min(dim=1)[0].unsqueeze(1)  # (B, 1)
        
        return torch.cat([global_mean, global_std, global_min, global_max, channel_max, channel_min_std], dim=1)
    
    def _compute_confidence(self, x):
        """Channel attention as modality confidence"""
        B, C, H, W = x.shape
        channel_avg = x.view(B, C, -1).mean(dim=2)  # (B, C)
        return channel_avg.max(dim=1)[0].unsqueeze(1)  # (B, 1)

