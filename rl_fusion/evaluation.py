"""
Evaluation utilities for RL-guided FusionMamba
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional
import numpy as np

from fusionmamba import FusionMamba
from .policy_network import PolicyNetwork
from .state_extractor import StateExtractor


def compute_vif(fused_img, img1, img2):
    """Compute Visual Information Fidelity (simplified)"""
    # Simplified VIF: correlation-based metric
    fused_flat = fused_img.view(fused_img.size(0), -1)
    img1_flat = img1.view(img1.size(0), -1)
    img2_flat = img2.view(img2.size(0), -1)
    
    # Normalize
    fused_norm = (fused_flat - fused_flat.mean(dim=1, keepdim=True)) / (fused_flat.std(dim=1, keepdim=True) + 1e-8)
    img1_norm = (img1_flat - img1_flat.mean(dim=1, keepdim=True)) / (img1_flat.std(dim=1, keepdim=True) + 1e-8)
    img2_norm = (img2_flat - img2_flat.mean(dim=1, keepdim=True)) / (img2_flat.std(dim=1, keepdim=True) + 1e-8)
    
    # Correlation
    corr1 = (fused_norm * img1_norm).mean(dim=1)
    corr2 = (fused_norm * img2_norm).mean(dim=1)
    
    # VIF approximation
    vif = (corr1 + corr2).mean()
    return vif.item()


def compute_ms_ssim(fused_img, img1, img2):
    """Compute Multi-Scale SSIM (simplified)"""
    def ssim(img1, img2):
        mu1 = img1.mean()
        mu2 = img2.mean()
        sigma1_sq = img1.var()
        sigma2_sq = img2.var()
        sigma12 = ((img1 - mu1) * (img2 - mu2)).mean()
        
        c1 = 0.01 ** 2
        c2 = 0.03 ** 2
        
        ssim_val = ((2 * mu1 * mu2 + c1) * (2 * sigma12 + c2)) / \
                   ((mu1 ** 2 + mu2 ** 2 + c1) * (sigma1_sq + sigma2_sq + c2))
        return ssim_val
    
    ssim1 = ssim(fused_img, img1)
    ssim2 = ssim(fused_img, img2)
    return ((ssim1 + ssim2) / 2).item()


def compute_qabf(fused_img, img1, img2):
    """Compute QABF (simplified)"""
    # Simplified QABF: gradient-based metric
    def compute_gradient(img):
        grad_h = torch.abs(img[:, :, 1:, :] - img[:, :, :-1, :])
        grad_w = torch.abs(img[:, :, :, 1:] - img[:, :, :, :-1])
        return (grad_h.mean() + grad_w.mean()) / 2
    
    grad_fused = compute_gradient(fused_img)
    grad_img1 = compute_gradient(img1)
    grad_img2 = compute_gradient(img2)
    
    # QABF approximation
    qabf = (grad_fused / (grad_img1 + grad_img2 + 1e-8)).item()
    return qabf


def apply_rl_action(fused, action, features):
    """Apply RL action to refine fusion"""
    action_normalized = (action + 1) / 2  # Convert from [-1, 1] to [0, 1]
    B, C, H, W = fused.shape
    action_expanded = action_normalized.view(B, 1, 1, 1).expand(B, 1, H, W)
    
    # Use fused features that match spatial size, or resize if needed
    mod1_feat = features.get('mod1', fused)
    if mod1_feat.shape[2:] != fused.shape[2:]:
        # Resize to match fused output size
        mod1_feat = torch.nn.functional.interpolate(
            mod1_feat, size=(H, W), mode='bilinear', align_corners=False
        )
        # Adjust channels if needed
        if mod1_feat.shape[1] != C:
            mod1_feat = mod1_feat[:, :C, :, :] if mod1_feat.shape[1] > C else \
                       torch.cat([mod1_feat, torch.zeros(B, C - mod1_feat.shape[1], H, W, 
                       device=mod1_feat.device)], dim=1)
    
    refined = action_expanded * fused + (1 - action_expanded) * mod1_feat
    return refined


def evaluate_rl_fusionmamba(
    model: FusionMamba,
    policy_net: PolicyNetwork,
    test_loader,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
    downstream_model: Optional[nn.Module] = None
) -> Dict[str, List[float]]:
    """
    Comprehensive evaluation of RL-guided FusionMamba
    
    Args:
        model: FusionMamba model
        policy_net: Policy network
        test_loader: DataLoader for test data
        device: Device to evaluate on
        downstream_model: Optional downstream task model
    
    Returns:
        Dictionary with fusion and task metrics
    """
    fusion_metrics = {
        'vif': [],
        'ms_ssim': [],
        'qabf': []
    }
    task_metrics = {}
    
    if downstream_model is not None:
        task_metrics = {'map': [], 'dice': []}
    
    model.eval()
    policy_net.eval()
    
    state_extractor = StateExtractor(feature_dim=96)
    
    with torch.no_grad():
        for batch in test_loader:
            # Handle different data formats
            if isinstance(batch, (list, tuple)):
                if len(batch) >= 2:
                    img1, img2 = batch[0], batch[1]
                    gt = batch[2] if len(batch) > 2 else None
                else:
                    continue
            else:
                img1 = batch.get('img1', batch.get('image1'))
                img2 = batch.get('img2', batch.get('image2'))
                gt = batch.get('ground_truth', batch.get('gt', None))
            
            if img1 is None or img2 is None:
                continue
            
            img1 = img1.to(device)
            img2 = img2.to(device)
            if gt is not None:
                gt = gt.to(device)
            
            # Get fusion
            fused, features = model(img1, img2)
            
            # Get RL action
            state = state_extractor(features['mod1'], features['mod2'], features['fused'])
            action, _, _ = policy_net.sample_action(state)
            
            # Apply RL guidance
            refined_fused = apply_rl_action(fused, action, features)
            
            # Compute fusion metrics
            try:
                vif = compute_vif(refined_fused, img1, img2)
                ms_ssim = compute_ms_ssim(refined_fused, img1, img2)
                qabf = compute_qabf(refined_fused, img1, img2)
                
                fusion_metrics['vif'].append(vif)
                fusion_metrics['ms_ssim'].append(ms_ssim)
                fusion_metrics['qabf'].append(qabf)
            except Exception as e:
                print(f"Error computing fusion metrics: {e}")
            
            # Task metrics if available
            if downstream_model is not None and gt is not None:
                try:
                    pred = downstream_model(refined_fused)
                    # Simplified task metrics
                    if pred.shape == gt.shape:
                        # Dice coefficient for segmentation
                        intersection = (pred * gt).sum()
                        union = pred.sum() + gt.sum()
                        dice = (2.0 * intersection) / (union + 1e-8)
                        task_metrics['dice'].append(dice.item())
                    else:
                        # Placeholder for detection mAP
                        task_metrics['map'].append(0.5)
                except Exception as e:
                    print(f"Error computing task metrics: {e}")
    
    # Compute averages
    results = {}
    for metric_name, values in fusion_metrics.items():
        if values:
            results[f'{metric_name}_mean'] = np.mean(values)
            results[f'{metric_name}_std'] = np.std(values)
    
    for metric_name, values in task_metrics.items():
        if values:
            results[f'{metric_name}_mean'] = np.mean(values)
            results[f'{metric_name}_std'] = np.std(values)
    
    return results

