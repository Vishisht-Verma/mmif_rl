"""
Training components for RL-guided FusionMamba
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from typing import Optional, Dict, Any


class HybridTrainer:
    """Hybrid supervised + RL training"""
    
    def __init__(self, fusionmamba, policy_net, device, lr_model=1e-4, lr_policy=1e-3):
        self.fusionmamba = fusionmamba
        self.policy_net = policy_net
        self.device = device
        
        self.optimizer_model = optim.Adam(fusionmamba.parameters(), lr=lr_model)
        self.optimizer_policy = optim.Adam(policy_net.parameters(), lr=lr_policy)
        
        from .state_extractor import StateExtractor
        self.state_extractor = StateExtractor(feature_dim=96)
        self.loss_weights = {'supervised': 1.0, 'rl': 0.5}
    
    def compute_supervised_loss(self, fused_img, img1, img2):
        """Standard FusionMamba losses"""
        # Intensity loss
        l_int = torch.abs(fused_img - torch.max(img1, img2)).mean()
        
        # Texture loss (gradient-based)
        grad_fused_h = torch.abs(fused_img[:, :, 1:, :] - fused_img[:, :, :-1, :])
        grad_fused_w = torch.abs(fused_img[:, :, :, 1:] - fused_img[:, :, :, :-1])
        grad_fused = (grad_fused_h.mean() + grad_fused_w.mean()) / 2
        
        grad_img1_h = torch.abs(img1[:, :, 1:, :] - img1[:, :, :-1, :])
        grad_img1_w = torch.abs(img1[:, :, :, 1:] - img1[:, :, :, :-1])
        grad_img1 = (grad_img1_h.mean() + grad_img1_w.mean()) / 2
        
        grad_img2_h = torch.abs(img2[:, :, 1:, :] - img2[:, :, :-1, :])
        grad_img2_w = torch.abs(img2[:, :, :, 1:] - img2[:, :, :, :-1])
        grad_img2 = (grad_img2_h.mean() + grad_img2_w.mean()) / 2
        
        grad_max = torch.max(grad_img1, grad_img2)
        l_text = torch.abs(grad_fused - grad_max)
        
        # SSIM loss (simplified)
        l_ssim = self._compute_ssim_loss(fused_img, img1) + self._compute_ssim_loss(fused_img, img2)
        
        return 20 * l_int + 10 * l_text + 1 * l_ssim
    
    def _compute_ssim_loss(self, img1, img2):
        """Simplified SSIM loss"""
        mu1 = img1.mean()
        mu2 = img2.mean()
        sigma1_sq = img1.var()
        sigma2_sq = img2.var()
        sigma12 = ((img1 - mu1) * (img2 - mu2)).mean()
        
        c1 = 0.01 ** 2
        c2 = 0.03 ** 2
        
        ssim = ((2 * mu1 * mu2 + c1) * (2 * sigma12 + c2)) / ((mu1 ** 2 + mu2 ** 2 + c1) * (sigma1_sq + sigma2_sq + c2))
        return 1 - ssim
    
    def compute_reward(self, fused_img, img1, img2, downstream_model=None, ground_truth=None):
        """Compute RL reward"""
        if downstream_model is not None and ground_truth is not None:
            # Task-specific reward
            pred = downstream_model(fused_img)
            task_metric = self.compute_task_metric(pred, ground_truth)
            reward = torch.tensor(task_metric, device=self.device, dtype=torch.float32)
        else:
            # Fusion quality reward (VIF approximation)
            vif = self.approximate_vif(fused_img, img1, img2)
            reward = vif
        
        return reward
    
    def approximate_vif(self, fused_img, img1, img2):
        """Approximate Visual Information Fidelity (VIF)"""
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
        return vif
    
    def compute_task_metric(self, pred, ground_truth):
        """Compute task-specific metric (e.g., mAP, Dice)"""
        # Placeholder: implement based on specific task
        if pred.shape == ground_truth.shape:
            # For segmentation: Dice coefficient
            intersection = (pred * ground_truth).sum()
            union = pred.sum() + ground_truth.sum()
            dice = (2.0 * intersection) / (union + 1e-8)
            return dice.item()
        else:
            # For detection: mAP (simplified)
            return 0.5  # Placeholder
    
    def train_step(self, img1, img2, ground_truth=None, downstream_model=None):
        """Single training step combining supervised and RL losses"""
        
        # Forward pass: get fusion and intermediate features
        fused_output, features = self.fusionmamba(img1, img2)
        
        # Extract state
        state = self.state_extractor(features['mod1'], features['mod2'], features['fused'])
        
        # Policy network samples action
        action, log_prob, value = self.policy_net.sample_action(state)
        
        # Apply RL-guided refinement
        refined_fused = self.apply_rl_action(fused_output, action, features)
        
        # Compute supervised loss
        loss_supervised = self.compute_supervised_loss(refined_fused, img1, img2)
        
        # Compute reward
        reward = self.compute_reward(refined_fused, img1, img2, downstream_model, ground_truth)
        
        # Compute RL loss (PPO-style)
        advantage = (reward - value.detach()).clamp(-1, 1)
        loss_policy = -(log_prob * advantage).mean()
        
        # Entropy bonus for exploration
        dist_normal = torch.distributions.Normal(
            self.policy_net.forward(state)[0],
            self.policy_net.forward(state)[1]
        )
        entropy = dist_normal.entropy().mean()
        loss_rl = loss_policy - 0.01 * entropy
        
        # Combined loss
        total_loss = (self.loss_weights['supervised'] * loss_supervised + 
                      self.loss_weights['rl'] * loss_rl)
        
        # Backward pass
        self.optimizer_model.zero_grad()
        self.optimizer_policy.zero_grad()
        total_loss.backward()
        
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.fusionmamba.parameters(), max_norm=1.0)
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
        
        self.optimizer_model.step()
        self.optimizer_policy.step()
        
        return {
            'total_loss': total_loss.item(),
            'supervised_loss': loss_supervised.item(),
            'rl_loss': loss_rl.item(),
            'reward': reward.item() if isinstance(reward, torch.Tensor) else reward,
            'value': value.mean().item(),
            'action': action.mean().item()
        }
    
    def apply_rl_action(self, fused, action, features):
        """Apply RL action to refine fusion"""
        # Example: adjust intensity
        action_normalized = (action + 1) / 2  # Convert from [-1, 1] to [0, 1]
        # Expand action to match spatial dimensions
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


class PPOBuffer:
    """PPO Experience Replay Buffer"""
    
    def __init__(self, buffer_size=2048):
        self.buffer_size = buffer_size
        self.states = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []
    
    def push(self, state, action, log_prob, reward, value, done):
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)
    
    def compute_returns_and_advantage(self, gamma=0.99, gae_lambda=0.95):
        """Generalized Advantage Estimation"""
        returns = []
        advantages = []
        gae = 0
        
        for t in reversed(range(len(self.rewards))):
            if t == len(self.rewards) - 1:
                next_value = 0
            else:
                next_value = self.values[t + 1]
            
            # Ensure values are scalars
            reward = self.rewards[t] if isinstance(self.rewards[t], (int, float)) else self.rewards[t].item()
            value = self.values[t] if isinstance(self.values[t], (int, float)) else self.values[t].item()
            done = self.dones[t] if isinstance(self.dones[t], bool) else self.dones[t].item()
            
            delta = reward + gamma * next_value * (1 - done) - value
            gae = delta + gamma * gae_lambda * (1 - done) * gae
            
            # Replace NaN/Inf with 0
            gae = 0.0 if not (isinstance(gae, (int, float)) and abs(gae) < 1e10) else gae
            ret = gae + value
            ret = 0.0 if not (isinstance(ret, (int, float)) and abs(ret) < 1e10) else ret
            
            advantages.insert(0, gae)
            returns.insert(0, ret)
        
        returns_tensor = torch.stack([torch.tensor(r, dtype=torch.float32) for r in returns])
        advantages_tensor = torch.stack([torch.tensor(a, dtype=torch.float32) for a in advantages])
        
        # Replace any remaining NaN/Inf values
        returns_tensor = torch.where(torch.isfinite(returns_tensor), returns_tensor, torch.zeros_like(returns_tensor))
        advantages_tensor = torch.where(torch.isfinite(advantages_tensor), advantages_tensor, torch.zeros_like(advantages_tensor))
        
        return returns_tensor, advantages_tensor
    
    def clear(self):
        self.states, self.actions, self.log_probs = [], [], []
        self.rewards, self.values, self.dones = [], [], []
    
    def __len__(self):
        return len(self.states)


class PPOUpdater:
    """PPO Update Logic"""
    
    def __init__(self, policy_net, lr=1e-3, epochs=3, clip_ratio=0.2):
        self.policy_net = policy_net
        self.optimizer = optim.Adam(policy_net.parameters(), lr=lr)
        self.epochs = epochs
        self.clip_ratio = clip_ratio
    
    def update(self, buffer, batch_size=32):
        """PPO update using collected experiences"""
        if len(buffer) == 0:
            return
        
        # Get device from policy network
        device = next(self.policy_net.parameters()).device
        
        returns, advantages = buffer.compute_returns_and_advantage()
        
        # Move returns and advantages to correct device
        returns = returns.to(device)
        advantages = advantages.to(device)
        
        # Normalize advantages (handle zero std and NaN)
        adv_mean = advantages.mean()
        adv_std = advantages.std()
        if adv_std < 1e-8 or not torch.isfinite(adv_std):
            advantages = advantages - adv_mean  # Just center if std is too small
        else:
            advantages = (advantages - adv_mean) / adv_std
        # Replace any NaN/Inf values
        advantages = torch.where(torch.isfinite(advantages), advantages, torch.zeros_like(advantages))
        
        # Convert lists to tensors and move to correct device
        states = torch.stack(buffer.states).to(device)
        actions = torch.stack(buffer.actions).to(device)
        old_log_probs = torch.stack(buffer.log_probs).to(device)
        
        for epoch in range(self.epochs):
            # Shuffle indices
            indices = torch.randperm(len(states))
            
            for i in range(0, len(states), batch_size):
                batch_indices = indices[i:i+batch_size]
                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_returns = returns[batch_indices]
                batch_advantages = advantages[batch_indices]
                
                # Re-evaluate with current policy
                new_log_probs, entropy, values = self.policy_net.evaluate_action(
                    batch_states, batch_actions
                )
                
                # PPO clipped objective
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio) * batch_advantages
                
                loss_policy = -torch.min(surr1, surr2).mean()
                loss_value = ((values - batch_returns) ** 2).mean()
                loss_entropy = -entropy.mean()
                
                total_loss = loss_policy + 0.5 * loss_value + 0.01 * loss_entropy
                
                self.optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
                self.optimizer.step()

