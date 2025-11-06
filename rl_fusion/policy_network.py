"""
Policy Network for RL-guided fusion
"""

import torch
import torch.nn as nn
import torch.distributions as dist


class PolicyNetwork(nn.Module):
    """PPO-based policy for continuous fusion actions"""
    
    def __init__(self, state_dim=15, action_dim=1, hidden_dim=64):
        super().__init__()
        
        # Shared feature extraction
        self.fc_shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        # Policy head (actor)
        self.policy_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, action_dim),
            nn.Tanh()  # Output in [-1, 1]
        )
        
        # Value head (critic)
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        # Log standard deviation for continuous actions
        self.log_std = nn.Parameter(torch.zeros(action_dim))
    
    def forward(self, state):
        """
        Args:
            state: (B, state_dim)
        
        Returns:
            action_mean: (B, action_dim)
            action_std: (B, action_dim)
            value: (B, 1)
        """
        # Replace NaN/Inf in input state
        state = torch.where(torch.isfinite(state), state, torch.zeros_like(state))
        
        shared = self.fc_shared(state)
        action_mean = self.policy_head(shared)
        value = self.value_head(shared)
        action_std = torch.exp(self.log_std).expand_as(action_mean)
        
        # Replace NaN/Inf in outputs
        action_mean = torch.where(torch.isfinite(action_mean), action_mean, torch.zeros_like(action_mean))
        value = torch.where(torch.isfinite(value), value, torch.zeros_like(value))
        action_std = torch.where(torch.isfinite(action_std), action_std, torch.ones_like(action_std) * 0.1)
        
        return action_mean, action_std, value
    
    def sample_action(self, state):
        """Sample action from policy"""
        action_mean, action_std, value = self.forward(state)
        # Ensure action_std is positive and not too small
        action_std = torch.clamp(action_std, min=1e-6)
        dist_normal = dist.Normal(action_mean, action_std)
        action = dist_normal.sample()
        log_prob = dist_normal.log_prob(action).sum(dim=-1, keepdim=True)
        
        return action, log_prob, value
    
    def evaluate_action(self, state, action):
        """Evaluate action under current policy"""
        action_mean, action_std, value = self.forward(state)
        # Ensure action_std is positive and not too small
        action_std = torch.clamp(action_std, min=1e-6)
        dist_normal = dist.Normal(action_mean, action_std)
        log_prob = dist_normal.log_prob(action).sum(dim=-1, keepdim=True)
        entropy = dist_normal.entropy().sum(dim=-1, keepdim=True)
        
        return log_prob, entropy, value

