"""
Main training pipeline for RL-guided FusionMamba
"""

import torch
import torch.nn as nn
from pathlib import Path
from typing import Optional, Dict, Any
import os

from fusionmamba import FusionMamba
from .policy_network import PolicyNetwork
from .training import HybridTrainer, PPOBuffer, PPOUpdater


def train_rl_fusionmamba(
    fusionmamba: FusionMamba,
    policy_net: PolicyNetwork,
    train_loader,
    num_epochs=50,
    downstream_model=None,
    save_dir='./checkpoints',
    device='cuda' if torch.cuda.is_available() else 'cpu',
    **kwargs
):
    """
    Main training loop for RL-guided FusionMamba
    
    Args:
        fusionmamba: FusionMamba model
        policy_net: Policy network for RL
        train_loader: DataLoader for training data
        num_epochs: Number of training epochs
        downstream_model: Optional downstream task model
        save_dir: Directory to save checkpoints
        device: Device to train on
        **kwargs: Additional training parameters
    """
    # Move models to device
    fusionmamba = fusionmamba.to(device)
    policy_net = policy_net.to(device)
    
    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    
    # Initialize trainer and PPO components
    trainer = HybridTrainer(
        fusionmamba, policy_net, device,
        lr_model=kwargs.get('lr_model', 1e-4),
        lr_policy=kwargs.get('lr_policy', 1e-3)
    )
    ppo_buffer = PPOBuffer(buffer_size=kwargs.get('buffer_size', 2048))
    ppo_updater = PPOUpdater(
        policy_net,
        lr=kwargs.get('lr_policy', 1e-3),
        epochs=kwargs.get('ppo_epochs', 3),
        clip_ratio=kwargs.get('clip_ratio', 0.2)
    )
    
    best_reward = -float('inf')
    
    print(f"Starting training on {device}")
    print(f"Number of epochs: {num_epochs}")
    print(f"Batch size: {train_loader.batch_size if hasattr(train_loader, 'batch_size') else 'N/A'}")
    
    for epoch in range(num_epochs):
        epoch_loss = 0
        epoch_reward = 0
        episode_count = 0
        
        fusionmamba.train()
        policy_net.train()
        
        for batch_idx, batch in enumerate(train_loader):
            # Handle different data formats
            if isinstance(batch, (list, tuple)):
                if len(batch) >= 2:
                    img1, img2 = batch[0], batch[1]
                    ground_truth = batch[2] if len(batch) > 2 else None
                else:
                    continue
            else:
                # Assume batch is a dict
                img1 = batch.get('img1', batch.get('image1'))
                img2 = batch.get('img2', batch.get('image2'))
                ground_truth = batch.get('ground_truth', batch.get('gt', None))
            
            if img1 is None or img2 is None:
                continue
            
            img1 = img1.to(device)
            img2 = img2.to(device)
            if ground_truth is not None:
                ground_truth = ground_truth.to(device)
            
            # Training step
            try:
                metrics = trainer.train_step(
                    img1, img2, ground_truth,
                    downstream_model=downstream_model
                )
                
                epoch_loss += metrics['total_loss']
                epoch_reward += metrics['reward']
                episode_count += 1
                
                # Store in PPO buffer (every N steps)
                if batch_idx % kwargs.get('ppo_update_freq', 10) == 0:
                    # Extract state for buffer
                    with torch.no_grad():
                        _, features = fusionmamba(img1, img2)
                        state = trainer.state_extractor(
                            features['mod1'], features['mod2'], features['fused']
                        )
                        action, log_prob, value = policy_net.sample_action(state)
                    
                    ppo_buffer.push(
                        state=state[0].cpu() if state.size(0) > 0 else state.cpu(),
                        action=action[0].cpu() if action.size(0) > 0 else action.cpu(),
                        log_prob=log_prob[0].cpu() if log_prob.size(0) > 0 else log_prob.cpu(),
                        reward=torch.tensor(metrics['reward']),
                        value=torch.tensor(metrics['value']),
                        done=False
                    )
                
                if batch_idx % kwargs.get('print_freq', 100) == 0:
                    print(f"Epoch {epoch}, Batch {batch_idx}: "
                          f"Loss={metrics['total_loss']:.4f}, "
                          f"Reward={metrics['reward']:.4f}, "
                          f"Value={metrics['value']:.4f}")
            
            except Exception as e:
                print(f"Error in batch {batch_idx}: {e}")
                continue
        
        # PPO update
        if len(ppo_buffer) > 0:
            ppo_updater.update(ppo_buffer, batch_size=kwargs.get('ppo_batch_size', 32))
            ppo_buffer.clear()
        
        if episode_count > 0:
            avg_loss = epoch_loss / episode_count
            avg_reward = epoch_reward / episode_count
            
            print(f"Epoch {epoch}: Avg Loss={avg_loss:.4f}, Avg Reward={avg_reward:.4f}")
            
            # Save best model
            if avg_reward > best_reward:
                best_reward = avg_reward
                checkpoint = {
                    'fusionmamba': fusionmamba.state_dict(),
                    'policy_net': policy_net.state_dict(),
                    'epoch': epoch,
                    'reward': avg_reward,
                    'loss': avg_loss
                }
                torch.save(checkpoint, f'{save_dir}/best_rl_fusionmamba.pth')
                print(f"Saved best model with reward {best_reward:.4f}")
        
        # Save periodic checkpoints
        if (epoch + 1) % kwargs.get('save_freq', 10) == 0:
            checkpoint = {
                'fusionmamba': fusionmamba.state_dict(),
                'policy_net': policy_net.state_dict(),
                'epoch': epoch,
                'reward': avg_reward if episode_count > 0 else 0,
                'loss': avg_loss if episode_count > 0 else 0
            }
            torch.save(checkpoint, f'{save_dir}/checkpoint_epoch_{epoch+1}.pth')
    
    print("Training completed!")
    return fusionmamba, policy_net



