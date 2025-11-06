"""
Quick training script for medical image fusion
"""

import torch
from pathlib import Path
from fusionmamba import FusionMamba
from rl_fusion import PolicyNetwork
from rl_fusion.train_pipeline import train_rl_fusionmamba
from datasets import create_medical_dataloader
import yaml


def main():
    # Configuration
    data_dir = './data'
    dataset_type = 'simple'  # or 'traintest'
    modality1 = 'CT'
    modality2 = 'MRI'
    batch_size = 2
    num_epochs = 100
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print(f"Training on device: {device}")
    
    # Determine data path
    if dataset_type == 'traintest':
        data_path = Path(data_dir) / 'MyDatasets' / f'{modality1}-{modality2}'
        if not data_path.exists():
            data_path = Path(data_dir) / f'{modality1}-{modality2}'
    else:
        data_path = Path(data_dir) / f'{modality1}-{modality2}'
        if not data_path.exists():
            data_path = Path(data_dir) / 'MyDatasets' / f'{modality1}-{modality2}' / 'train'
    
    print(f"Loading data from: {data_path}")
    
    # Create dataloader
    try:
        train_loader = create_medical_dataloader(
            data_dir=str(data_path),
            dataset_type=dataset_type,
            split='train',
            modality1=modality1,
            modality2=modality2,
            batch_size=batch_size,
            shuffle=True,
            img_size=(256, 256),
            num_workers=2
        )
        print(f"Loaded {len(train_loader.dataset)} training pairs")
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return
    
    # Create models
    fusionmamba = FusionMamba(
        in_channels=1,
        out_channels=1,
        base_channels=96,
        num_layers=4
    ).to(device)
    
    policy_net = PolicyNetwork(
        state_dim=15,
        action_dim=1,
        hidden_dim=64
    ).to(device)
    
    # Training parameters
    train_kwargs = {
        'lr_model': 1e-4,
        'lr_policy': 1e-3,
        'buffer_size': 2048,
        'ppo_epochs': 3,
        'clip_ratio': 0.2,
        'ppo_batch_size': 32,
        'ppo_update_freq': 10,
        'print_freq': 10,
        'save_freq': 10
    }
    
    # Train
    print("Starting training...")
    fusionmamba, policy_net = train_rl_fusionmamba(
        fusionmamba=fusionmamba,
        policy_net=policy_net,
        train_loader=train_loader,
        num_epochs=num_epochs,
        downstream_model=None,
        save_dir='./checkpoints',
        device=device,
        **train_kwargs
    )
    
    print("Training completed!")


if __name__ == '__main__':
    main()


