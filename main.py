"""
Main entry point for RL-Guided FusionMamba training and evaluation
"""

import torch
import argparse
import yaml
from pathlib import Path

from fusionmamba import FusionMamba
from rl_fusion import PolicyNetwork
from rl_fusion.train_pipeline import train_rl_fusionmamba
from rl_fusion.evaluation import evaluate_rl_fusionmamba
from datasets import create_medical_dataloader


def load_config(config_path):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def create_dummy_dataloader(batch_size=2, num_batches=100, img_size=(256, 256)):
    """Create a dummy dataloader for testing"""
    class DummyDataset:
        def __init__(self, num_samples, img_size):
            self.num_samples = num_samples
            self.img_size = img_size
        
        def __len__(self):
            return self.num_samples
        
        def __getitem__(self, idx):
            # Create dummy images
            img1 = torch.randn(1, *self.img_size)
            img2 = torch.randn(1, *self.img_size)
            return img1, img2
    
    dataset = DummyDataset(num_batches * batch_size, img_size)
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True
    )
    return dataloader


def main():
    parser = argparse.ArgumentParser(description='RL-Guided FusionMamba Training')
    parser.add_argument('--config', type=str, default='config.yaml',
                        help='Path to configuration file')
    parser.add_argument('--mode', type=str, default='train',
                        choices=['train', 'eval', 'demo'],
                        help='Mode: train, eval, or demo')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to checkpoint file for evaluation')
    parser.add_argument('--data_dir', type=str, default='./data',
                        help='Path to data directory')
    parser.add_argument('--dataset_type', type=str, default='simple',
                        choices=['simple', 'traintest'],
                        help='Dataset structure type: simple (CT-MRI/) or traintest (train/test/)')
    parser.add_argument('--modality1', type=str, default='CT',
                        help='Name of first modality folder')
    parser.add_argument('--modality2', type=str, default='MRI',
                        help='Name of second modality folder')
    parser.add_argument('--device', type=str, default=None,
                        help='Device to use (cuda/cpu). Auto-detect if not specified')
    
    args = parser.parse_args()
    
    # Load configuration
    if Path(args.config).exists():
        config = load_config(args.config)
    else:
        print(f"Config file {args.config} not found. Using defaults.")
        config = {
            'training': {'num_epochs': 10, 'batch_size': 2},
            'model': {'base_channels': 96, 'num_layers': 4},
            'policy': {'state_dimension': 15, 'action_dimension': 1, 'hidden_dimension': 64}
        }
    
    # Determine device
    if args.device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    
    print(f"Using device: {device}")
    
    # Create models
    model_config = config.get('model', {})
    fusionmamba = FusionMamba(
        in_channels=model_config.get('in_channels', 1),
        out_channels=model_config.get('out_channels', 1),
        base_channels=model_config.get('base_channels', 96),
        num_layers=model_config.get('num_layers', 4)
    )
    
    policy_config = config.get('policy', {})
    policy_net = PolicyNetwork(
        state_dim=policy_config.get('state_dimension', 15),
        action_dim=policy_config.get('action_dimension', 1),
        hidden_dim=policy_config.get('hidden_dimension', 64)
    )
    
    if args.mode == 'train':
        # Create dataloader from actual data
        train_config = config.get('training', {})
        
        # Determine data path
        if args.dataset_type == 'traintest':
            data_path = Path(args.data_dir) / 'MyDatasets' / f'{args.modality1}-{args.modality2}'
            if not data_path.exists():
                # Try alternative path
                data_path = Path(args.data_dir) / f'{args.modality1}-{args.modality2}'
        else:
            data_path = Path(args.data_dir) / f'{args.modality1}-{args.modality2}'
            if not data_path.exists():
                # Try MyDatasets path
                data_path = Path(args.data_dir) / 'MyDatasets' / f'{args.modality1}-{args.modality2}' / 'train'
        
        print(f"Loading training data from: {data_path}")
        
        try:
            train_loader = create_medical_dataloader(
                data_dir=str(data_path),
                dataset_type=args.dataset_type,
                split='train',
                modality1=args.modality1,
                modality2=args.modality2,
                batch_size=train_config.get('batch_size', 2),
                shuffle=True,
                img_size=(256, 256),
                num_workers=2
            )
            print(f"Successfully loaded {len(train_loader.dataset)} training pairs")
        except Exception as e:
            print(f"Error loading dataset: {e}")
            print("Falling back to dummy dataset...")
            train_loader = create_dummy_dataloader(
                batch_size=train_config.get('batch_size', 2),
                num_batches=100
            )
        
        # Training parameters
        train_kwargs = {
            'lr_model': train_config.get('learning_rate_model', 1e-4),
            'lr_policy': train_config.get('learning_rate_policy', 1e-3),
            'buffer_size': config.get('rl', {}).get('buffer_size', 2048),
            'ppo_epochs': config.get('rl', {}).get('ppo_epochs', 3),
            'clip_ratio': config.get('rl', {}).get('ppo_clip_ratio', 0.2),
            'ppo_batch_size': config.get('rl', {}).get('ppo_batch_size', 32),
            'ppo_update_freq': config.get('rl', {}).get('ppo_update_freq', 10),
            'print_freq': train_config.get('print_freq', 100),
            'save_freq': train_config.get('save_freq', 10)
        }
        
        # Train
        print("Starting training...")
        fusionmamba, policy_net = train_rl_fusionmamba(
            fusionmamba=fusionmamba,
            policy_net=policy_net,
            train_loader=train_loader,
            num_epochs=train_config.get('num_epochs', 10),
            downstream_model=None,  # Add downstream model if available
            save_dir=config.get('paths', {}).get('checkpoint_dir', './checkpoints'),
            device=device,
            **train_kwargs
        )
        
        print("Training completed!")
    
    elif args.mode == 'eval':
        # Load checkpoint if provided
        if args.checkpoint:
            checkpoint = torch.load(args.checkpoint, map_location=device)
            fusionmamba.load_state_dict(checkpoint['fusionmamba'])
            policy_net.load_state_dict(checkpoint['policy_net'])
            print(f"Loaded checkpoint from {args.checkpoint}")
        
        # Create test dataloader
        if args.dataset_type == 'traintest':
            test_data_path = Path(args.data_dir) / 'MyDatasets' / f'{args.modality1}-{args.modality2}'
            if not test_data_path.exists():
                test_data_path = Path(args.data_dir) / f'{args.modality1}-{args.modality2}'
        else:
            test_data_path = Path(args.data_dir) / f'{args.modality1}-{args.modality2}'
            if not test_data_path.exists():
                test_data_path = Path(args.data_dir) / 'MyDatasets' / f'{args.modality1}-{args.modality2}' / 'test'
        
        try:
            test_loader = create_medical_dataloader(
                data_dir=str(test_data_path),
                dataset_type=args.dataset_type,
                split='test',
                modality1=args.modality1,
                modality2=args.modality2,
                batch_size=2,
                shuffle=False,
                img_size=(256, 256),
                num_workers=2
            )
            print(f"Successfully loaded {len(test_loader.dataset)} test pairs")
        except Exception as e:
            print(f"Error loading test dataset: {e}")
            print("Falling back to dummy dataset...")
            test_loader = create_dummy_dataloader(batch_size=2, num_batches=10)
        
        # Evaluate
        print("Starting evaluation...")
        results = evaluate_rl_fusionmamba(
            model=fusionmamba,
            policy_net=policy_net,
            test_loader=test_loader,
            device=device,
            downstream_model=None
        )
        
        print("\nEvaluation Results:")
        for metric, value in results.items():
            print(f"  {metric}: {value:.4f}")
    
    elif args.mode == 'demo':
        # Demo: run inference on dummy data
        fusionmamba.eval()
        policy_net.eval()
        
        # Create dummy input
        img1 = torch.randn(1, 1, 256, 256).to(device)
        img2 = torch.randn(1, 1, 256, 256).to(device)
        
        print("Running inference...")
        with torch.no_grad():
            fused, features = fusionmamba(img1, img2)
            
            from rl_fusion import StateExtractor
            state_extractor = StateExtractor(feature_dim=96)
            state = state_extractor(features['mod1'], features['mod2'], features['fused'])
            action, _, value = policy_net.sample_action(state)
            
            print(f"Fused image shape: {fused.shape}")
            print(f"State shape: {state.shape}")
            print(f"Action: {action.item():.4f}")
            print(f"Value: {value.item():.4f}")
        
        print("Demo completed!")


if __name__ == '__main__':
    main()
