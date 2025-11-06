"""
Example usage of RL-Guided FusionMamba
"""

import torch
from fusionmamba import FusionMamba
from rl_fusion import PolicyNetwork, StateExtractor
from rl_fusion.train_pipeline import train_rl_fusionmamba
from rl_fusion.evaluation import evaluate_rl_fusionmamba


def example_inference():
    """Example: Simple inference with RL-guided fusion"""
    print("=" * 50)
    print("Example: RL-Guided FusionMamba Inference")
    print("=" * 50)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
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
    
    state_extractor = StateExtractor(feature_dim=96)
    
    # Create dummy input images
    img1 = torch.randn(1, 1, 256, 256).to(device)
    img2 = torch.randn(1, 1, 256, 256).to(device)
    
    print(f"Input image 1 shape: {img1.shape}")
    print(f"Input image 2 shape: {img2.shape}")
    
    # Forward pass
    fusionmamba.eval()
    policy_net.eval()
    
    with torch.no_grad():
        # Get fusion
        fused_img, features = fusionmamba(img1, img2)
        print(f"Fused image shape: {fused_img.shape}")
        
        # Extract state
        state = state_extractor(features['mod1'], features['mod2'], features['fused'])
        print(f"State shape: {state.shape}")
        
        # Get RL action
        action, log_prob, value = policy_net.sample_action(state)
        print(f"RL Action: {action.item():.4f}")
        print(f"Log Probability: {log_prob.item():.4f}")
        print(f"Value: {value.item():.4f}")
        
        # Apply RL-guided refinement
        action_normalized = (action + 1) / 2  # Convert from [-1, 1] to [0, 1]
        B, C, H, W = fused_img.shape
        action_expanded = action_normalized.view(B, 1, 1, 1).expand(B, 1, H, W)
        refined_fused = action_expanded * fused_img + (1 - action_expanded) * features['mod1']
        
        print(f"Refined fused image shape: {refined_fused.shape}")
    
    print("\nInference completed successfully!")


def example_training_setup():
    """Example: Setting up training"""
    print("=" * 50)
    print("Example: Training Setup")
    print("=" * 50)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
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
    
    # Count parameters
    fusionmamba_params = sum(p.numel() for p in fusionmamba.parameters())
    policy_params = sum(p.numel() for p in policy_net.parameters())
    
    print(f"FusionMamba parameters: {fusionmamba_params:,}")
    print(f"Policy Network parameters: {policy_params:,}")
    print(f"Total parameters: {fusionmamba_params + policy_params:,}")
    
    # Create dummy dataset
    class DummyDataset:
        def __init__(self, num_samples=100):
            self.num_samples = num_samples
        
        def __len__(self):
            return self.num_samples
        
        def __getitem__(self, idx):
            return torch.randn(1, 256, 256), torch.randn(1, 256, 256)
    
    dataset = DummyDataset(num_samples=100)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=2, shuffle=True)
    
    print(f"\nDataset size: {len(dataset)}")
    print(f"Batch size: {dataloader.batch_size}")
    print(f"Number of batches: {len(dataloader)}")
    
    print("\nTraining setup completed!")
    print("To start training, run:")
    print("  python main.py --mode train --config config.yaml")


def example_evaluation_setup():
    """Example: Setting up evaluation"""
    print("=" * 50)
    print("Example: Evaluation Setup")
    print("=" * 50)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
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
    
    # Create dummy test dataset
    class DummyTestDataset:
        def __init__(self, num_samples=20):
            self.num_samples = num_samples
        
        def __len__(self):
            return self.num_samples
        
        def __getitem__(self, idx):
            return torch.randn(1, 256, 256), torch.randn(1, 256, 256)
    
    test_dataset = DummyTestDataset(num_samples=20)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=2, shuffle=False)
    
    print(f"Test dataset size: {len(test_dataset)}")
    print(f"Number of test batches: {len(test_loader)}")
    
    print("\nEvaluation setup completed!")
    print("To run evaluation, use:")
    print("  results = evaluate_rl_fusionmamba(fusionmamba, policy_net, test_loader, device)")


if __name__ == '__main__':
    print("\n" + "=" * 50)
    print("RL-Guided FusionMamba - Example Usage")
    print("=" * 50 + "\n")
    
    # Run examples
    example_inference()
    print("\n")
    example_training_setup()
    print("\n")
    example_evaluation_setup()
    
    print("\n" + "=" * 50)
    print("All examples completed!")
    print("=" * 50)



