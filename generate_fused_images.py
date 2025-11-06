"""
Generate fused images from trained RL-Guided FusionMamba model
"""

import torch
import numpy as np
from PIL import Image
from pathlib import Path
import argparse
from fusionmamba import FusionMamba
from rl_fusion import PolicyNetwork, StateExtractor
from rl_fusion.evaluation import apply_rl_action
from datasets import create_medical_dataloader


def load_trained_model(checkpoint_path, device='cuda'):
    """Load trained FusionMamba and PolicyNetwork"""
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
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    fusionmamba.load_state_dict(checkpoint['fusionmamba'])
    policy_net.load_state_dict(checkpoint['policy_net'])
    
    fusionmamba.eval()
    policy_net.eval()
    
    print(f"✓ Loaded model from {checkpoint_path}")
    return fusionmamba, policy_net


def fuse_single_pair(img1_path, img2_path, fusionmamba, policy_net, 
                     output_path, device='cuda', img_size=(256, 256)):
    """Fuse a single pair of images"""
    print(f"Fusing: {Path(img1_path).name} + {Path(img2_path).name}")
    
    # Load images
    img1 = Image.open(img1_path).convert('L').resize(img_size, Image.BILINEAR)
    img2 = Image.open(img2_path).convert('L').resize(img_size, Image.BILINEAR)
    
    # Convert to tensor
    img1_array = np.array(img1, dtype=np.float32) / 255.0
    img2_array = np.array(img2, dtype=np.float32) / 255.0
    
    img1_tensor = torch.from_numpy(img1_array).unsqueeze(0).unsqueeze(0).to(device)
    img2_tensor = torch.from_numpy(img2_array).unsqueeze(0).unsqueeze(0).to(device)
    
    # Fuse
    state_extractor = StateExtractor(feature_dim=96)
    
    with torch.no_grad():
        fused_img, features = fusionmamba(img1_tensor, img2_tensor)
        
        # RL-guided refinement
        state = state_extractor(features['mod1'], features['mod2'], features['fused'])
        action, _, value = policy_net.sample_action(state)
        refined_fused = apply_rl_action(fused_img, action, features)
    
    # Convert to numpy and save
    fused_numpy = refined_fused[0, 0].cpu().numpy()
    fused_numpy = np.clip(fused_numpy, 0, 1)  # Ensure [0, 1] range
    
    # Convert to uint8 and save
    fused_img_pil = Image.fromarray((fused_numpy * 255).astype(np.uint8))
    fused_img_pil.save(output_path)
    
    print(f"✓ Saved fused image to {output_path}")
    print(f"  RL Action: {action.item():.4f}, Value: {value.item():.4f}")
    return refined_fused


def fuse_dataset(test_loader, fusionmamba, policy_net, output_dir, device='cuda'):
    """Fuse entire test dataset"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    state_extractor = StateExtractor(feature_dim=96)
    
    print(f"Fusing {len(test_loader.dataset)} image pairs...")
    
    with torch.no_grad():
        for batch_idx, (img1, img2) in enumerate(test_loader):
            img1 = img1.to(device)
            img2 = img2.to(device)
            
            # Fuse
            fused_img, features = fusionmamba(img1, img2)
            
            # RL-guided refinement
            state = state_extractor(features['mod1'], features['mod2'], features['fused'])
            action, _, _ = policy_net.sample_action(state)
            refined_fused = apply_rl_action(fused_img, action, features)
            
            # Save each image in batch
            for i in range(refined_fused.shape[0]):
                fused_numpy = refined_fused[i, 0].cpu().numpy()
                fused_numpy = np.clip(fused_numpy, 0, 1)
                
                fused_img_pil = Image.fromarray((fused_numpy * 255).astype(np.uint8))
                output_path = output_dir / f"fused_{batch_idx * test_loader.batch_size + i:04d}.png"
                fused_img_pil.save(output_path)
            
            if (batch_idx + 1) % 10 == 0:
                print(f"  Processed {batch_idx + 1} batches ({len(test_loader.dataset)} total)...")
    
    print(f"✓ Saved {len(test_loader.dataset)} fused images to {output_dir}")


def fuse_from_dataset_folder(data_dir, fusionmamba, policy_net, output_dir, 
                             modality1='CT', modality2='MRI', device='cuda'):
    """Fuse all pairs from a dataset folder"""
    data_path = Path(data_dir)
    modality1_dir = data_path / modality1
    modality2_dir = data_path / modality2
    
    if not modality1_dir.exists() or not modality2_dir.exists():
        print(f"Error: Modality folders not found in {data_dir}")
        return
    
    # Get matching image pairs
    modality1_files = sorted(list(modality1_dir.glob('*.*')))
    modality2_files = sorted(list(modality2_dir.glob('*.*')))
    
    modality1_names = {f.name for f in modality1_files}
    modality2_names = {f.name for f in modality2_files}
    common_names = sorted(list(modality1_names & modality2_names))
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Found {len(common_names)} image pairs to fuse")
    
    for name in common_names:
        img1_path = modality1_dir / name
        img2_path = modality2_dir / name
        output_path = output_dir / f"fused_{name}"
        
        try:
            fuse_single_pair(
                str(img1_path), str(img2_path), 
                fusionmamba, policy_net,
                str(output_path), device
            )
        except Exception as e:
            print(f"  Error fusing {name}: {e}")
            continue
    
    print(f"✓ Completed! Fused images saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description='Generate fused images using trained RL-Guided FusionMamba',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Fuse a single pair
  python generate_fused_images.py --mode single \\
      --checkpoint ./checkpoints/best_rl_fusionmamba.pth \\
      --img1 ./data/CT-MRI/CT/16003.png \\
      --img2 ./data/CT-MRI/MRI/16003.png \\
      --output ./fused_16003.png

  # Fuse entire test dataset
  python generate_fused_images.py --mode dataset \\
      --checkpoint ./checkpoints/best_rl_fusionmamba.pth \\
      --data_dir ./data --dataset_type simple \\
      --modality1 CT --modality2 MRI \\
      --output ./fused_results

  # Fuse all pairs from a folder
  python generate_fused_images.py --mode folder \\
      --checkpoint ./checkpoints/best_rl_fusionmamba.pth \\
      --data_dir ./data/CT-MRI \\
      --modality1 CT --modality2 MRI \\
      --output ./fused_results
        """
    )
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to trained model checkpoint')
    parser.add_argument('--mode', type=str, default='dataset',
                        choices=['single', 'dataset', 'folder'],
                        help='Fusion mode: single pair, test dataset, or folder')
    parser.add_argument('--img1', type=str, default=None,
                        help='Path to first image (for single mode)')
    parser.add_argument('--img2', type=str, default=None,
                        help='Path to second image (for single mode)')
    parser.add_argument('--output', type=str, default='./fused_output',
                        help='Output path (file for single, dir for dataset/folder)')
    parser.add_argument('--data_dir', type=str, default='./data',
                        help='Data directory (for dataset/folder mode)')
    parser.add_argument('--dataset_type', type=str, default='simple',
                        choices=['simple', 'traintest'],
                        help='Dataset structure type')
    parser.add_argument('--modality1', type=str, default='CT',
                        help='Name of first modality folder')
    parser.add_argument('--modality2', type=str, default='MRI',
                        help='Name of second modality folder')
    parser.add_argument('--device', type=str, default=None,
                        help='Device (cuda/cpu). Auto-detect if not specified')
    
    args = parser.parse_args()
    
    device = args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print()
    
    # Load model
    try:
        fusionmamba, policy_net = load_trained_model(args.checkpoint, device)
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    print()
    
    if args.mode == 'single':
        if not args.img1 or not args.img2:
            print("Error: --img1 and --img2 required for single mode")
            return
        
        fuse_single_pair(
            args.img1, args.img2, fusionmamba, policy_net,
            args.output, device
        )
    
    elif args.mode == 'dataset':
        # Create test dataloader
        if args.dataset_type == 'traintest':
            test_data_path = Path(args.data_dir) / 'MyDatasets' / f'{args.modality1}-{args.modality2}'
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
                num_workers=0
            )
            print()
            fuse_dataset(test_loader, fusionmamba, policy_net, args.output, device)
        except Exception as e:
            print(f"Error loading dataset: {e}")
            return
    
    elif args.mode == 'folder':
        fuse_from_dataset_folder(
            args.data_dir, fusionmamba, policy_net, args.output,
            args.modality1, args.modality2, device
        )
    
    print()
    print("Fusion completed!")


if __name__ == '__main__':
    main()


