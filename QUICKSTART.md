# Quick Start Guide

## Installation

```bash
pip install -r requirements.txt
```

## Basic Usage

### 1. Simple Inference

```python
import torch
from fusionmamba import FusionMamba
from rl_fusion import PolicyNetwork, StateExtractor

# Create models
device = 'cuda' if torch.cuda.is_available() else 'cpu'
fusionmamba = FusionMamba().to(device)
policy_net = PolicyNetwork().to(device)
state_extractor = StateExtractor()

# Create input images
img1 = torch.randn(1, 1, 256, 256).to(device)
img2 = torch.randn(1, 1, 256, 256).to(device)

# Run inference
fusionmamba.eval()
policy_net.eval()
with torch.no_grad():
    fused_img, features = fusionmamba(img1, img2)
    state = state_extractor(features['mod1'], features['mod2'], features['fused'])
    action, _, value = policy_net.sample_action(state)
    print(f"Fusion complete! Action: {action.item():.4f}")
```

### 2. Training

```bash
# Train with default configuration
python main.py --mode train --config config.yaml

# Train with custom settings
python main.py --mode train --config config.yaml --device cuda
```

### 3. Evaluation

```bash
# Evaluate trained model
python main.py --mode eval --checkpoint ./checkpoints/best_rl_fusionmamba.pth
```

### 4. Demo

```bash
# Run demo inference
python main.py --mode demo
```

## Project Structure

```
.
├── fusionmamba/          # Core architecture
│   ├── fusionmamba.py   # Main network
│   └── modules.py       # ESSM, LDC, ECA, DFEM, CMFM, DFFM
├── rl_fusion/          # RL components
│   ├── state_extractor.py
│   ├── policy_network.py
│   ├── rl_dffm.py
│   ├── training.py
│   ├── train_pipeline.py
│   └── evaluation.py
├── config.yaml         # Configuration
├── main.py             # Entry point
└── example_usage.py    # Examples
```

## Key Components

### FusionMamba
- **ESSM**: Efficient State Space Module for long-range dependencies
- **LDC**: Learnable Descriptive Convolution for local texture
- **ECA**: Efficient Channel Attention
- **DFFM**: Dynamic Feature Fusion Module

### RL Components
- **StateExtractor**: Extracts 15-dimensional state from features
- **PolicyNetwork**: PPO-based policy with continuous actions
- **HybridTrainer**: Combines supervised and RL losses

## Configuration

Edit `config.yaml` to customize:
- Learning rates (model: 1e-4, policy: 1e-3)
- Batch size and epochs
- RL parameters (discount factor, PPO clip ratio)
- Loss weights

## Next Steps

1. **Prepare your data**: Replace dummy dataloader with your dataset
2. **Customize rewards**: Modify reward function in `training.py`
3. **Add downstream tasks**: Integrate detection/segmentation models
4. **Experiment**: Try different state/action spaces and reward designs

## Troubleshooting

- **Import errors**: Make sure all dependencies are installed
- **CUDA out of memory**: Reduce batch size in config.yaml
- **Training instability**: Reduce learning rates or increase gradient clipping
- **Poor fusion quality**: Adjust loss weights or reward function

## References

See `README.md` for detailed documentation and the comprehensive guide for theoretical background.



