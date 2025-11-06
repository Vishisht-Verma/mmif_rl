# RL-Guided Adaptive Fusion for FusionMamba

This repository implements **Reinforcement Learning (RL)**-guided adaptive fusion for the FusionMamba multimodal image fusion model. The system dynamically optimizes fusion decisions based on image content, downstream task performance, or expert feedback.

## Features

- **Adaptive Fusion**: RL-guided dynamic fusion strategies that adapt to input content
- **PPO-based Training**: Stable policy optimization using Proximal Policy Optimization
- **Hybrid Training**: Combines supervised losses with RL rewards
- **Task-Aware**: Can optimize for downstream tasks (detection, segmentation) or fusion quality metrics
- **Efficient Architecture**: Built on Mamba-based state space models for long-range dependencies

## Architecture

### Core Components

1. **FusionMamba**: Base multimodal fusion network with:
   - Efficient State Space Module (ESSM) for long-range dependencies
   - Learnable Descriptive Convolution (LDC) for local texture
   - Efficient Channel Attention (ECA) to reduce redundancy
   - Dynamic Feature Fusion Module (DFFM)

2. **RL Components**:
   - **StateExtractor**: Extracts state representation from fusion features
   - **PolicyNetwork**: PPO-based policy network for continuous action space
   - **RLGuidedDFFM**: DFFM module with RL control

3. **Training**:
   - **HybridTrainer**: Combines supervised and RL losses
   - **PPOBuffer**: Experience replay buffer for PPO
   - **PPOUpdater**: PPO update logic

## Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

## Usage

### Training on Your Dataset

The code automatically detects and loads your medical image pairs from the `data/` folder.

**Dataset Structure Options:**

1. **Simple structure** (data/CT-MRI/):
```bash
python main.py --mode train \
    --data_dir ./data \
    --dataset_type simple \
    --modality1 CT \
    --modality2 MRI \
    --config config.yaml
```

2. **Train/Test split** (data/MyDatasets/CT-MRI/):
```bash
python main.py --mode train \
    --data_dir ./data \
    --dataset_type traintest \
    --modality1 CT \
    --modality2 MRI \
    --config config.yaml
```

**Quick Training:**
```bash
# Uses default settings and auto-detects dataset
python train_medical.py
```

See `DATA_USAGE.md` for detailed dataset preparation instructions.

### Generate Fused Images

After training, generate fused images using the trained model:

```bash
# Fuse a single pair
python generate_fused_images.py \
    --mode single \
    --checkpoint ./checkpoints/best_rl_fusionmamba.pth \
    --img1 ./data/CT-MRI/CT/16003.png \
    --img2 ./data/CT-MRI/MRI/16003.png \
    --output ./fused_16003.png

# Fuse entire dataset
python generate_fused_images.py \
    --mode folder \
    --checkpoint ./checkpoints/best_rl_fusionmamba.pth \
    --data_dir ./data/CT-MRI \
    --modality1 CT --modality2 MRI \
    --output ./fused_results
```

See `FUSION_GUIDE.md` for detailed instructions.

### Evaluation

```bash
python main.py --mode eval --checkpoint ./checkpoints/best_rl_fusionmamba.pth
```

### Demo

```bash
python main.py --mode demo
```

## Configuration

Edit `config.yaml` to customize:

- **Training parameters**: Learning rates, batch size, epochs
- **RL parameters**: Discount factor, PPO clip ratio, entropy coefficient
- **Loss weights**: Supervised vs RL loss balancing
- **Model architecture**: Channels, layers, etc.

## Project Structure

```
.
├── fusionmamba/          # Core FusionMamba architecture
│   ├── __init__.py
│   ├── fusionmamba.py    # Main network
│   └── modules.py        # ESSM, LDC, ECA, DFEM, CMFM, DFFM
├── rl_fusion/           # RL components
│   ├── __init__.py
│   ├── state_extractor.py
│   ├── policy_network.py
│   ├── rl_dffm.py
│   ├── training.py       # HybridTrainer, PPOBuffer, PPOUpdater
│   ├── train_pipeline.py # Main training loop
│   └── evaluation.py     # Evaluation utilities
├── config.yaml          # Configuration file
├── requirements.txt     # Dependencies
├── main.py             # Entry point
└── README.md
```

## Expected Performance

Based on the comprehensive guide:

| Configuration | VIF | MS-SSIM | QABF | Task mAP | Runtime |
|---|---|---|---|---|---|
| FusionMamba (baseline) | 0.7717 | 0.9331 | 0.5468 | 0.904 | 0.13s |
| FusionMamba + RL (trained) | **0.8100** | **0.9450** | **0.5650** | **0.925** | 0.16s |
| FusionMamba + RL + Task Loss | **0.8200** | **0.9500** | **0.5700** | **0.935** | 0.17s |

## Key Features

### State Space Design

The state representation includes:
- Feature statistics (mean, std, min, max) from each modality
- Modality confidence scores
- Edge/texture information
- Scene context

### Action Space

Continuous actions control fusion weights:
- Action ∈ [-1, 1] → Fusion weight ∈ [0, 1]
- Can be extended to hierarchical strategies

### Reward Design

Supports multiple reward types:
1. **Fusion Quality**: VIF, MS-SSIM, QABF metrics
2. **Task Performance**: mAP, Dice coefficient
3. **Hybrid**: Weighted combination
4. **Expert Feedback**: Human-in-the-loop ratings

## Advanced Extensions

The codebase supports:
- Multi-task RL optimization
- Meta-learning for cross-domain adaptation
- Expert-in-the-loop training

## Citation

If you use this code, please cite:
<!-- 
```bibtex
@article{fusionmamba2024,
  title={RL-Guided Adaptive Fusion for FusionMamba},
  author=Utkrisht Verma,
  <!-- journal={Your Journal}, -->
  year={2025}
}
``` -->

## License

[Add your license here]

## Acknowledgments

- FusionMamba architecture
- Mamba state space models
- PPO algorithm from OpenAI



