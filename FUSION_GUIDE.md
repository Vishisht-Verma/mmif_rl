# How to Generate Fused Images After Training

## Quick Start

After training, you'll have a checkpoint file (e.g., `./checkpoints/best_rl_fusionmamba.pth`). Use it to generate fused images.

## Method 1: Fuse a Single Pair of Images

```bash
python generate_fused_images.py \
    --mode single \
    --checkpoint ./checkpoints/best_rl_fusionmamba.pth \
    --img1 ./data/CT-MRI/CT/16003.png \
    --img2 ./data/CT-MRI/MRI/16003.png \
    --output ./fused_16003.png
```

**Output**: Single fused image file

## Method 2: Fuse Entire Test Dataset

```bash
python generate_fused_images.py \
    --mode dataset \
    --checkpoint ./checkpoints/best_rl_fusionmamba.pth \
    --data_dir ./data \
    --dataset_type simple \
    --modality1 CT \
    --modality2 MRI \
    --output ./fused_results
```

**Output**: Folder with all fused images (`fused_0000.png`, `fused_0001.png`, ...)

## Method 3: Fuse All Pairs from a Folder

```bash
python generate_fused_images.py \
    --mode folder \
    --checkpoint ./checkpoints/best_rl_fusionmamba.pth \
    --data_dir ./data/CT-MRI \
    --modality1 CT \
    --modality2 MRI \
    --output ./fused_results
```

**Output**: Folder with fused images (one per input pair, preserving original filenames)

## Using Python Directly

```python
import torch
from fusionmamba import FusionMamba
from rl_fusion import PolicyNetwork, StateExtractor
from rl_fusion.evaluation import apply_rl_action
from PIL import Image
import numpy as np

# Load model
device = 'cuda' if torch.cuda.is_available() else 'cpu'
checkpoint = torch.load('./checkpoints/best_rl_fusionmamba.pth', map_location=device)

fusionmamba = FusionMamba().to(device)
policy_net = PolicyNetwork().to(device)
fusionmamba.load_state_dict(checkpoint['fusionmamba'])
policy_net.load_state_dict(checkpoint['policy_net'])

fusionmamba.eval()
policy_net.eval()

# Load images
img1 = Image.open('path/to/ct_image.png').convert('L').resize((256, 256))
img2 = Image.open('path/to/mri_image.png').convert('L').resize((256, 256))

# Convert to tensor
img1_tensor = torch.from_numpy(np.array(img1, dtype=np.float32) / 255.0).unsqueeze(0).unsqueeze(0).to(device)
img2_tensor = torch.from_numpy(np.array(img2, dtype=np.float32) / 255.0).unsqueeze(0).unsqueeze(0).to(device)

# Fuse
state_extractor = StateExtractor()
with torch.no_grad():
    fused_img, features = fusionmamba(img1_tensor, img2_tensor)
    state = state_extractor(features['mod1'], features['mod2'], features['fused'])
    action, _, value = policy_net.sample_action(state)
    refined_fused = apply_rl_action(fused_img, action, features)

# Save
fused_numpy = refined_fused[0, 0].cpu().numpy()
fused_numpy = np.clip(fused_numpy, 0, 1)
fused_img_pil = Image.fromarray((fused_numpy * 255).astype(np.uint8))
fused_img_pil.save('fused_output.png')
print("Fused image saved!")
```

## Command-Line Options

### Required
- `--checkpoint`: Path to trained model checkpoint

### Mode-Specific
- **Single mode**: `--img1`, `--img2`, `--output` (file path)
- **Dataset mode**: `--data_dir`, `--dataset_type`, `--modality1`, `--modality2`, `--output` (directory)
- **Folder mode**: `--data_dir`, `--modality1`, `--modality2`, `--output` (directory)

### Optional
- `--device`: Device to use (cuda/cpu). Auto-detects if not specified

## Examples for Different Modalities

### CT-MRI Fusion
```bash
python generate_fused_images.py \
    --mode folder \
    --checkpoint ./checkpoints/best_rl_fusionmamba.pth \
    --data_dir ./data/CT-MRI \
    --modality1 CT \
    --modality2 MRI \
    --output ./fused_ct_mri
```

### PET-MRI Fusion
```bash
python generate_fused_images.py \
    --mode folder \
    --checkpoint ./checkpoints/best_rl_fusionmamba.pth \
    --data_dir ./data/PET-MRI \
    --modality1 PET \
    --modality2 MRI \
    --output ./fused_pet_mri
```

### SPECT-MRI Fusion
```bash
python generate_fused_images.py \
    --mode folder \
    --checkpoint ./checkpoints/best_rl_fusionmamba.pth \
    --data_dir ./data/SPECT-MRI \
    --modality1 SPECT \
    --modality2 MRI \
    --output ./fused_spect_mri
```

## Output Format

- **Format**: PNG images (grayscale)
- **Size**: 256×256 pixels (same as input)
- **Value Range**: 0-255 (8-bit)
- **Naming**: 
  - Single mode: Your specified filename
  - Dataset mode: `fused_0000.png`, `fused_0001.png`, ...
  - Folder mode: `fused_<original_filename>`

## What the Script Does

1. **Loads trained model** from checkpoint
2. **Loads input images** (resizes to 256×256, normalizes to [0,1])
3. **Runs FusionMamba** to get initial fusion
4. **Applies RL guidance** using the policy network
5. **Saves fused image** as PNG

## Tips

1. **Batch Processing**: Use `--mode dataset` or `--mode folder` for multiple images
2. **GPU Speed**: Fusing is much faster on GPU (automatic if available)
3. **Memory**: For large batches, reduce batch size in dataset loader
4. **Quality**: Fused images preserve the quality learned during training

## Troubleshooting

### Error: "Checkpoint not found"
- Make sure you've completed training first
- Check the checkpoint path is correct

### Error: "Image not found"
- Verify image paths are correct
- Check image format is supported (PNG, JPG, etc.)

### Error: "CUDA out of memory"
- Use `--device cpu` to run on CPU
- Process images one at a time (single mode)

### Images look wrong
- Ensure images are properly registered (aligned)
- Check that images are grayscale or will be converted

## Next Steps

After generating fused images:
1. **Visual Inspection**: Compare fused images with inputs
2. **Quantitative Evaluation**: Use evaluation metrics (VIF, MS-SSIM, QABF)
3. **Clinical Review**: Have experts review fused images
4. **Integration**: Use fused images in your clinical workflow

---

**Ready to fuse!** Run the script with your trained checkpoint to generate fused images. 🎯


