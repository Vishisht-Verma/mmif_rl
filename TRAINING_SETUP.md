# Training Setup Complete ✅

## What Was Done

The code has been updated to train on your actual medical image datasets. Here's what was implemented:

### 1. Dataset Loading (`datasets.py`)
- Created `MedicalImagePairDataset` class for simple folder structure
- Created `MedicalImagePairDatasetTrainTest` class for train/test splits
- Automatic image loading, resizing, and normalization
- Supports PNG, JPG, and other PIL formats
- Handles grayscale conversion automatically

### 2. Updated Training Pipeline (`main.py`)
- Automatic dataset detection
- Support for both dataset structures
- Fallback to dummy data if dataset not found
- Command-line arguments for easy configuration

### 3. Quick Training Script (`train_medical.py`)
- Simple script for quick training
- Easy to customize

## Your Dataset

**Detected**: 184 CT-MRI image pairs in `data/CT-MRI/`

The dataset structure:
```
data/
    CT-MRI/
        CT/          (184 images)
        MRI/         (184 images)
```

Images are automatically:
- ✅ Loaded and paired by filename
- ✅ Resized to 256×256
- ✅ Normalized to [0, 1] range
- ✅ Converted to grayscale

## How to Train

### Method 1: Quick Start (Recommended)
```bash
python train_medical.py
```

### Method 2: Using main.py
```bash
python main.py --mode train \
    --data_dir ./data \
    --dataset_type simple \
    --modality1 CT \
    --modality2 MRI \
    --config config.yaml
```

### Method 3: Custom Configuration
Edit `train_medical.py` to customize:
- Batch size
- Number of epochs
- Learning rates
- Dataset path

## Training Details

### No Ground Truth Required
The training uses **unsupervised losses**:
- Intensity loss: Compares fused image to max of inputs
- Texture loss: Compares gradients
- SSIM loss: Compares structural similarity

This means you only need the two input images (CT and MRI), not fused ground truth images.

### Training Process
1. Loads image pairs from your dataset
2. Feeds them through FusionMamba network
3. RL agent learns optimal fusion strategies
4. Saves checkpoints in `./checkpoints/`

### Expected Training Time
- **184 pairs, batch size 2**: ~4-6 hours for 100 epochs (on GPU)
- Checkpoints saved every 10 epochs
- Best model saved based on reward

## Monitoring Training

Training will print:
- Loss values (supervised + RL)
- Reward values
- Value estimates
- Progress per epoch

Example output:
```
Epoch 0, Batch 0: Loss=28.2775, Reward=-0.0076, Value=-0.0935
Epoch 0, Batch 10: Loss=25.1234, Reward=0.0123, Value=0.0456
...
Epoch 0: Avg Loss=24.5678, Avg Reward=0.0234
```

## Output Files

After training, you'll find:
- `checkpoints/best_rl_fusionmamba.pth` - Best model (highest reward)
- `checkpoints/checkpoint_epoch_N.pth` - Periodic checkpoints

## Next Steps

1. **Start Training**: Run `python train_medical.py`
2. **Monitor Progress**: Watch the console output
3. **Evaluate**: Use `python main.py --mode eval --checkpoint ./checkpoints/best_rl_fusionmamba.pth`
4. **Use for Fusion**: Load the trained model to fuse new images

## Troubleshooting

### If training is slow:
- Reduce batch size in config
- Use GPU if available
- Reduce number of epochs for testing

### If out of memory:
- Reduce batch size to 1
- Use smaller images (modify img_size)
- Enable gradient checkpointing

### If dataset not found:
- Check data folder structure
- Verify image filenames match in both folders
- Check file permissions

## Support for Other Modalities

The code works with any paired modalities:
- **PET-MRI**: `--modality1 PET --modality2 MRI`
- **SPECT-MRI**: `--modality1 SPECT --modality2 MRI`
- Any other paired medical images

Just ensure your data follows the same folder structure!

---

**Ready to train!** 🚀

Run `python train_medical.py` to start training on your 184 CT-MRI image pairs.


