# Using Your Medical Image Dataset

## Dataset Structure

The code supports two dataset structures:

### Structure 1: Simple (CT-MRI/)
```
data/
    CT-MRI/
        CT/
            image1.png
            image2.png
            ...
        MRI/
            image1.png
            image2.png
            ...
```

### Structure 2: Train/Test Split (MyDatasets/)
```
data/
    MyDatasets/
        CT-MRI/
            train/
                CT/
                    image1.png
                    ...
                MRI/
                    image1.png
                    ...
            test/
                CT/
                    image1.png
                    ...
                MRI/
                    image1.png
                    ...
```

## Training on Your Dataset

### Option 1: Using main.py

```bash
# For simple structure (CT-MRI/)
python main.py --mode train \
    --data_dir ./data \
    --dataset_type simple \
    --modality1 CT \
    --modality2 MRI \
    --config config.yaml

# For train/test structure
python main.py --mode train \
    --data_dir ./data \
    --dataset_type traintest \
    --modality1 CT \
    --modality2 MRI \
    --config config.yaml
```

### Option 2: Using train_medical.py

```bash
# Edit train_medical.py to set your parameters, then:
python train_medical.py
```

### Option 3: Using Python directly

```python
from datasets import create_medical_dataloader
from fusionmamba import FusionMamba
from rl_fusion import PolicyNetwork
from rl_fusion.train_pipeline import train_rl_fusionmamba

# Create dataloader
train_loader = create_medical_dataloader(
    data_dir='./data/CT-MRI',
    dataset_type='simple',
    modality1='CT',
    modality2='MRI',
    batch_size=2,
    shuffle=True,
    img_size=(256, 256)
)

# Create models and train
fusionmamba = FusionMamba().to('cuda')
policy_net = PolicyNetwork().to('cuda')

train_rl_fusionmamba(
    fusionmamba=fusionmamba,
    policy_net=policy_net,
    train_loader=train_loader,
    num_epochs=100,
    device='cuda'
)
```

## Supported Modalities

The code works with any paired medical images:
- **CT-MRI**: Computed Tomography + Magnetic Resonance Imaging
- **PET-MRI**: Positron Emission Tomography + MRI
- **SPECT-MRI**: Single-Photon Emission CT + MRI
- Any other paired modalities

## Image Requirements

- **Format**: PNG, JPG, or other PIL-supported formats
- **Type**: Grayscale images (will be converted automatically)
- **Size**: Any size (will be resized to 256×256 automatically)
- **Naming**: Images with the same filename in both folders will be paired
- **Registration**: Images should be registered (aligned) before fusion

## Important Notes

1. **No Ground Truth Required**: The training doesn't need fused ground truth images. It uses unsupervised losses based on the input images.

2. **Image Pairing**: Images are paired by filename. Make sure corresponding images have the same filename in both modality folders.

3. **Automatic Resizing**: All images are automatically resized to 256×256. If you need different sizes, modify the `img_size` parameter.

4. **Normalization**: Images are automatically normalized to [0, 1] range.

## Example: Training on CT-MRI Dataset

```bash
# Your data is in data/CT-MRI/ with CT/ and MRI/ folders
python main.py --mode train \
    --data_dir ./data \
    --dataset_type simple \
    --modality1 CT \
    --modality2 MRI \
    --config config.yaml
```

## Example: Training on PET-MRI Dataset

```bash
# Your data is in data/MyDatasets/PET-MRI/ with train/test splits
python main.py --mode train \
    --data_dir ./data \
    --dataset_type traintest \
    --modality1 PET \
    --modality2 MRI \
    --config config.yaml
```

## Troubleshooting

### Issue: "No matching image pairs found"
- **Solution**: Check that both modality folders have images with matching filenames

### Issue: "Error loading image"
- **Solution**: Check image format is supported (PNG, JPG, etc.)

### Issue: Images look wrong after loading
- **Solution**: Check image normalization - the code expects grayscale images

### Issue: Out of memory
- **Solution**: Reduce batch size in config.yaml or use smaller images

## Custom Dataset

To use a custom dataset structure, modify `datasets.py` or create your own dataset class following the PyTorch Dataset interface.


