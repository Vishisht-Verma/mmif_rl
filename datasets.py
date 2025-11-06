"""
Dataset classes for medical image fusion
"""

import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
from pathlib import Path


class MedicalImagePairDataset(Dataset):
    """
    Dataset for paired medical images (e.g., CT-MRI, PET-MRI)
    
    Expected structure:
    data/
        modality1/
            image1.png
            image2.png
            ...
        modality2/
            image1.png
            image2.png
            ...
    """
    
    def __init__(self, data_dir, modality1_dir='CT', modality2_dir='MRI', 
                 transform=None, img_size=(256, 256)):
        """
        Args:
            data_dir: Root directory containing modality folders
            modality1_dir: Name of first modality folder (e.g., 'CT')
            modality2_dir: Name of second modality folder (e.g., 'MRI')
            transform: Optional transform to apply
            img_size: Target image size (H, W)
        """
        self.data_dir = Path(data_dir)
        self.modality1_dir = self.data_dir / modality1_dir
        self.modality2_dir = self.data_dir / modality2_dir
        self.transform = transform
        self.img_size = img_size
        
        # Get list of image files (assuming same filenames in both folders)
        modality1_files = sorted(list(self.modality1_dir.glob('*.*')))
        modality2_files = sorted(list(self.modality2_dir.glob('*.*')))
        
        # Filter to only include common filenames
        modality1_names = {f.name for f in modality1_files}
        modality2_names = {f.name for f in modality2_files}
        common_names = sorted(list(modality1_names & modality2_names))
        
        # Create pairs
        self.pairs = []
        for name in common_names:
            img1_path = self.modality1_dir / name
            img2_path = self.modality2_dir / name
            if img1_path.exists() and img2_path.exists():
                self.pairs.append((img1_path, img2_path))
        
        if len(self.pairs) == 0:
            raise ValueError(f"No matching image pairs found in {data_dir}")
        
        print(f"Found {len(self.pairs)} image pairs in {data_dir}")
    
    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx):
        img1_path, img2_path = self.pairs[idx]
        
        # Load images
        img1 = self.load_image(img1_path)
        img2 = self.load_image(img2_path)
        
        # Convert to tensor
        img1 = self.to_tensor(img1)
        img2 = self.to_tensor(img2)
        
        # Apply transform if provided
        if self.transform:
            img1 = self.transform(img1)
            img2 = self.transform(img2)
        
        return img1, img2
    
    def load_image(self, path):
        """Load image from file"""
        try:
            img = Image.open(path).convert('L')  # Convert to grayscale
            img = img.resize(self.img_size, Image.BILINEAR)
            return img
        except Exception as e:
            print(f"Error loading {path}: {e}")
            # Return black image as fallback
            return Image.new('L', self.img_size, 0)
    
    def to_tensor(self, img):
        """Convert PIL image to tensor"""
        # Convert to numpy array
        img_array = np.array(img, dtype=np.float32)
        
        # Normalize to [0, 1]
        if img_array.max() > 1.0:
            img_array = img_array / 255.0
        
        # Add channel dimension: (H, W) -> (1, H, W)
        if len(img_array.shape) == 2:
            img_array = np.expand_dims(img_array, axis=0)
        
        # Convert to tensor
        tensor = torch.from_numpy(img_array)
        
        return tensor


class MedicalImagePairDatasetTrainTest(Dataset):
    """
    Dataset for train/test split structure:
    
    data/
        train/
            modality1/
            modality2/
        test/
            modality1/
            modality2/
    """
    
    def __init__(self, data_dir, split='train', modality1_dir='CT', modality2_dir='MRI',
                 transform=None, img_size=(256, 256)):
        """
        Args:
            data_dir: Root directory containing train/test folders
            split: 'train' or 'test'
            modality1_dir: Name of first modality folder
            modality2_dir: Name of second modality folder
            transform: Optional transform
            img_size: Target image size
        """
        self.data_dir = Path(data_dir) / split
        self.modality1_dir = self.data_dir / modality1_dir
        self.modality2_dir = self.data_dir / modality2_dir
        self.transform = transform
        self.img_size = img_size
        
        # Get list of image files
        modality1_files = sorted(list(self.modality1_dir.glob('*.*')))
        modality2_files = sorted(list(self.modality2_dir.glob('*.*')))
        
        # Filter to common filenames
        modality1_names = {f.name for f in modality1_files}
        modality2_names = {f.name for f in modality2_files}
        common_names = sorted(list(modality1_names & modality2_names))
        
        # Create pairs
        self.pairs = []
        for name in common_names:
            img1_path = self.modality1_dir / name
            img2_path = self.modality2_dir / name
            if img1_path.exists() and img2_path.exists():
                self.pairs.append((img1_path, img2_path))
        
        if len(self.pairs) == 0:
            raise ValueError(f"No matching image pairs found in {self.data_dir}")
        
        print(f"Found {len(self.pairs)} image pairs in {split} set")
    
    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx):
        img1_path, img2_path = self.pairs[idx]
        
        # Load images
        img1 = self.load_image(img1_path)
        img2 = self.load_image(img2_path)
        
        # Convert to tensor
        img1 = self.to_tensor(img1)
        img2 = self.to_tensor(img2)
        
        # Apply transform if provided
        if self.transform:
            img1 = self.transform(img1)
            img2 = self.transform(img2)
        
        return img1, img2
    
    def load_image(self, path):
        """Load image from file"""
        try:
            img = Image.open(path).convert('L')
            img = img.resize(self.img_size, Image.BILINEAR)
            return img
        except Exception as e:
            print(f"Error loading {path}: {e}")
            return Image.new('L', self.img_size, 0)
    
    def to_tensor(self, img):
        """Convert PIL image to tensor"""
        img_array = np.array(img, dtype=np.float32)
        
        if img_array.max() > 1.0:
            img_array = img_array / 255.0
        
        if len(img_array.shape) == 2:
            img_array = np.expand_dims(img_array, axis=0)
        
        return torch.from_numpy(img_array)


def create_medical_dataloader(data_dir, dataset_type='simple', split='train',
                              modality1='CT', modality2='MRI',
                              batch_size=2, shuffle=True, img_size=(256, 256),
                              num_workers=0):
    """
    Create dataloader for medical image pairs
    
    Args:
        data_dir: Path to data directory
        dataset_type: 'simple' (CT-MRI/ structure) or 'traintest' (train/test structure)
        split: 'train' or 'test' (for traintest type)
        modality1: Name of first modality folder
        modality2: Name of second modality folder
        batch_size: Batch size
        shuffle: Whether to shuffle
        img_size: Target image size
        num_workers: Number of data loading workers
    """
    if dataset_type == 'simple':
        dataset = MedicalImagePairDataset(
            data_dir=data_dir,
            modality1_dir=modality1,
            modality2_dir=modality2,
            img_size=img_size
        )
    elif dataset_type == 'traintest':
        dataset = MedicalImagePairDatasetTrainTest(
            data_dir=data_dir,
            split=split,
            modality1_dir=modality1,
            modality2_dir=modality2,
            img_size=img_size
        )
    else:
        raise ValueError(f"Unknown dataset_type: {dataset_type}")
    
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    return dataloader


