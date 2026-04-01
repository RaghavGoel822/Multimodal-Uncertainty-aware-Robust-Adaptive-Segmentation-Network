import torch
from torch.utils.data import Dataset
import numpy as np
from monai.transforms import (
    Compose, 
    LoadImaged, 
    EnsureChannelFirstd, 
    NormalizeIntensityd, 
    Orientationd, 
    Spacingd,
    Resized
)
import os
import glob

class RandomModalityDropout(object):
    """
    Randomly drops (zeros out) modalities to simulate missing data.
    """
    def __init__(self, prob=0.5):
        self.prob = prob

    def __call__(self, data):
        # data is a dict {'image': tensor (C, D, H, W), ...}
        # We assume channel 0=T1, 1=T1c, 2=T2, 3=FLAIR
        
        img = data['image']
        num_channels = img.shape[0]
        
        # Availability mask: 1=Present, 0=Missing
        # Always keep at least one modality
        keep_mask = torch.ones(num_channels)
        
        if np.random.rand() < self.prob:
            # Generate random mask
            random_drop = torch.rand(num_channels) > 0.5
            
            # If all would be dropped, force keep one
            if not random_drop.any():
                random_drop[np.random.randint(0, num_channels)] = True
                
            keep_mask = random_drop.float()
            
            # Apply dropout (zero out missing channels)
            # Create broadcasting shape (C, 1, 1, 1)
            mask_reshape = keep_mask.view(-1, 1, 1, 1)
            data['image'] = img * mask_reshape
            
        data['missing_mask'] = keep_mask
        return data

class BraTSDataset(Dataset):
    def __init__(self, root_dir, transform=None, is_synthetic=False):
        """
        Args:
            root_dir (str): Path to BraTS dataset folder.
            transform (callable, optional): transforms.
            is_synthetic (bool): If True, generates data on fly.
        """
        self.root_dir = root_dir
        self.transform = transform
        self.is_synthetic = is_synthetic
        
        if not self.is_synthetic:
            # Expected structure: root_dir/BraTS2021_00001/BraTS2021_00001_t1.nii.gz, etc.
            self.sample_list = self._find_samples(root_dir)

    def _find_samples(self, root):
        # Logic to find all patient folders
        # This is a placeholder for standard BraTS structure
        # We assume standard BraTS file naming convention
        samples = []
        patient_dirs = sorted(glob.glob(os.path.join(root, "*")))
        for p_dir in patient_dirs:
            if not os.path.isdir(p_dir): continue
            pid = os.path.basename(p_dir)
            
            paths = {
                't1': os.path.join(p_dir, f"{pid}_t1.nii.gz"),
                't1ce': os.path.join(p_dir, f"{pid}_t1ce.nii.gz"),
                't2': os.path.join(p_dir, f"{pid}_t2.nii.gz"),
                'flair': os.path.join(p_dir, f"{pid}_flair.nii.gz"),
                'seg': os.path.join(p_dir, f"{pid}_seg.nii.gz")
            }
            # Verify existence
            if all(os.path.exists(p) for p in paths.values()):
                samples.append(paths)
        return samples

    def __len__(self):
        if self.is_synthetic:
            return 100 # Arbitrary epoch size for synthetic
        return len(self.sample_list)

    def __getitem__(self, idx):
        if self.is_synthetic:
             from .synthetic import generate_synthetic_data
             data = generate_synthetic_data(num_samples=1)[0]
             
             # Apply transforms if any
             if self.transform:
                 # Note: Monai transforms expect dicts if using 'd' suffix
                 # Synthetic data is already a dict but tensors. 
                 # Usually we apply torch-based transforms here for synthetic
                 pass 
                 
             return data
        
        # Real Data Loading
        sample_paths = self.sample_list[idx]
        
        # Load logic using Monai (simplified)
        loader = LoadImaged(keys=["t1", "t1ce", "t2", "flair", "seg"])
        data_dict = loader({
            "t1": sample_paths['t1'],
            "t1ce": sample_paths['t1ce'],
            "t2": sample_paths['t2'],
            "flair": sample_paths['flair'],
            "seg": sample_paths['seg']
        })
        
        # Stack channels: (4, H, W, D)
        # Note: This is simplified. Real implementation needs Careful stacking
        # Monai's LoadImage loads individual files. We need to concat.
        
        image = torch.stack([
            torch.from_numpy(data_dict["t1"]),
            torch.from_numpy(data_dict["t1ce"]),
            torch.from_numpy(data_dict["t2"]),
            torch.from_numpy(data_dict["flair"])
        ], dim=0) # (4, H, W, D) assume they are already spatial aligned
        
        label = torch.from_numpy(data_dict["seg"]).unsqueeze(0) # (1, H, W, D)
        
        sample = {'image': image, 'label': label}
        
        if self.transform:
            sample = self.transform(sample)
            
        return sample

def get_train_transforms():
    # Placeholder for Monai Transforms
    return Compose([
        RandomModalityDropout(prob=0.3)
    ])
