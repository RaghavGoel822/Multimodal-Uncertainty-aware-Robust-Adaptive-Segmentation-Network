import torch
import numpy as np

def generate_synthetic_data(shape=(4, 128, 128, 128), num_samples=1):
    """
    Generates synthetic MRI-like data and segmentation masks.
    
    Args:
        shape (tuple): (Channels, H, W, D). Default 4 channels for BraTS (T1, T1c, T2, FLAIR).
        num_samples (int): Number of samples to generate.
        
    Returns:
        list of dicts: [{'image': tensor, 'label': tensor, 'missing_mask': tensor}]
    """
    data_list = []
    
    for _ in range(num_samples):
        # 1. Generate random background noise
        image = torch.randn(*shape)
        
        # 2. Add random 'tumour' blobs (higher intensity)
        # Create a meshgrid to place spheres
        d, h, w = shape[1:]
        z, y, x = np.ogrid[:d, :h, :w]
        
        # Random center and radius
        center = (np.random.randint(20, d-20), np.random.randint(20, h-20), np.random.randint(20, w-20))
        radius = np.random.randint(10, 30)
        
        dist_sq = (z - center[0])**2 + (y - center[1])**2 + (x - center[2])**2
        tumour_mask = dist_sq <= radius**2
        tumour_mask_tensor = torch.from_numpy(tumour_mask).float()
        
        # Add tumour signal to image (make it bright)
        image += tumour_mask_tensor * 5.0
        
        # 3. Create Label (3 classes: WT, TC, ET)
        # For simplicity, we make concentric spheres for this dummy data
        label = torch.zeros((3, d, h, w))
        
        # Whole Tumour (WT) - largest
        label[0] = tumour_mask_tensor
        
        # Tumour Core (TC) - medium
        core_mask = dist_sq <= (radius * 0.7)**2
        label[1] = torch.from_numpy(core_mask).float()
        
        # Enhancing Tumour (ET) - smallest
        enhancing_mask = dist_sq <= (radius * 0.4)**2
        label[2] = torch.from_numpy(enhancing_mask).float()
        
        # 4. Modality Availability Vector (Simulate 'present' modalities)
        # For synthetic data, we assume all are present by default, but this key is needed
        missing_mask = torch.ones(4) # 1 = present, 0 = missing
        
        data_list.append({
            'image': image, #(4, D, H, W)
            'label': label, #(3, D, H, W) 
            'missing_mask': missing_mask
        })
        
    return data_list

if __name__ == "__main__":
    # Test generation
    print("Generating 1 sample...")
    data = generate_synthetic_data(shape=(4, 64, 64, 64), num_samples=1)
    img = data[0]['image']
    lbl = data[0]['label']
    print(f"Image Shape: {img.shape}")
    print(f"Label Shape: {lbl.shape}")
    print(f"Max Intensity: {img.max()}")
