from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Orientationd,
    Spacingd,
    NormalizeIntensityd,
    Resized,
    RandFlipd,
    RandRotate90d,
    EnsureTyped
)
import numpy as np

def get_base_transforms(keys=["image", "label"]):
    """
    Basic transforms: Load -> ChannelFirst -> Orientation -> Spacing
    """
    return Compose([
        # LoadImaged(keys=keys), # Loader handles loading now manually or via MONAI
        EnsureChannelFirstd(keys=keys),
        Orientationd(keys=keys, axcodes="RAS"),
        Spacingd(keys=keys, pixdim=(1.0, 1.0, 1.0), mode=("bilinear", "nearest")),
        NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
        EnsureTyped(keys=keys)
    ])

def get_train_transforms(keys=["image", "label"]):
    """
    Training transforms including Augmentation
    """
    base = get_base_transforms(keys)
    augmentations = Compose([
        RandFlipd(keys=keys, prob=0.5, spatial_axis=0),
        RandFlipd(keys=keys, prob=0.5, spatial_axis=1),
        RandRotate90d(keys=keys, prob=0.5, max_k=3),
        # Add more elastic deformations if needed
    ])
    return Compose([base, augmentations])

def get_val_transforms(keys=["image", "label"]):
    """
    Validation transforms (No augmentation)
    """
    return get_base_transforms(keys)
