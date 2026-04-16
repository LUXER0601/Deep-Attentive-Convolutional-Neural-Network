"""
augmentation.py - Transformations for 3D anisotropic data
=========================================================
Transformations adapted for fetal MRI data with high anisotropy:
- XY resolution: ~1.4mm (high)
- Z resolution: ~8mm (low)

IMPORTANT: We avoid transformations that mix XY axes with Z
because the resolution difference would cause artifacts.

Author: Max (TAF Health Engineering)
"""

import numpy as np


class Compose:
    """
    Composes several transformations with global probability.
    
    Args:
        transforms: List of transformations
        p: Probability of applying the complete pipeline
    """
    def __init__(self, transforms, p=0.5):
        self.transforms = transforms
        self.p = p

    def __call__(self, **data):
        if np.random.random() < self.p:
            for t in self.transforms:
                data = t(**data)
        return data


class Flip:
    """
    Flips the volume along the specified axis (0->x, 1->y, 2->z).
    
    If the input has shape (C,H,W,D) (channels first), we apply the flip
    on the spatial axes (1,2,3) to not alter the channel axis.
    
    Args:
        axis: Spatial axis for flip (0, 1 or 2)
        p: Probability of applying the flip
    """
    def __init__(self, axis, p=0.5):
        self.axis = axis
        self.p = p

    def __call__(self, **data):
        if np.random.random() > self.p:
            return data
            
        for k in data:
            arr = data[k]
            if isinstance(arr, np.ndarray):
                # Si tiene canales (ndim==4), ajustar eje
                if arr.ndim == 4:
                    axis = self.axis + 1
                else:
                    axis = self.axis
                data[k] = np.flip(arr, axis=axis).copy()
        return data


class RandomRotate90:
    """
    Randomly rotates 90 degrees in the specified plane.
    
    axes like (0,1), (0,2), (1,2) refer to spatial axes (x,y,z).
    If the array is channels-first (C,H,W,D) we adjust the indices +1.
    
    NOTE for anisotropic data: Only use (0,1) to rotate in XY plane.
    Avoid (0,2) and (1,2) because they would mix high resolution with low.
    
    Args:
        axes: Tuple of axes for the rotation plane
        p: Probability of applying the rotation
    """
    def __init__(self, axes, p=0.5):
        self.axes = axes
        self.p = p

    def __call__(self, **data):
        if np.random.random() > self.p:
            return data
            
        k = np.random.randint(0, 4)  # 0, 90, 180 o 270 grados
        
        for key in data:
            arr = data[key]
            if isinstance(arr, np.ndarray):
                if arr.ndim == 4:
                    # Ajustar ejes para arrays channels-first
                    ax0, ax1 = self.axes
                    ax = (ax0 + 1, ax1 + 1)
                else:
                    ax = self.axes
                data[key] = np.rot90(arr, k=k, axes=ax).copy()
        return data


class GaussianNoise:
    """
    Adds Gaussian noise to the image.
    
    Args:
        mean: Mean of the noise
        std: Standard deviation of the noise
        p: Probability of applying
    """
    def __init__(self, mean=0, std=0.1, p=0.3):
        self.mean = mean
        self.std = std
        self.p = p
    
    def __call__(self, **data):
        if np.random.random() > self.p:
            return data
        
        # Solo aplicar a imagen, no a máscara
        if 'image' in data:
            noise = np.random.normal(self.mean, self.std, data['image'].shape)
            data['image'] = data['image'] + noise.astype(np.float32)
        
        return data


class RandomBrightness:
    """
    Adjusts random brightness of the image.
    
    Args:
        limit: Adjustment range (-limit, +limit)
        p: Probability of applying
    """
    def __init__(self, limit=0.2, p=0.3):
        self.limit = limit
        self.p = p
    
    def __call__(self, **data):
        if np.random.random() > self.p:
            return data
        
        if 'image' in data:
            factor = 1.0 + np.random.uniform(-self.limit, self.limit)
            data['image'] = data['image'] * factor
        
        return data


class RandomContrast:
    """
    Adjusts random contrast of the image.
    
    Args:
        limit: Adjustment range (1-limit, 1+limit)
        p: Probability of applying
    """
    def __init__(self, limit=0.2, p=0.3):
        self.limit = limit
        self.p = p
    
    def __call__(self, **data):
        if np.random.random() > self.p:
            return data
        
        if 'image' in data:
            img = data['image']
            mean = img.mean()
            factor = 1.0 + np.random.uniform(-self.limit, self.limit)
            data['image'] = (img - mean) * factor + mean
        
        return data


class GaussianBlur:
    """
    Applies Gaussian blur.
    
    Args:
        sigma_range: Range of sigma (min, max)
        p: Probability of applying
    """
    def __init__(self, sigma_range=(0.5, 1.5), p=0.2):
        self.sigma_range = sigma_range
        self.p = p
    
    def __call__(self, **data):
        if np.random.random() > self.p:
            return data
        
        if 'image' in data:
            from scipy.ndimage import gaussian_filter
            sigma = np.random.uniform(*self.sigma_range)
            data['image'] = gaussian_filter(data['image'], sigma=sigma)
        
        return data


def get_training_augmentation(anisotropic=True):
    """
    Returns augmentation pipeline for training.
    
    Args:
        anisotropic: If True, avoids transformations that mix Z with XY
    
    Returns:
        Compose: Augmentation pipeline
    """
    transforms = [
        # Safe flips
        Flip(axis=0, p=0.5),  # Flip X
        Flip(axis=1, p=0.5),  # Flip Y
    ]
    
    if anisotropic:
        # Only rotation in XY plane (do not mix with Z)
        transforms.append(RandomRotate90(axes=(0, 1), p=0.5))
    else:
        # Rotations in all planes
        transforms.extend([
            RandomRotate90(axes=(0, 1), p=0.3),
            RandomRotate90(axes=(0, 2), p=0.3),
            RandomRotate90(axes=(1, 2), p=0.3),
        ])
    
    # Intensity transformations
    transforms.extend([
        GaussianNoise(std=0.05, p=0.2),
        RandomBrightness(limit=0.15, p=0.2),
        RandomContrast(limit=0.15, p=0.2),
    ])
    
    return Compose(transforms, p=0.8)


def get_validation_augmentation():
    """
    Returns empty pipeline for validation (no augmentation).
    """
    return Compose([], p=0.0)


if __name__ == '__main__':
    # Testing augmentations
    print("Testing augmentation pipeline...")
    
    # Create test data
    img = np.random.randn(64, 64, 24).astype(np.float32)
    mask = np.random.randint(0, 5, (64, 64, 24)).astype(np.int64)
    
    print(f"Input shape: img={img.shape}, mask={mask.shape}")
    
    # Test pipeline
    aug = get_training_augmentation(anisotropic=True)
    
    for i in range(5):
        data = aug(image=img.copy(), mask=mask.copy())
        print(f"  Iter {i+1}: img={data['image'].shape}, mask={data['mask'].shape}")
    
    print("Augmentation test passed!")
