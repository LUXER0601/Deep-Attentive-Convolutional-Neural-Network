"""
DataOp.py - OPTIMIZED version for anisotropic fetal MRI data
============================================================
MAIN CHANGES vs original version:
1. Anisotropic patch: support for patch_size tuple (H, W, D)
2. Smart sampling: avoids extracting patches outside volume in Z
3. Maintains: K-Fold, augmentation, foreground-aware sampling
4. Normalization per individual volume

Author: Max (TAF Health Engineering)
"""

import os
import numpy as np
import nibabel as nib
from torch.utils.data import Dataset
from sklearn.model_selection import KFold
from augmentation import Compose, Flip, RandomRotate90


# ===================== AUGMENTATION CONFIGURATION =====================
def get_augmentation_pipeline():
    """
    Augmentation pipeline adapted for anisotropic data.
    
    IMPORTANT: For anisotropic data, we avoid rotations that mix
    the Z axis (low resolution) with XY axes (high resolution).
    """
    return Compose([
        # Flips - safe for anisotropic data
        Flip(axis=0),  # Flip in X
        Flip(axis=1),  # Flip in Y
        # We do not flip in Z because fetal anatomy has preferred orientation
        
        # Rotations only in XY plane (do not mix with Z)
        RandomRotate90(axes=(0, 1)),  # Rotate in XY plane
        # We do not rotate in XZ or YZ planes due to anisotropy
    ], p=0.5)


class APR_Dataset(Dataset):
    """
    Dataset for fetal APR (Abdomen-Pelvis-Renal) data.
    
    Features:
    - Support for K-Fold Cross Validation
    - Extraction of anisotropic patches
    - Augmentation with flips and rotations
    - Foreground-aware sampling (prioritizes rare classes)
    """
    
    def __init__(self, data_dir, fold=0, num_folds=4, mode='train', 
                 patch_size=(64, 64, 24), num_patches=32, seed=42):
        """
        Args:
            data_dir: Directory with data (e.g.: Data/APR/)
            fold: Current fold index (0 to num_folds-1)
            num_folds: Total number of folds
            mode: 'train' or 'val'
            patch_size: Patch size (H, W, D) - TUPLE for anisotropic
            num_patches: Number of patches to extract per volume
            seed: Seed for reproducibility
        """
        self.data_dir = data_dir
        self.mode = mode
        self.num_patches = num_patches
        self.seed = seed
        
        # Convertir patch_size a tupla si es int
        if isinstance(patch_size, int):
            self.patch_size = (patch_size, patch_size, patch_size)
        else:
            self.patch_size = tuple(patch_size)
        
        # Find all cases (supports both formats)
        # Format 1: subfolders per case
        # Format 2: files XX-T2SPIR-src.nii.gz and XX-T2SPIR-mask.nii.gz
        subdirs = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
        
        if len(subdirs) > 0:
            # Subfolder format
            self.case_dirs = sorted(subdirs)
            self.flat_format = False
        else:
            # Flat file format (XX-T2SPIR-src.nii.gz)
            src_files = [f for f in os.listdir(data_dir) if 'src' in f and f.endswith('.nii.gz')]
            self.case_dirs = sorted(set([f.split('-')[0] for f in src_files]))
            self.flat_format = True
        
        if len(self.case_dirs) == 0:
            raise ValueError(f"No cases found in {data_dir}")
        
        # K-Fold split
        kf = KFold(n_splits=num_folds, shuffle=True, random_state=seed)
        splits = list(kf.split(self.case_dirs))
        train_idx, val_idx = splits[fold]
        
        if mode == 'train':
            self.cases = [self.case_dirs[i] for i in train_idx]
        else:
            self.cases = [self.case_dirs[i] for i in val_idx]
        
        print(f"[{mode.upper()}] Fold {fold}: {len(self.cases)} cases")
        print(f"  Cases: {self.cases}")
        print(f"  Patch size: {self.patch_size}")
        
        # Load all volumes in memory
        self.volumes = []
        self.segmentations = []
        self._load_all_data()
        
        # Augmentation only for training
        self.augment = get_augmentation_pipeline() if mode == 'train' else None
        
        # Generate initial patches
        self.patches = []
        self._generate_patches()
    
    def _load_all_data(self):
        """Loads all volumes and segmentations in memory."""
        for case in self.cases:
            if self.flat_format:
                # Flat format: XX-T2SPIR-src.nii.gz, XX-T2SPIR-mask.nii.gz
                img_file = os.path.join(self.data_dir, f'{case}-T2SPIR-src.nii.gz')
                seg_file = os.path.join(self.data_dir, f'{case}-T2SPIR-mask.nii.gz')
                
                if not os.path.exists(img_file):
                    # Try other patterns
                    for f in os.listdir(self.data_dir):
                        if f.startswith(case) and 'src' in f:
                            img_file = os.path.join(self.data_dir, f)
                        elif f.startswith(case) and 'mask' in f:
                            seg_file = os.path.join(self.data_dir, f)
            else:
                # Subfolder format
                case_path = os.path.join(self.data_dir, case)
                img_file = None
                seg_file = None
                
                for f in os.listdir(case_path):
                    if f.endswith('.nii.gz') or f.endswith('.nii'):
                        if 'seg' in f.lower() or 'label' in f.lower() or 'mask' in f.lower():
                            seg_file = os.path.join(case_path, f)
                        else:
                            img_file = os.path.join(case_path, f)
            
            if not os.path.exists(img_file) or not os.path.exists(seg_file):
                raise FileNotFoundError(f"No files found for case {case}")
            
            # Load NIfTI
            img = nib.load(img_file).get_fdata().astype(np.float32)
            seg = nib.load(seg_file).get_fdata().astype(np.int64)
            
            # Z-score normalization per volume
            img = self._normalize(img)
            
            self.volumes.append(img)
            self.segmentations.append(seg)
            
            print(f"  Cargado {case}: shape={img.shape}, "
                  f"clases únicas={np.unique(seg)}")
    
    def _normalize(self, volume):
        """Z-score normalization with clipping."""
        # Calculate statistics only in non-zero region
        mask = volume > 0
        if mask.sum() > 0:
            mean = volume[mask].mean()
            std = volume[mask].std()
            if std > 0:
                volume = (volume - mean) / std
        
        # Clip to avoid extreme values
        volume = np.clip(volume, -3, 3)
        return volume
    
    def _generate_patches(self):
        """
        Generates patches with foreground-aware sampling.
        
        Strategy:
        - 70% of patches centered on rare classes (Vessel=2, R-Kidney=4)
        - 30% of patches random (for context)
        """
        self.patches = []
        np.random.seed(self.seed if self.mode == 'val' else None)
        
        ph, pw, pd = self.patch_size
        
        for vol_idx, (vol, seg) in enumerate(zip(self.volumes, self.segmentations)):
            vol_shape = vol.shape
            
            # Calculate valid limits for patch extraction
            # IMPORTANT: Do not extract patches that exceed the volume
            max_h = max(0, vol_shape[0] - ph)
            max_w = max(0, vol_shape[1] - pw)
            max_d = max(0, vol_shape[2] - pd)
            
            if max_h == 0 or max_w == 0 or max_d == 0:
                print(f"  WARNING: Volume {vol_idx} too small for patch {self.patch_size}")
                print(f"    Vol shape: {vol_shape}, Patch: {self.patch_size}")
                # Adjust to allow at least one patch
                max_h = max(1, max_h)
                max_w = max(1, max_w)
                max_d = max(1, max_d)
            
            # Find voxels of rare classes
            rare_classes = [2, 4]  # Vessel, R-Kidney
            rare_coords = []
            for c in rare_classes:
                coords = np.argwhere(seg == c)
                if len(coords) > 0:
                    rare_coords.append(coords)
            
            if len(rare_coords) > 0:
                rare_coords = np.vstack(rare_coords)
            else:
                rare_coords = None
            
            # Generate patches
            n_rare = int(0.7 * self.num_patches)
            n_random = self.num_patches - n_rare
            
            # Patches centered on rare foreground
            if rare_coords is not None and len(rare_coords) > 0:
                for _ in range(n_rare):
                    # Select random point from rare class
                    idx = np.random.randint(len(rare_coords))
                    center = rare_coords[idx]
                    
                    # Calculate patch origin centered on this point
                    h = np.clip(center[0] - ph // 2, 0, max_h)
                    w = np.clip(center[1] - pw // 2, 0, max_w)
                    d = np.clip(center[2] - pd // 2, 0, max_d)
                    
                    self.patches.append((vol_idx, int(h), int(w), int(d)))
            else:
                # If no rare classes, all random
                n_random = self.num_patches
            
            # Random patches
            for _ in range(n_random):
                h = np.random.randint(0, max_h + 1)
                w = np.random.randint(0, max_w + 1)
                d = np.random.randint(0, max_d + 1)
                self.patches.append((vol_idx, h, w, d))
        
        print(f"  Total patches generados: {len(self.patches)}")
    
    def __len__(self):
        return len(self.patches)
    
    def __getitem__(self, idx):
        vol_idx, h, w, d = self.patches[idx]
        ph, pw, pd = self.patch_size
        
        vol = self.volumes[vol_idx]
        seg = self.segmentations[vol_idx]
        
        # Extract patch
        img_patch = vol[h:h+ph, w:w+pw, d:d+pd].copy()
        seg_patch = seg[h:h+ph, w:w+pw, d:d+pd].copy()
        
        # If patch is smaller than expected size, pad
        if img_patch.shape != (ph, pw, pd):
            img_padded = np.zeros((ph, pw, pd), dtype=np.float32)
            seg_padded = np.zeros((ph, pw, pd), dtype=np.int64)
            
            sh = img_patch.shape
            img_padded[:sh[0], :sh[1], :sh[2]] = img_patch
            seg_padded[:sh[0], :sh[1], :sh[2]] = seg_patch
            
            img_patch = img_padded
            seg_patch = seg_padded
        
        # Augmentation
        if self.augment is not None:
            data = self.augment(image=img_patch, mask=seg_patch)
            img_patch = data['image']
            seg_patch = data['mask']
        
        # Add channel dimension: (H,W,D) -> (1,H,W,D)
        img_patch = img_patch[np.newaxis, ...]
        
        return {
            'img': img_patch.astype(np.float32),
            'seg': seg_patch.astype(np.int64),
            'vol_idx': vol_idx,
            'coords': (h, w, d)
        }
    
    def reshuffle(self):
        """Regenerates patches (call between epochs for variability)."""
        if self.mode == 'train':
            self._generate_patches()


# ===================== AUXILIARY FUNCTIONS =====================
def get_data_info(data_dir):
    """
    Gets information about available data.
    
    Returns:
        dict with information for each case
    """
    info = {}
    cases = sorted([d for d in os.listdir(data_dir) 
                    if os.path.isdir(os.path.join(data_dir, d))])
    
    for case in cases:
        case_path = os.path.join(data_dir, case)
        files = os.listdir(case_path)
        
        for f in files:
            if f.endswith('.nii.gz') or f.endswith('.nii'):
                full_path = os.path.join(case_path, f)
                nii = nib.load(full_path)
                
                info[case] = {
                    'shape': nii.shape,
                    'voxel_size': nii.header.get_zooms(),
                    'files': files
                }
                break
    
    return info


if __name__ == '__main__':
    # Dataset test
    data_dir = '../Data/APR'
    
    print("Data information:")
    info = get_data_info(data_dir)
    for case, data in info.items():
        print(f"  {case}: shape={data['shape']}, voxel={data['voxel_size']}")
    
    print("\nCreating test dataset...")
    dataset = APR_Dataset(
        data_dir,
        fold=0,
        num_folds=4,
        mode='train',
        patch_size=(64, 64, 24),
        num_patches=8
    )
    
    print(f"\nDataset length: {len(dataset)}")
    
    # Test a batch
    sample = dataset[0]
    print(f"Sample img shape: {sample['img'].shape}")
    print(f"Sample seg shape: {sample['seg'].shape}")
    print(f"Sample seg unique: {np.unique(sample['seg'])}")
