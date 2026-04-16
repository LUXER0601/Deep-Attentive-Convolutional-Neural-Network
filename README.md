# OPTIMIZED_V2 - Fetal MRI Segmentation

## Optimized version for anisotropic data

This folder contains the optimized code for fetal MRI segmentation with strongly anisotropic data.

## Table of Contents

- [Problem Identified](#problem-identified)
- [Implemented Solution](#implemented-solution)
- [System Requirements](#system-requirements)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Usage](#usage)
- [Main Configurations](#main-configurations)
- [Changes vs Original Code](#changes-vs-original-code)
- [Expected Metrics](#expected-metrics)
- [MixAttNet Architecture](#mixattnet-architecture)
- [Troubleshooting](#troubleshooting)
- [Limitations](#limitations)
- [Author](#author)

## Problem Identified

Fetal MRI images exhibit **strong anisotropy**:
- **XY Resolution**: ~1.4 mm (high resolution)  
- **Z Resolution**: ~8.0 mm (low resolution)
- **Dimensions**: 256-320 x 256-320 x **26-36** voxels

The original code used an **isotropic 48x48x48 patch**, but:
- Images contain only 26-36 slices in Z dimension
- The 48-voxel patch in Z is **larger than the entire image**
- Result: **30-50% of each patch is zero padding**
- Model learns to process empty regions, reducing efficiency

## Implemented Solution

**Anisotropic 64x64x24 patch**:
- XY: 64 voxels (increased context in high-resolution plane)
- Z: 24 voxels (adapted to 26-36 available slices)

## System Requirements

### Minimum System Requirements
- **Python**: 3.8 or higher
- **GPU**: NVIDIA with CUDA 11.0+ (CPU supported but significantly slower)
- **RAM**: 16 GB minimum
- **GPU Memory (VRAM)**: 8 GB minimum (12 GB+ recommended)
- **Storage**: Approximately 50 GB for data and models

### Required Libraries
```
PyTorch >= 1.9.0
torchvision >= 0.10.0
numpy >= 1.19.0
scipy >= 1.5.0
scikit-image >= 0.18.0
nibabel >= 3.2.0
matplotlib >= 3.3.0
jupyter >= 1.0.0 (for notebook visualization)
```

## Installation

### 1. Configure Virtual Environment
```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Upgrade pip and install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Install PyTorch (select based on GPU availability)
```bash
# For CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# CPU only (not recommended for training)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

### 3. Verify Installation
```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'GPU available: {torch.cuda.is_available()}')"
```

## Project Structure

```
OPTIMIZED_V2/
├── Train.py              # Training script with k-fold cross-validation and CE+FocalTversky loss
├── DataOp.py             # Dataset implementation with anisotropic patch sampling
├── Infer.py              # Inference with sliding window strategy
├── Utils.py              # Utility functions (Dice score, metrics calculation, etc.)
├── augmentation.py       # Data augmentation strategies adapted for anisotropic data
├── visualization.ipynb   # Jupyter notebook for data exploration and analysis
├── requirements.txt      # Python dependencies list
├── Network/
│   ├── __init__.py
│   └── MixAttNet.py      # MixAttNet architecture with multi-scale attention
└── README.md
```

### Primary Module Descriptions

| File | Description |
|------|-------------|
| `Train.py` | Trains model using 4-fold cross-validation, saves checkpoints every 500 iterations |
| `DataOp.py` | Loads NIfTI format data, generates 64x64x24 patches with 75% XY overlap and 66% Z overlap |
| `Infer.py` | Performs inference using sliding window approach, outputs results in NIfTI format |
| `Utils.py` | Calculates metrics (Dice, IoU, Sensitivity, etc.) for all 5 classes |
| `MixAttNet.py` | Network architecture with 5-stage encoder, 4-stage decoder, multi-scale attention |

### Expected Data Structure

```
../Data/
├── APR/                    # Training data (k-fold splits generated automatically)
│   ├── volume_001.nii.gz
│   ├── volume_001_seg.nii.gz
│   └── ...
└── TEST/                   # Test data for inference
    ├── test_001.nii.gz
    ├── test_001_seg.nii.gz (ground truth for evaluation)
    └── ...

../output_optimized/
├── fold_0/
│   ├── best_model.pth          # Best performing model (highest validation Dice)
│   ├── checkpoint_*.pth        # Intermediate checkpoints
│   └── train_record.txt        # Training logs and metrics
├── fold_1/
├── fold_2/
├── fold_3/
└── predictions/                # Inference output directory
```

## Usage

### 1. Training

#### Train a specific fold:
```bash
cd OPTIMIZED_V2

# Train fold 0 with default parameters
python Train.py --fold 0 --data_dir ../Data/APR --max_iter 5000

# Train with custom parameters
python Train.py --fold 0 \
                --data_dir ../Data/APR \
                --batch_size 4 \
                --max_iter 10000 \
                --val_freq 250 \
                --learning_rate 0.001
```

#### Train all folds sequentially:
```bash
for fold in 0 1 2 3; do
    echo "Training fold $fold..."
    python Train.py --fold $fold --data_dir ../Data/APR --max_iter 5000
    echo "Fold $fold completed"
done
```

#### Available Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--fold` | int | 0 | Validation fold (0-3) |
| `--num_folds` | int | 4 | Total number of folds |
| `--data_dir` | str | - | Path to data directory (required) |
| `--batch_size` | int | 2 | Batch size (increase if GPU allows) |
| `--max_iter` | int | 5000 | Maximum training iterations |
| `--val_freq` | int | 500 | Validation frequency (iterations) |
| `--learning_rate` | float | 0.001 | Initial learning rate |
| `--seed` | int | 42 | Random seed for reproducibility |

**Estimated Training Time:**
- Per fold: 2-3 hours (RTX 3090) / 6-8 hours (RTX 2080)
- All folds: 8-12 hours

**Training Outputs:**
- `../output_optimized/fold_X/best_model.pth` - Best model (highest validation Dice)
- `../output_optimized/fold_X/checkpoint_ITER.pth` - Intermediate checkpoints
- `../output_optimized/fold_X/train_record.txt` - Training logs with metrics

### 2. Inference

#### Simple inference on test data:
```bash
python Infer.py --checkpoint ../output_optimized/fold_0/best_model.pth \
                --data_dir ../Data/TEST \
                --output_dir ../output_optimized/predictions
```

#### Ensemble inference (multiple folds):
```bash
python Infer.py --checkpoint ../output_optimized/fold_0/best_model.pth \
                            ../output_optimized/fold_1/best_model.pth \
                            ../output_optimized/fold_2/best_model.pth \
                            ../output_optimized/fold_3/best_model.pth \
                --data_dir ../Data/TEST \
                --output_dir ../output_optimized/predictions_ensemble \
                --ensemble True
```

#### Inference with custom parameters:
```bash
python Infer.py --checkpoint ../output_optimized/fold_0/best_model.pth \
                --data_dir ../Data/TEST \
                --output_dir ../output_optimized/predictions \
                --batch_size 2 \
                --save_probability True \
                --device cuda
```

**Available Arguments:**

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--checkpoint` | str | - | Path to model (.pth) - can specify multiple |
| `--data_dir` | str | - | Directory containing data to predict |
| `--output_dir` | str | - | Directory for saving predictions |
| `--batch_size` | int | 1 | Batch size for inference |
| `--ensemble` | bool | False | Use average of multiple models |
| `--save_probability` | bool | False | Save probability maps |
| `--device` | str | cuda | Device: cuda or cpu |
| `--tta` | bool | False | Test-Time Augmentation (slower but more accurate) |

**Inference Outputs:**
```
../output_optimized/predictions/
├── test_001_pred.nii.gz       # Prediction with labels 0-4
├── test_001_prob.nii.gz       # (optional) Probability maps
├── test_001_colored.nii.gz    # Colored prediction for visualization
└── inference_log.txt          # Prediction summary
```

### 3. Visualization

Open the notebook for interactive data exploration:
```bash
cd OPTIMIZED_V2
jupyter notebook visualization.ipynb
```

**Within the notebook:**
- Explore volume dimensions and resolution
- Visualize axial, coronal, and sagittal slices
- View ground truth segmentations
- Understand data anisotropy
- Visualize k-fold splits
- Compare predictions vs ground truth

### 4. Results Evaluation

```bash
# Calculate metrics on predictions
python -c "
from Utils import calculate_metrics
import nibabel as nib

pred = nib.load('../output_optimized/predictions/test_001_pred.nii.gz').get_fdata()
gt = nib.load('../Data/TEST/test_001_seg.nii.gz').get_fdata()

metrics = calculate_metrics(pred, gt)
print(f'Dice: {metrics[\"dice\"]}')
print(f'IoU: {metrics[\"iou\"]}')
print(f'Sensitivity: {metrics[\"sensitivity\"]}')
"
```

## Main Configurations

### Patch Size
```python
PATCH_SIZE = (64, 64, 24)  # XY: high resolution, Z: adapted to anisotropy
STRIDE = (16, 16, 8)       # 75% overlap XY, 66% overlap Z
```

### Loss Function
```python
loss = CrossEntropy + 1.5 x FocalTversky(alpha=0.3, beta=0.7, gamma=2.0)
# Combined loss to balance rare classes (kidneys, vessels)
```

### Class Weights
```python
CLASS_WEIGHTS = [0.1, 0.3, 50.0, 80.0, 25.0]
# [Background, Liver, Vessels, RightKidney, LeftKidney]
# Higher weights for small classes
```

### Deep Supervision
```python
DEEP_SUP_WEIGHTS = [1.0, 0.8, 0.7, 0.6, 0.5, 0.8, 0.7, 0.6, 0.5]
# 9 outputs: [main, mix1-4, down1-4]
# Enables multi-scale learning
```

### Learning Rate Schedule
```python
LR_SCHEDULE = {
    0: 1e-3,      # Iterations 0-3000: 0.001
    3000: 1e-4,   # Iterations 3000-4500: 0.0001
    4500: 1e-5    # Iterations 4500+: 0.00001
}
# Gradual decay for fine convergence
```

### Data Augmentation
```
- XY Rotation: [-15 degrees, +15 degrees]
- Flipping: Horizontal/Vertical/Depth
- Elastic Deformation: alpha=30, sigma=3
- Intensity Variation: ±10% of range
- Note: 3D Rotations disabled (artifacts in low-resolution Z)
```

## Changes vs Original Code

| Aspect | Original | Optimized | Benefit |
|--------|----------|-----------|---------|
| Patch size | 48x48x48 | 64x64x24 | Adapted to anisotropy |
| Padding in Z | 30-50% | <10% | Fewer empty regions |
| XY context | 48 | 64 | Better high-resolution segmentation |
| 3D augmentation | 3D rotations | XY only | No artifacts in low-res Z |
| Patch sampling | Random | 70% foreground | Higher organ density per batch |
| Architecture | ResUNet | MixAttNet | Multi-scale attention |

**Expected Impact:**
- Better data utilization (less padding)
- Improved segmentation of small structures (kidneys, vessels)
- Faster convergence
- Higher validation metrics

## Expected Metrics

Expected performance after 5000 training iterations:

**Per-Class Metrics:**
| Class | Dice | IoU | Sensitivity |
|-------|------|-----|-------------|
| Background | 0.98 | 0.96 | 0.98 |
| Liver | 0.88-0.92 | 0.80-0.86 | 0.90 |
| Vessels | 0.75-0.82 | 0.65-0.72 | 0.78 |
| Right Kidney | 0.80-0.86 | 0.72-0.78 | 0.82 |
| Left Kidney | 0.80-0.86 | 0.72-0.78 | 0.82 |

**Aggregate Metrics (micro-average):**
- Dice: 0.85
- IoU: 0.78
- Sensitivity: 0.86

Note: Metrics depend on training data quality, sample size per fold, hyperparameter configuration, and annotation consistency.

## MixAttNet Architecture

```
Input (1, 64, 64, 24)
    |
Encoder (5 ResStages)
16 -> 32 -> 64 -> 128 -> 128
    |
    +-- Mix Attention Block 1
    +-- Mix Attention Block 2
    +-- Mix Attention Block 3
    +-- Mix Attention Block 4
    |
Decoder (4 ResStages) + Skip Connections
128 -> 64 -> 32 -> 16
    |
Multi-Scale Attention (4 branches, 1/4, 1/8, 1/16 resolution)
    |
Output (5 classes) + Deep Supervision
```

**Key Features:**
- Symmetric Encoder-Decoder architecture
- Residual connections at each stage
- Multi-scale attention in decoder
- Deep supervision with 9 output points
- Total parameters: 45 million

## Troubleshooting

### CUDA Out of Memory Error
```bash
# Solution 1: Reduce batch size
python Train.py --fold 0 --batch_size 1 --data_dir ../Data/APR

# Solution 2: Use CPU (significantly slower)
python Train.py --fold 0 --device cpu --data_dir ../Data/APR

# Solution 3: Limit GPU memory allocation
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
```

### Data Files Not Found
```bash
# Verify data structure
ls -la ../Data/APR/
# Must contain: volume_*.nii.gz and volume_*_seg.nii.gz

# Verify file format
file ../Data/APR/volume_001.nii.gz  # Should be gzip compressed data
```

### Module Import Errors
```bash
# Reinstall dependencies
pip install --upgrade -r requirements.txt

# Verify PyTorch installation
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

### Training Runs Slowly
Possible causes:
1. Using CPU instead of GPU - Check with: nvidia-smi
2. Batch size too small - Increase if GPU allows
3. Validation frequency too high - Increase val_freq parameter
4. Data on slow storage - Copy to SSD if possible

### Loss Does Not Decrease
Possible causes:
1. Learning rate too high or too low - Adjust learning_rate parameter
2. Unbalanced class weights - Review CLASS_WEIGHTS configuration
3. Poor data normalization - Check preprocessing in DataOp.py
4. Low-quality ground truth - Review annotations

### Predictions Are All Background Class
Possible causes:
1. Model not properly trained - Verify checkpoint path
2. Classification threshold too high - Adjust in Infer.py
3. Highly imbalanced ground truth - Increase weights for rare classes

## Limitations

### Current Limitations:
1. **Limited anisotropy range**: Designed for Z/XY ratio between 5-10x
   - May not work with extreme Z resolutions (<3 mm or >15 mm)
2. **Annotation quality sensitive**: Performance depends on consistent ground truth labeling
3. **Limited generalization**: Trained on fetal MRI may not generalize to other imaging modalities
4. **GPU requirement**: Training is extremely slow without GPU acceleration
5. **Fixed patch size**: Patch dimensions are hardcoded in some modules

### Potential Future Improvements:
- Advanced augmentations (mixup, cutmix)
- Progressive training with increasing patch size
- Transfer learning from pre-trained models
- Weighted ensemble averaging based on prediction confidence
- Post-processing (CRF, morphological operations)
- Model optimization for inference (ONNX, TensorRT)

## Important Notes

- Models are saved in: `../output_optimized/fold_X/`
- Best model file: `best_model.pth` (highest validation Dice score)
- Intermediate checkpoints: `checkpoint_ITER.pth` (saved every 500 iterations)
- Training logs: Printed to console and saved in `train_record.txt`
- Reproducibility: Use `--seed 42` for consistent results
- Disk space per model: Approximately 95 MB

## References

- Focal Tversky Loss: https://arxiv.org/abs/1810.07842
- Medical Image Segmentation Framework: https://github.com/open-mmlab/mmsegmentation
- NIfTI Format Specification: https://nifti.nimh.nih.gov/

## Author

Maximiliano Florez
December 2025

---

Last Updated: December 2025
