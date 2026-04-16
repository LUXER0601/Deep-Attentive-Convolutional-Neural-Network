"""
Infer.py - OPTIMIZED version for anisotropic fetal MRI data
===========================================================
MAIN CHANGES vs original version:
1. Sliding window with anisotropic patch 64x64x24
2. Adapted stride for efficient overlap
3. Post-processing with connected components
4. Support for testing multiple cases

Author: Max (TAF Health Engineering)
"""

import os
import argparse
import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F
from scipy import ndimage
from tqdm import tqdm

from Network import MixAttNet


# ===================== CONFIGURATION =====================
PATCH_SIZE = (64, 64, 24)  # Anisotropic patch
STRIDE = (16, 16, 8)       # Stride for overlap (~75% in XY, ~66% in Z)
NUM_CLASSES = 5


def sliding_window_inference(model, volume, patch_size, stride, num_classes=5):
    """
    Inference with sliding window for large volumes.
    
    Args:
        model: Trained model
        volume: Input volume (H, W, D)
        patch_size: Patch size (ph, pw, pd)
        stride: Sliding window stride (sh, sw, sd)
        num_classes: Number of classes
    
    Returns:
        pred: Final prediction (H, W, D)
        prob: Probabilities per class (num_classes, H, W, D)
    """
    model.eval()
    device = next(model.parameters()).device
    
    ph, pw, pd = patch_size
    sh, sw, sd = stride
    H, W, D = volume.shape
    
    # Z-score normalization
    mask = volume > 0
    if mask.sum() > 0:
        mean = volume[mask].mean()
        std = volume[mask].std()
        if std > 0:
            volume = (volume - mean) / std
    volume = np.clip(volume, -3, 3)
    
    # Padding if necessary
    pad_h = max(0, ph - H)
    pad_w = max(0, pw - W)
    pad_d = max(0, pd - D)
    
    if pad_h > 0 or pad_w > 0 or pad_d > 0:
        volume = np.pad(volume, 
                       ((0, pad_h), (0, pad_w), (0, pad_d)), 
                       mode='constant', constant_values=0)
        H_pad, W_pad, D_pad = volume.shape
    else:
        H_pad, W_pad, D_pad = H, W, D
    
    # Accumulators for probabilities and count
    prob_sum = np.zeros((num_classes, H_pad, W_pad, D_pad), dtype=np.float32)
    count = np.zeros((H_pad, W_pad, D_pad), dtype=np.float32)
    
    # Generate sliding window positions
    positions_h = list(range(0, H_pad - ph + 1, sh))
    positions_w = list(range(0, W_pad - pw + 1, sw))
    positions_d = list(range(0, D_pad - pd + 1, sd))
    
    # Ensure we cover the entire volume
    if positions_h[-1] + ph < H_pad:
        positions_h.append(H_pad - ph)
    if positions_w[-1] + pw < W_pad:
        positions_w.append(W_pad - pw)
    if positions_d[-1] + pd < D_pad:
        positions_d.append(D_pad - pd)
    
    total_patches = len(positions_h) * len(positions_w) * len(positions_d)
    
    with torch.no_grad():
        pbar = tqdm(total=total_patches, desc="Inference")
        
        for h in positions_h:
            for w in positions_w:
                for d in positions_d:
                    # Extract patch
                    patch = volume[h:h+ph, w:w+pw, d:d+pd]
                    
                    # Prepare tensor (1, 1, H, W, D)
                    patch_tensor = torch.from_numpy(patch).float()
                    patch_tensor = patch_tensor.unsqueeze(0).unsqueeze(0).to(device)
                    
                    # Forward pass (we only use the main output)
                    outputs = model(patch_tensor)
                    out = outputs[0]  # First output (main)
                    
                    # Softmax for probabilities
                    prob = F.softmax(out, dim=1)
                    prob = prob.squeeze(0).cpu().numpy()  # (C, ph, pw, pd)
                    
                    # Accumulate
                    prob_sum[:, h:h+ph, w:w+pw, d:d+pd] += prob
                    count[h:h+ph, w:w+pw, d:d+pd] += 1
                    
                    pbar.update(1)
        
        pbar.close()
    
    # Average
    count[count == 0] = 1  # Avoid division by zero
    prob_avg = prob_sum / count
    
    # Remove padding
    prob_avg = prob_avg[:, :H, :W, :D]
    
    # Final prediction
    pred = np.argmax(prob_avg, axis=0)
    
    return pred, prob_avg


def post_process(pred, min_size=100):
    """
    Post-processing of the segmentation.
    
    1. Remove small connected components per class
    2. Keep only the largest component for unique organs
    
    Args:
        pred: Prediction (H, W, D)
        min_size: Minimum size of components to keep
    
    Returns:
        pred_clean: Post-processed prediction
    """
    pred_clean = np.zeros_like(pred)
    
    for c in range(1, NUM_CLASSES):  # Ignore background
        mask = (pred == c).astype(np.int32)
        
        if mask.sum() == 0:
            continue
        
        # Find connected components
        labeled, num_features = ndimage.label(mask)
        
        if num_features == 0:
            continue
        
        # For kidneys and vessel: keep only large components
        if c in [2, 3, 4]:  # Vessel, LKidney, RKidney
            # Keep the largest component
            sizes = ndimage.sum(mask, labeled, range(1, num_features + 1))
            if len(sizes) > 0:
                largest_idx = np.argmax(sizes) + 1
                pred_clean[labeled == largest_idx] = c
        else:
            # For liver: keep components > min_size
            for i in range(1, num_features + 1):
                component = (labeled == i)
                if component.sum() >= min_size:
                    pred_clean[component] = c
    
    return pred_clean


def compute_dice(pred, target, num_classes=5):
    """
    Computes Dice score per class.
    
    Args:
        pred: Prediction (H, W, D)
        target: Ground truth (H, W, D)
        num_classes: Number of classes
    
    Returns:
        dice_scores: List of Dice per class
    """
    dice_scores = []
    
    for c in range(num_classes):
        pred_c = (pred == c)
        target_c = (target == c)
        
        intersection = (pred_c & target_c).sum()
        union = pred_c.sum() + target_c.sum()
        
        if union == 0:
            dice = 1.0 if intersection == 0 else 0.0
        else:
            dice = 2 * intersection / union
        
        dice_scores.append(dice)
    
    return dice_scores


def infer_case(model, case_dir, output_dir, save_prob=False):
    """
    Performs inference on an individual case.
    
    Args:
        model: Trained model
        case_dir: Case directory with NIfTI image
        output_dir: Directory to save results
        save_prob: Whether to save probability map
    
    Returns:
        dice_scores: Dice per class if ground truth exists, None otherwise
    """
    # Buscar archivos
    img_file = None
    seg_file = None
    
    for f in os.listdir(case_dir):
        if f.endswith('.nii.gz') or f.endswith('.nii'):
            if 'seg' in f.lower() or 'label' in f.lower() or 'mask' in f.lower():
                seg_file = os.path.join(case_dir, f)
            else:
                if img_file is None:
                    img_file = os.path.join(case_dir, f)
    
    if img_file is None:
        raise FileNotFoundError(f"No se encontró imagen en {case_dir}")
    
    # Cargar imagen
    nii_img = nib.load(img_file)
    volume = nii_img.get_fdata().astype(np.float32)
    
    print(f"  Shape: {volume.shape}")
    print(f"  Voxel size: {nii_img.header.get_zooms()}")
    
    # Inferencia
    pred, prob = sliding_window_inference(
        model, volume, PATCH_SIZE, STRIDE, NUM_CLASSES
    )
    
    # Post-procesamiento
    pred_clean = post_process(pred)
    
    # Guardar predicción
    case_name = os.path.basename(case_dir)
    os.makedirs(output_dir, exist_ok=True)
    
    pred_nii = nib.Nifti1Image(pred_clean.astype(np.int16), nii_img.affine, nii_img.header)
    nib.save(pred_nii, os.path.join(output_dir, f'{case_name}_pred.nii.gz'))
    
    if save_prob:
        # Guardar probabilidades (solo para debug)
        prob_nii = nib.Nifti1Image(prob.astype(np.float32), nii_img.affine)
        nib.save(prob_nii, os.path.join(output_dir, f'{case_name}_prob.nii.gz'))
    
    # Calcular Dice si existe ground truth
    dice_scores = None
    if seg_file is not None:
        seg = nib.load(seg_file).get_fdata().astype(np.int64)
        dice_scores = compute_dice(pred_clean, seg, NUM_CLASSES)
        
        print(f"  Dice scores:")
        print(f"    BG: {dice_scores[0]:.4f}")
        print(f"    Liver: {dice_scores[1]:.4f}")
        print(f"    Vessel: {dice_scores[2]:.4f}")
        print(f"    L-Kidney: {dice_scores[3]:.4f}")
        print(f"    R-Kidney: {dice_scores[4]:.4f}")
        print(f"    FG Mean: {np.mean(dice_scores[1:]):.4f}")
    
    return dice_scores


def infer_case_flat(model, data_dir, case_id, output_dir, save_prob=False):
    """
    Realiza inferencia en un caso con formato de archivos planos.
    
    Busca archivos como: XX-T2SPIR-src.nii.gz y XX-T2SPIR-mask.nii.gz
    
    Args:
        model: Modelo entrenado
        data_dir: Directorio con archivos
        case_id: ID del caso (ej: '01', '02')
        output_dir: Directorio para guardar resultados
        save_prob: Si guardar mapa de probabilidades
    
    Returns:
        dice_scores: Dice por clase si existe ground truth, None si no
    """
    import glob
    
    # Buscar archivo de imagen
    img_patterns = [
        f'{case_id}-T2SPIR-src.nii.gz',
        f'{case_id}-src.nii.gz',
        f'{case_id}*.nii.gz'
    ]
    
    img_file = None
    for pattern in img_patterns:
        matches = glob.glob(os.path.join(data_dir, pattern))
        for m in matches:
            if 'mask' not in m.lower() and 'seg' not in m.lower():
                img_file = m
                break
        if img_file:
            break
    
    if img_file is None:
        print(f"  ⚠️ No se encontró imagen para caso {case_id}")
        return None
    
    # Buscar archivo de máscara (opcional)
    mask_patterns = [
        f'{case_id}-T2SPIR-mask.nii.gz',
        f'{case_id}-mask.nii.gz',
    ]
    
    seg_file = None
    for pattern in mask_patterns:
        path = os.path.join(data_dir, pattern)
        if os.path.exists(path):
            seg_file = path
            break
    
    # Cargar imagen
    nii_img = nib.load(img_file)
    volume = nii_img.get_fdata().astype(np.float32)
    
    print(f"  Imagen: {os.path.basename(img_file)}")
    print(f"  Shape: {volume.shape}")
    print(f"  Voxel size: {nii_img.header.get_zooms()[:3]}")
    
    # Inferencia
    pred, prob = sliding_window_inference(
        model, volume, PATCH_SIZE, STRIDE, NUM_CLASSES
    )
    
    # Post-procesamiento
    pred_clean = post_process(pred)
    
    # Guardar predicción
    os.makedirs(output_dir, exist_ok=True)
    
    pred_nii = nib.Nifti1Image(pred_clean.astype(np.int16), nii_img.affine, nii_img.header)
    nib.save(pred_nii, os.path.join(output_dir, f'{case_id}_pred.nii.gz'))
    print(f"  Guardado: {case_id}_pred.nii.gz")
    
    if save_prob:
        prob_nii = nib.Nifti1Image(prob.astype(np.float32), nii_img.affine)
        nib.save(prob_nii, os.path.join(output_dir, f'{case_id}_prob.nii.gz'))
    
    # Calcular Dice si existe ground truth
    dice_scores = None
    if seg_file is not None:
        seg = nib.load(seg_file).get_fdata().astype(np.int64)
        dice_scores = compute_dice(pred_clean, seg, NUM_CLASSES)
        
        print(f"  Dice scores:")
        print(f"    BG: {dice_scores[0]:.4f}")
        print(f"    Liver: {dice_scores[1]:.4f}")
        print(f"    Vessel: {dice_scores[2]:.4f}")
        print(f"    L-Kidney: {dice_scores[3]:.4f}")
        print(f"    R-Kidney: {dice_scores[4]:.4f}")
        print(f"    FG Mean: {np.mean(dice_scores[1:]):.4f}")
    
    return dice_scores


def main(args):
    print("=" * 60)
    print("INFERENCIA OPTIMIZADA - Patch Anisotrópico")
    print(f"Patch Size: {PATCH_SIZE}")
    print(f"Stride: {STRIDE}")
    print("=" * 60)
    
    # Cargar modelo
    print(f"\nCargando modelo: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location='cuda')
    
    model = MixAttNet(
        in_ch=1,
        base_ch=16,
        num_classes=NUM_CLASSES
    ).cuda()
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    if 'best_dice' in checkpoint:
        print(f"Checkpoint Dice: {checkpoint['best_dice']:.4f}")
    
    # Encontrar casos a procesar
    # Primero buscar carpetas (formato antiguo)
    cases = sorted([
        d for d in os.listdir(args.data_dir)
        if os.path.isdir(os.path.join(args.data_dir, d))
    ])
    
    # Si no hay carpetas, buscar archivos planos (formato: XX-T2SPIR-src.nii.gz)
    flat_files = False
    if len(cases) == 0:
        flat_files = True
        src_files = sorted([
            f for f in os.listdir(args.data_dir)
            if f.endswith('-src.nii.gz') or f.endswith('-T2SPIR-src.nii.gz')
        ])
        # Extraer IDs de caso
        cases = []
        for f in src_files:
            case_id = f.split('-')[0]
            cases.append(case_id)
        cases = sorted(set(cases))
    
    print(f"\nCasos a procesar: {len(cases)}")
    if cases:
        print(f"  IDs: {cases}")
    
    all_dice = []
    
    for case in cases:
        print(f"\n{'='*40}")
        print(f"Procesando: {case}")
        
        if flat_files:
            # Formato plano: buscar archivos directamente
            dice = infer_case_flat(model, args.data_dir, case, args.output_dir, args.save_prob)
        else:
            # Formato carpetas
            case_dir = os.path.join(args.data_dir, case)
            dice = infer_case(model, case_dir, args.output_dir, args.save_prob)
        
        if dice is not None:
            all_dice.append(dice)
    
    # Resumen final
    if len(all_dice) > 0:
        all_dice = np.array(all_dice)
        
        print("\n" + "=" * 60)
        print("RESUMEN FINAL")
        print("=" * 60)
        print(f"Casos evaluados: {len(all_dice)}")
        print(f"\nDice promedio por clase:")
        print(f"  BG:       {all_dice[:, 0].mean():.4f} ± {all_dice[:, 0].std():.4f}")
        print(f"  Liver:    {all_dice[:, 1].mean():.4f} ± {all_dice[:, 1].std():.4f}")
        print(f"  Vessel:   {all_dice[:, 2].mean():.4f} ± {all_dice[:, 2].std():.4f}")
        print(f"  L-Kidney: {all_dice[:, 3].mean():.4f} ± {all_dice[:, 3].std():.4f}")
        print(f"  R-Kidney: {all_dice[:, 4].mean():.4f} ± {all_dice[:, 4].std():.4f}")
        print(f"\n  FG Mean:  {all_dice[:, 1:].mean():.4f} ± {all_dice[:, 1:].mean(axis=1).std():.4f}")
    
    print(f"\nResultados guardados en: {args.output_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Inference MixAttNet - Optimized')
    parser.add_argument('--data_dir', type=str, default='../Data/TEST',
                        help='Directorio con casos de test')
    parser.add_argument('--fold', type=int, default=0,
                        help='Fold del modelo a usar (0-3)')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path al checkpoint (si no se especifica, usa fold)')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Directorio para guardar predicciones')
    parser.add_argument('--save_prob', action='store_true',
                        help='Guardar mapas de probabilidad')
    
    args = parser.parse_args()
    
    # Si no se especifica checkpoint, usar el del fold
    if args.checkpoint is None:
        args.checkpoint = f'../output_optimized/fold_{args.fold}/best_model.pth'
    
    # Si no se especifica output_dir, usar carpeta del fold
    if args.output_dir is None:
        args.output_dir = f'../output_optimized/fold_{args.fold}/predictions'
    
    main(args)
