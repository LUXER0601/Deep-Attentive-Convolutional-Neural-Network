"""
Train.py - Versión OPTIMIZADA para datos IRM fetales anisotrópicos
==================================================================
CAMBIOS PRINCIPALES vs versión original:
1. Patch anisotrópico: 64x64x24 (adapatado a resolución Z ~7.7-9mm vs XY ~1.4mm)
2. Mantiene: K-Fold, CE + Focal Tversky, Deep Supervision, Class Weighting
3. Optimización: Evita padding excesivo en Z (imágenes tienen solo 26-36 slices)

Autor: Max (TAF Health Engineering)
"""

import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast, GradScaler  # Nueva sintaxis PyTorch 2.x
from torch.utils.data import DataLoader

from DataOp import APR_Dataset
from Utils import Dice, AvgMeter, check_dir
from Network import MixAttNet


# ===================== CONFIGURACIÓN GLOBAL =====================
# Patch anisotrópico: XY alta resolución, Z baja resolución
PATCH_SIZE_XY = 64  # Para ejes X, Y (resolución ~1.4mm)
PATCH_SIZE_Z = 24   # Para eje Z (resolución ~8mm, imágenes tienen 26-36 slices)
PATCH_SIZE = (PATCH_SIZE_XY, PATCH_SIZE_XY, PATCH_SIZE_Z)

NUM_CLASSES = 5  # BG, Liver, Vessel, LKidney, RKidney
NUM_OUTPUTS = 9  # MixAttNet con deep supervision

# Pesos para deep supervision (igual que versión original)
DEEP_SUP_WEIGHTS = [1.0, 0.8, 0.7, 0.6, 0.5, 0.8, 0.7, 0.6, 0.5]

# Pesos por clase para balancear clases raras (se mueve a CUDA en train_batch)
CLASS_WEIGHTS = torch.tensor([0.1, 0.3, 50.0, 80.0, 25.0])

# Learning rate schedule
LR_SCHEDULE = {
    0: 1e-3,
    3000: 1e-4,
    4500: 1e-5
}


def adjust_lr(optimizer, iteration):
    """Ajusta learning rate según iteración."""
    lr = 1e-3
    for it_threshold, new_lr in sorted(LR_SCHEDULE.items()):
        if iteration >= it_threshold:
            lr = new_lr
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    return lr


def focal_tversky_loss(pred, target, alpha=0.3, beta=0.7, gamma=2.0, smooth=1e-5):
    """
    Focal Tversky Loss - penaliza más los falsos negativos (beta > alpha)
    
    Args:
        pred: (B, C, H, W, D) probabilidades softmax
        target: (B, H, W, D) índices de clase
        alpha: peso para falsos positivos
        beta: peso para falsos negativos (beta > alpha favorece recall)
        gamma: exponente focal (gamma > 1 penaliza casos difíciles)
    """
    num_classes = pred.shape[1]
    target_one_hot = F.one_hot(target, num_classes).permute(0, 4, 1, 2, 3).float()
    
    # Calcular Tversky por clase
    dims = (0, 2, 3, 4)  # reducir sobre batch y dimensiones espaciales
    tp = (pred * target_one_hot).sum(dim=dims)
    fp = (pred * (1 - target_one_hot)).sum(dim=dims)
    fn = ((1 - pred) * target_one_hot).sum(dim=dims)
    
    tversky = (tp + smooth) / (tp + alpha * fp + beta * fn + smooth)
    
    # Focal modulation
    focal_tversky = (1 - tversky) ** gamma
    
    # Promediar sobre clases (excluyendo background)
    return focal_tversky[1:].mean()


def train_batch(model, optimizer, scaler, data_batch):
    """
    Entrena un batch con deep supervision.
    
    Returns:
        loss_total: pérdida total del batch
        dice_fg: Dice promedio de clases foreground
    """
    model.train()
    optimizer.zero_grad()
    
    img = data_batch['img'].cuda().float()
    seg = data_batch['seg'].cuda().long()
    
    # Mover pesos a CUDA
    weights = CLASS_WEIGHTS.cuda()
    
    with autocast('cuda'):  # Nueva sintaxis PyTorch 2.x
        outputs = model(img)  # Lista de 9 salidas (deep supervision)
        
        loss_total = 0.0
        for i, out in enumerate(outputs):
            # Interpolar si es necesario (para salidas de menor resolución)
            if out.shape[2:] != seg.shape[1:]:
                out = F.interpolate(out, size=seg.shape[1:], mode='trilinear', align_corners=True)
            
            prob = F.softmax(out, dim=1)
            
            # Cross Entropy con pesos de clase (asegurar mismo dtype)
            ce_loss = F.cross_entropy(out.float(), seg, weight=weights)
            
            # Focal Tversky Loss
            ft_loss = focal_tversky_loss(prob, seg)
            
            # Combinación ponderada
            loss = ce_loss + 1.5 * ft_loss
            loss_total += DEEP_SUP_WEIGHTS[i] * loss
    
    # Backward con AMP
    scaler.scale(loss_total).backward()
    scaler.step(optimizer)
    scaler.update()
    
    # Calcular Dice para métricas (solo salida principal)
    with torch.no_grad():
        main_out = outputs[0]
        if main_out.shape[2:] != seg.shape[1:]:
            main_out = F.interpolate(main_out, size=seg.shape[1:], mode='trilinear', align_corners=True)
        pred = main_out.argmax(dim=1)
        
        dice_fg = 0.0
        for c in range(1, NUM_CLASSES):
            dice_fg += Dice(pred == c, seg == c)
        dice_fg /= (NUM_CLASSES - 1)
    
    return loss_total.item(), dice_fg


def validate(model, val_loader):
    """Valida el modelo en el conjunto de validación."""
    model.eval()
    dice_per_class = [AvgMeter() for _ in range(NUM_CLASSES)]
    
    with torch.no_grad():
        for batch in val_loader:
            img = batch['img'].cuda().float()
            seg = batch['seg'].cuda().long()
            
            outputs = model(img)
            main_out = outputs[0]
            
            if main_out.shape[2:] != seg.shape[1:]:
                main_out = F.interpolate(main_out, size=seg.shape[1:], mode='trilinear', align_corners=True)
            
            pred = main_out.argmax(dim=1)
            
            for c in range(NUM_CLASSES):
                dice = Dice(pred == c, seg == c)
                dice_per_class[c].update(dice)
    
    return [meter.avg for meter in dice_per_class]


def main(args):
    print("=" * 60)
    print("ENTRENAMIENTO OPTIMIZADO - Patch Anisotrópico")
    print(f"Patch Size: {PATCH_SIZE} (XY={PATCH_SIZE_XY}, Z={PATCH_SIZE_Z})")
    print(f"Fold: {args.fold}")
    print("=" * 60)
    
    # Crear directorio de salida
    save_dir = os.path.join(args.save_dir, f'fold_{args.fold}')
    check_dir(save_dir)
    
    # Cargar datos
    train_dataset = APR_Dataset(
        args.data_dir,
        fold=args.fold,
        num_folds=args.num_folds,
        mode='train',
        patch_size=PATCH_SIZE,
        num_patches=args.patches_per_volume
    )
    
    val_dataset = APR_Dataset(
        args.data_dir,
        fold=args.fold,
        num_folds=args.num_folds,
        mode='val',
        patch_size=PATCH_SIZE,
        num_patches=args.patches_per_volume // 2
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    # Modelo - num_classes=5 (clases de segmentación), deep supervision da 9 salidas automáticamente
    model = MixAttNet(
        in_ch=1,
        base_ch=16,
        num_classes=NUM_CLASSES
    ).cuda()
    
    # Optimizador y scaler para AMP
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scaler = GradScaler('cuda')  # Nueva sintaxis PyTorch 2.x
    
    # Métricas
    loss_meter = AvgMeter()
    dice_meter = AvgMeter()
    best_dice = 0.0
    
    # Historial para plotear (compatible con VZ_new.ipynb)
    loss_history = []  # loss por cada iteración
    
    # Training loop
    iteration = 0
    epoch = 0
    
    while iteration < args.max_iter:
        epoch += 1
        
        for batch in train_loader:
            iteration += 1
            if iteration > args.max_iter:
                break
            
            # Ajustar learning rate
            current_lr = adjust_lr(optimizer, iteration)
            
            # Entrenar batch
            loss, dice = train_batch(model, optimizer, scaler, batch)
            loss_meter.update(loss)
            dice_meter.update(dice)
            loss_history.append(loss)  # Guardar cada loss
            
            # Log cada 100 iteraciones
            if iteration % 100 == 0:
                print(f"[Iter {iteration}/{args.max_iter}] "
                      f"Loss: {loss_meter.avg:.4f}, "
                      f"Dice FG: {dice_meter.avg:.4f}, "
                      f"LR: {current_lr:.1e}")
                loss_meter.reset()
                dice_meter.reset()
            
            # Validación cada val_freq iteraciones
            if iteration % args.val_freq == 0:
                dice_scores = validate(model, val_loader)
                dice_fg = np.mean(dice_scores[1:])
                
                print(f"\n[Validation @ Iter {iteration}]")
                print(f"  BG: {dice_scores[0]:.4f}")
                print(f"  Liver: {dice_scores[1]:.4f}")
                print(f"  Vessel: {dice_scores[2]:.4f}")
                print(f"  L-Kidney: {dice_scores[3]:.4f}")
                print(f"  R-Kidney: {dice_scores[4]:.4f}")
                print(f"  FG Mean: {dice_fg:.4f}")
                
                # Guardar en train_record.txt (formato compatible con VZ_new.ipynb)
                # Formato: train_loss | avg:X fg:X bg:X regions:X,X,X,X,X
                avg_dice = np.mean(dice_scores)
                regions_str = ','.join([f'{d:.4f}' for d in dice_scores])
                record_line = f"{loss_meter.avg:.4f} | avg:{avg_dice:.4f} fg:{dice_fg:.4f} bg:{dice_scores[0]:.4f} regions:{regions_str}"
                record_path = os.path.join(save_dir, 'train_record.txt')
                with open(record_path, 'a') as f:
                    f.write(record_line + '\n')
                
                # Guardar mejor modelo
                if dice_fg > best_dice:
                    best_dice = dice_fg
                    torch.save({
                        'iteration': iteration,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'best_dice': best_dice,
                        'dice_scores': dice_scores
                    }, os.path.join(save_dir, 'best_model.pth'))
                    print(f"  >> Nuevo mejor modelo guardado! Dice FG: {best_dice:.4f}")
                print()
            
            # Guardar checkpoint periódico
            if iteration % 1000 == 0:
                torch.save({
                    'iteration': iteration,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                }, os.path.join(save_dir, f'checkpoint_{iteration}.pth'))
    
    # Guardar loss_history.json (compatible con VZ_new.ipynb)
    import json
    loss_history_path = os.path.join(save_dir, 'loss_history.json')
    with open(loss_history_path, 'w') as f:
        json.dump(loss_history, f)
    print(f"\nLoss history guardado en: {loss_history_path}")
    
    print(f"\nEntrenamiento completado!")
    print(f"Mejor Dice FG: {best_dice:.4f}")
    print(f"Modelo guardado en: {save_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train MixAttNet - Optimized')
    parser.add_argument('--data_dir', type=str, default='../Data/APR',
                        help='Directorio con datos de entrenamiento')
    parser.add_argument('--save_dir', type=str, default='../output_optimized',
                        help='Directorio para guardar modelos')
    parser.add_argument('--fold', type=int, default=2,
                        help='Fold para validación (0 a num_folds-1)')
    parser.add_argument('--num_folds', type=int, default=4,
                        help='Número total de folds para K-Fold CV')
    parser.add_argument('--batch_size', type=int, default=4,
                        help='Batch size')
    parser.add_argument('--patches_per_volume', type=int, default=32,
                        help='Patches a extraer por volumen')
    parser.add_argument('--max_iter', type=int, default=4000,
                        help='Número máximo de iteraciones')
    parser.add_argument('--val_freq', type=int, default=400,
                        help='Frecuencia de validación (en iteraciones)')
    
    args = parser.parse_args()
    main(args)
    
    args = parser.parse_args()
    main(args)
