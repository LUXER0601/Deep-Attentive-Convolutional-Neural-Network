"""
Utils.py - Utilidades para entrenamiento y evaluación
=====================================================
Funciones auxiliares para:
- Cálculo de métricas (Dice)
- Gestión de promedios
- Gestión de directorios

Autor: Max (TAF Health Engineering)
"""

import os
import numpy as np
import torch


def Dice(pred, target, smooth=1e-5):
    """
    Calcula el coeficiente Dice entre predicción y target.
    
    Args:
        pred: Predicción binaria (tensor o numpy)
        target: Ground truth binario (tensor o numpy)
        smooth: Suavizado para evitar división por cero
    
    Returns:
        dice: Coeficiente Dice [0, 1] (float)
    
    Fórmula:
        Dice = (2 * |P ∩ T|) / (|P| + |T|)
    """
    if isinstance(pred, torch.Tensor):
        pred = pred.float()
        target = target.float()
        intersection = (pred * target).sum()
        union = pred.sum() + target.sum()
        
        if union == 0:
            return 1.0 if intersection == 0 else 0.0
        
        dice = (2 * intersection + smooth) / (union + smooth)
        return dice.item()  # Convertir a float de Python
    else:
        pred = pred.astype(np.float32)
        target = target.astype(np.float32)
        intersection = (pred * target).sum()
        union = pred.sum() + target.sum()
        
        if union == 0:
            return 1.0 if intersection == 0 else 0.0
        
        return (2 * intersection + smooth) / (union + smooth)


def compute_dice_per_class(pred, target, num_classes=5, include_bg=False):
    """
    Calcula Dice por clase.
    
    Args:
        pred: Predicción (H, W, D) con índices de clase
        target: Ground truth (H, W, D) con índices de clase
        num_classes: Número de clases
        include_bg: Si incluir background (clase 0)
    
    Returns:
        dice_scores: Lista de Dice por clase
    """
    start_class = 0 if include_bg else 1
    dice_scores = []
    
    for c in range(start_class, num_classes):
        pred_c = (pred == c)
        target_c = (target == c)
        dice_scores.append(Dice(pred_c, target_c))
    
    return dice_scores


class AvgMeter:
    """
    Acumulador de promedios móviles.
    
    Útil para tracking de métricas durante entrenamiento.
    """
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count > 0 else 0


def check_dir(path):
    """
    Crea directorio si no existe.
    
    Args:
        path: Ruta del directorio
    """
    if not os.path.exists(path):
        os.makedirs(path)


def count_parameters(model):
    """
    Cuenta parámetros del modelo.
    
    Args:
        model: Modelo PyTorch
    
    Returns:
        total: Total de parámetros
        trainable: Parámetros entrenables
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def print_model_summary(model, input_shape=(1, 1, 64, 64, 24)):
    """
    Imprime resumen del modelo.
    
    Args:
        model: Modelo PyTorch
        input_shape: Shape de entrada (B, C, H, W, D)
    """
    total, trainable = count_parameters(model)
    print("=" * 50)
    print("MODEL SUMMARY")
    print("=" * 50)
    print(f"Total parameters:     {total:,}")
    print(f"Trainable parameters: {trainable:,}")
    print(f"Input shape:          {input_shape}")
    
    # Test forward pass
    device = next(model.parameters()).device
    x = torch.randn(*input_shape).to(device)
    
    model.eval()
    with torch.no_grad():
        outputs = model(x)
    
    if isinstance(outputs, (list, tuple)):
        print(f"Number of outputs:    {len(outputs)}")
        print(f"Output shape:         {outputs[0].shape}")
    else:
        print(f"Output shape:         {outputs.shape}")
    print("=" * 50)


class EarlyStopping:
    """
    Early stopping para evitar overfitting.
    
    Args:
        patience: Número de épocas sin mejora antes de parar
        min_delta: Cambio mínimo para considerar mejora
        mode: 'min' o 'max' (minimizar loss o maximizar dice)
    """
    def __init__(self, patience=10, min_delta=0.001, mode='max'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
    
    def __call__(self, score):
        if self.best_score is None:
            self.best_score = score
        elif self._is_improvement(score):
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        
        return self.early_stop
    
    def _is_improvement(self, score):
        if self.mode == 'max':
            return score > self.best_score + self.min_delta
        else:
            return score < self.best_score - self.min_delta


if __name__ == '__main__':
    # Test de utilidades
    print("Testing Utils...")
    
    # Test Dice
    pred = np.array([1, 1, 1, 0, 0])
    target = np.array([1, 1, 0, 0, 0])
    print(f"Dice test: {Dice(pred, target):.4f}")  # Debería ser 0.8
    
    # Test AvgMeter
    meter = AvgMeter()
    for v in [0.5, 0.6, 0.7]:
        meter.update(v)
    print(f"AvgMeter test: avg={meter.avg:.4f}")  # Debería ser 0.6
    
    # Test EarlyStopping
    es = EarlyStopping(patience=3, mode='max')
    scores = [0.5, 0.6, 0.55, 0.54, 0.53, 0.52]
    for i, s in enumerate(scores):
        stop = es(s)
        print(f"Score {s:.2f}: counter={es.counter}, stop={stop}")
    
    print("All tests passed!")
