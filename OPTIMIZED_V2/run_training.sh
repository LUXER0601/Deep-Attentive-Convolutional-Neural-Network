#!/bin/bash
# run_training.sh - Script para entrenar todos los folds

# Configuración
DATA_DIR="../Data/APR"
OUTPUT_DIR="../output_optimized"
MAX_ITER=5000
VAL_FREQ=500

echo "=========================================="
echo "ENTRENAMIENTO OPTIMIZADO - MixAttNet"
echo "Patch Anisotrópico: 64×64×24"
echo "=========================================="

# Crear directorio de salida
mkdir -p $OUTPUT_DIR

# Entrenar cada fold
for fold in 0 1 2 3; do
    echo ""
    echo "=========================================="
    echo "FOLD $fold / 3"
    echo "=========================================="
    
    python Train.py \
        --fold $fold \
        --num_folds 4 \
        --data_dir $DATA_DIR \
        --save_dir $OUTPUT_DIR \
        --batch_size 2 \
        --max_iter $MAX_ITER \
        --val_freq $VAL_FREQ
    
    echo "Fold $fold completado!"
done

echo ""
echo "=========================================="
echo "ENTRENAMIENTO COMPLETADO"
echo "Modelos guardados en: $OUTPUT_DIR"
echo "=========================================="
