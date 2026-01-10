"""
Validación con Test-Time Augmentation (TTA)
Aplica transformaciones durante la inferencia y promedia los resultados
"""
import argparse
import os
import torch
import torch.backends.cudnn as cudnn
import numpy as np
from glob import glob
from tqdm import tqdm
import cv2

import archs_ucm
from metrics import iou_score


def tta_predict(model, input_tensor, device):
    """
    Realiza predicción con Test-Time Augmentation
    Aplica 4 transformaciones y promedia los resultados:
    - Original
    - Flip horizontal
    - Flip vertical  
    - Flip horizontal + vertical
    """
    predictions = []
    
    # 1. Original
    with torch.no_grad():
        output = model(input_tensor, inference_mode=True)
        output = torch.sigmoid(output)
        predictions.append(output)
    
    # 2. Flip horizontal
    input_flipped_h = torch.flip(input_tensor, dims=[3])
    with torch.no_grad():
        output = model(input_flipped_h, inference_mode=True)
        output = torch.sigmoid(output)
        output = torch.flip(output, dims=[3])  # Revertir el flip
        predictions.append(output)
    
    # 3. Flip vertical
    input_flipped_v = torch.flip(input_tensor, dims=[2])
    with torch.no_grad():
        output = model(input_flipped_v, inference_mode=True)
        output = torch.sigmoid(output)
        output = torch.flip(output, dims=[2])  # Revertir el flip
        predictions.append(output)
    
    # 4. Flip horizontal + vertical
    input_flipped_hv = torch.flip(input_tensor, dims=[2, 3])
    with torch.no_grad():
        output = model(input_flipped_hv, inference_mode=True)
        output = torch.sigmoid(output)
        output = torch.flip(output, dims=[2, 3])  # Revertir ambos flips
        predictions.append(output)
    
    # Promediar todas las predicciones
    final_prediction = torch.mean(torch.stack(predictions), dim=0)
    
    return final_prediction


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', required=True, help='Nombre del modelo a evaluar')
    parser.add_argument('--dataset', default='../ph2/', help='Path al dataset')
    parser.add_argument('--img_ext', default='.bmp', help='Extensión de las imágenes')
    parser.add_argument('--mask_ext', default='_lesion.bmp', help='Extensión de las máscaras')
    args = parser.parse_args()

    # Configuración
    cudnn.benchmark = True
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print('=' * 60)
    print(f'Evaluando modelo: {args.name}')
    print(f'Con Test-Time Augmentation (TTA)')
    print(f'Device: {device}')
    print('=' * 60)
    
    # Cargar modelo
    model = archs_ucm.UCM_Net(num_classes=1, input_channels=3, deep_supervision=False)
    model = model.to(device)
    
    # Cargar pesos del mejor checkpoint
    model_path = f'models/{args.name}/model.pth'
    if not os.path.exists(model_path):
        print(f'Error: No se encontró el modelo en {model_path}')
        return
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print(f'✓ Modelo cargado desde: {model_path}')
    
    # Cargar imágenes de validación
    img_ids = glob(os.path.join(args.dataset, 'images', '*' + args.img_ext))
    img_ids = [os.path.splitext(os.path.basename(p))[0] for p in img_ids]
    
    # Split train/val (mismo que en entrenamiento)
    train_img_ids, val_img_ids = train_test_split(img_ids, test_size=0.3, random_state=41)
    
    print(f'✓ Total imágenes: {len(img_ids)}')
    print(f'✓ Validación: {len(val_img_ids)} imágenes')
    print()
    
    # Métricas
    iou_scores = []
    dice_scores = []
    
    print('Procesando imágenes con TTA...')
    for img_id in tqdm(val_img_ids):
        # Cargar imagen
        img_path = os.path.join(args.dataset, 'images', img_id + args.img_ext)
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (256, 256))
        img = img.astype('float32') / 255.0
        img = img.transpose(2, 0, 1)  # HWC -> CHW
        img = torch.from_numpy(img).unsqueeze(0).to(device)
        
        # Cargar máscara
        mask_path = os.path.join(args.dataset, 'masks', img_id + args.mask_ext)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, (256, 256))
        mask = (mask > 127).astype('float32')
        mask = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).to(device)
        
        # Predicción con TTA
        output = tta_predict(model, img, device)
        
        # Binarizar predicción
        output = (output > 0.5).float()
        
        # Calcular métricas
        iou = iou_score(output, mask)
        dice = 2 * iou / (iou + 1)
        
        iou_scores.append(iou.item())
        dice_scores.append(dice.item())
    
    # Resultados finales
    mean_iou = np.mean(iou_scores)
    mean_dice = np.mean(dice_scores)
    
    print()
    print('=' * 60)
    print('RESULTADOS CON TTA')
    print('=' * 60)
    print(f'IoU:  {mean_iou:.4f} ({mean_iou*100:.2f}%)')
    print(f'Dice: {mean_dice:.4f} ({mean_dice*100:.2f}%)')
    print('=' * 60)
    
    # Guardar resultados
    results_file = f'models/{args.name}/tta_results.txt'
    with open(results_file, 'w') as f:
        f.write(f'Test-Time Augmentation Results\n')
        f.write(f'=' * 60 + '\n')
        f.write(f'Model: {args.name}\n')
        f.write(f'Validation images: {len(val_img_ids)}\n')
        f.write(f'IoU:  {mean_iou:.4f} ({mean_iou*100:.2f}%)\n')
        f.write(f'Dice: {mean_dice:.4f} ({mean_dice*100:.2f}%)\n')
    
    print(f'\n✓ Resultados guardados en: {results_file}')


def train_test_split(img_ids, test_size=0.3, random_state=41):
    """Simple train/test split"""
    np.random.seed(random_state)
    indices = np.random.permutation(len(img_ids))
    test_size = int(len(img_ids) * test_size)
    test_indices = indices[:test_size]
    train_indices = indices[test_size:]
    
    train_ids = [img_ids[i] for i in train_indices]
    test_ids = [img_ids[i] for i in test_indices]
    
    return train_ids, test_ids


if __name__ == '__main__':
    main()
