import torch
import torch.nn.functional as F


def apply_tta(model, input, inference_mode=True):
    """
    Test-Time Augmentation: promedia predicciones con transformaciones
    Aplica 8 transformaciones: original + 3 rotaciones + 4 flips
    
    Args:
        model: modelo a evaluar
        input: tensor de entrada [B, C, H, W]
        inference_mode: si True, usa inference_mode del modelo
    
    Returns:
        promedio de predicciones con todas las transformaciones
    """
    batch_size, channels, height, width = input.shape
    predictions = []
    
    # Original
    with torch.no_grad():
        if inference_mode:
            pred = model(input, inference_mode=True)
        else:
            _, pred = model(input, inference_mode=False)
        predictions.append(torch.sigmoid(pred))
    
    # Horizontal flip
    input_hflip = torch.flip(input, [3])
    with torch.no_grad():
        if inference_mode:
            pred = model(input_hflip, inference_mode=True)
        else:
            _, pred = model(input_hflip, inference_mode=False)
        pred = torch.flip(torch.sigmoid(pred), [3])
        predictions.append(pred)
    
    # Vertical flip
    input_vflip = torch.flip(input, [2])
    with torch.no_grad():
        if inference_mode:
            pred = model(input_vflip, inference_mode=True)
        else:
            _, pred = model(input_vflip, inference_mode=False)
        pred = torch.flip(torch.sigmoid(pred), [2])
        predictions.append(pred)
    
    # Rotation 90
    input_rot90 = torch.rot90(input, 1, [2, 3])
    with torch.no_grad():
        if inference_mode:
            pred = model(input_rot90, inference_mode=True)
        else:
            _, pred = model(input_rot90, inference_mode=False)
        pred = torch.rot90(torch.sigmoid(pred), -1, [2, 3])
        predictions.append(pred)
    
    # Rotation 180
    input_rot180 = torch.rot90(input, 2, [2, 3])
    with torch.no_grad():
        if inference_mode:
            pred = model(input_rot180, inference_mode=True)
        else:
            _, pred = model(input_rot180, inference_mode=False)
        pred = torch.rot90(torch.sigmoid(pred), -2, [2, 3])
        predictions.append(pred)
    
    # Rotation 270
    input_rot270 = torch.rot90(input, 3, [2, 3])
    with torch.no_grad():
        if inference_mode:
            pred = model(input_rot270, inference_mode=True)
        else:
            _, pred = model(input_rot270, inference_mode=False)
        pred = torch.rot90(torch.sigmoid(pred), -3, [2, 3])
        predictions.append(pred)
    
    # Promedio de todas las predicciones
    final_pred = torch.stack(predictions).mean(dim=0)
    
    return final_pred


def apply_tta_simple(model, input, inference_mode=True):
    """
    TTA simplificado: solo 4 transformaciones (mas rapido)
    Original + horizontal flip + vertical flip + rotation 180
    """
    predictions = []
    
    # Original
    with torch.no_grad():
        if inference_mode:
            pred = model(input, inference_mode=True)
        else:
            _, pred = model(input, inference_mode=False)
        predictions.append(torch.sigmoid(pred))
    
    # Horizontal flip
    input_hflip = torch.flip(input, [3])
    with torch.no_grad():
        if inference_mode:
            pred = model(input_hflip, inference_mode=True)
        else:
            _, pred = model(input_hflip, inference_mode=False)
        pred = torch.flip(torch.sigmoid(pred), [3])
        predictions.append(pred)
    
    # Vertical flip
    input_vflip = torch.flip(input, [2])
    with torch.no_grad():
        if inference_mode:
            pred = model(input_vflip, inference_mode=True)
        else:
            _, pred = model(input_vflip, inference_mode=False)
        pred = torch.flip(torch.sigmoid(pred), [2])
        predictions.append(pred)
    
    # Rotation 180
    input_rot180 = torch.rot90(input, 2, [2, 3])
    with torch.no_grad():
        if inference_mode:
            pred = model(input_rot180, inference_mode=True)
        else:
            _, pred = model(input_rot180, inference_mode=False)
        pred = torch.rot90(torch.sigmoid(pred), -2, [2, 3])
        predictions.append(pred)
    
    # Promedio
    final_pred = torch.stack(predictions).mean(dim=0)
    
    return final_pred
