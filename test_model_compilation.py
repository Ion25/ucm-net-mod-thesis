"""
Script de prueba para verificar que UCM-Net con Attention Gates compile correctamente
"""
import torch
from archs_ucm import UCM_Net

def test_model_compilation():
    print("="*60)
    print("Test de compilacion: UCM-Net con Attention Gates")
    print("="*60)
    
    # Parametros del modelo
    num_classes = 1
    img_size = 256
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Crear modelo
    print("\n1. Creando modelo...")
    model = UCM_Net(
        num_classes=num_classes,
        input_channels=3,
        deep_supervision=True,
        img_size=img_size
    ).to(device)
    
    print("   Modelo creado exitosamente")
    
    # Contar parametros
    print("\n2. Contando parametros...")
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"   Total parametros: {total_params:,}")
    print(f"   Parametros entrenables: {trainable_params:,}")
    print(f"   Esperado: ~52,123 parametros (49,932 base + 2,191 AG)")
    
    # Test forward pass con deep supervision
    print("\n3. Test forward pass con deep_supervision=True...")
    dummy_input = torch.randn(2, 3, img_size, img_size).to(device)
    
    with torch.no_grad():
        outputs, final_out = model(dummy_input, inference_mode=False)
    
    print(f"   Input shape: {dummy_input.shape}")
    print(f"   Numero de salidas intermedias: {len(outputs)}")
    for i, out in enumerate(outputs):
        print(f"   Output {i} shape: {out.shape}")
    print(f"   Final output shape: {final_out.shape}")
    
    # Test forward pass sin deep supervision (inference mode)
    print("\n4. Test forward pass con inference_mode=True...")
    with torch.no_grad():
        final_out_inf = model(dummy_input, inference_mode=True)
    print(f"   Final output shape: {final_out_inf.shape}")
    
    # Verificar Attention Gates
    print("\n5. Verificando Attention Gates...")
    print(f"   att_gate1: {model.att_gate1}")
    print(f"   att_gate2: {model.att_gate2}")
    print(f"   att_gate3: {model.att_gate3}")
    print(f"   att_gate4: {model.att_gate4}")
    print(f"   att_gate5: {model.att_gate5}")
    
    print("\n" + "="*60)
    print("EXITO: Modelo compila correctamente con Attention Gates")
    print("="*60)
    
    return model

if __name__ == '__main__':
    try:
        model = test_model_compilation()
    except Exception as e:
        print("\n" + "="*60)
        print("ERROR en la compilacion:")
        print("="*60)
        print(f"{type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
