import torch
from losses import GT_BceDiceLoss_FocalBoundary

criterion = GT_BceDiceLoss_FocalBoundary()

batch_size = 2
pred_intermediate = [torch.randn(batch_size, 1, 256, 256) for _ in range(5)]
pred_final = torch.randn(batch_size, 1, 256, 256)
target = torch.randint(0, 2, (batch_size, 1, 256, 256)).float()

try:
    loss_output = criterion(pred_intermediate, pred_final, target)
    total_loss = loss_output[0]
    print(f"Loss calculada correctamente: {total_loss.item():.4f}")
    print(f"Numero de outputs: {len(loss_output)}")
    print("\nNueva loss GT_BceDiceLoss_FocalBoundary funciona correctamente")
    print("Componentes:")
    print("  - BCE + Dice (base)")
    print("  - Focal Loss (peso: 0.5)")
    print("  - Boundary Loss (peso: 0.3)")
    print("  - Deep Supervision (5 salidas intermedias)")
except Exception as e:
    print(f"Error: {e}")
