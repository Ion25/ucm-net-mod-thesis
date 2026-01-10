import torch
from archs_ucm import UCM_Net
from losses import GT_BceDiceLoss_FocalBoundary

model = UCM_Net(num_classes=1, input_channels=3, deep_supervision=True)
model.eval()

criterion = GT_BceDiceLoss_FocalBoundary()

x = torch.randn(2, 3, 256, 256)
target = torch.randint(0, 2, (2, 1, 256, 256)).float()

with torch.no_grad():
    outputs, final_output = model(x, inference_mode=False)
    loss_tuple = criterion(outputs, final_output, target)
    total_loss = loss_tuple[0]

print(f"Input shape: {x.shape}")
print(f"Output shape: {final_output.shape}")
print(f"Intermediate outputs: {len(outputs)}")
print(f"Total loss: {total_loss.item():.4f}")

total_params = sum(p.numel() for p in model.parameters())
print(f"\nTotal parameters: {total_params:,}")
print("\nModel + Loss integration test: SUCCESS")
print("Ready to train with GT_BceDiceLoss_FocalBoundary")
