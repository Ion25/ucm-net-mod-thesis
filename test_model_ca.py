import torch
from archs_ucm import UCM_Net

model = UCM_Net(num_classes=1, input_channels=3, deep_supervision=False)
model.eval()

x = torch.randn(1, 3, 256, 256)
with torch.no_grad():
    output = model(x, inference_mode=True)

print(f"Input shape: {x.shape}")
print(f"Output shape: {output.shape}")

total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"\nTotal parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")
print("\nModel compiled successfully with:")
print("  - Attention Gates (spatial) with GroupNorm")
print("  - Efficient Channel Attention (ECA)")
print("  - Skip Connection Enhancement (depthwise separable conv)")
print("  - Learnable skip fusion weights (alpha)")
print("  - Deep Supervision weights: [0.1, 0.2, 0.3, 0.4, 0.5]")

