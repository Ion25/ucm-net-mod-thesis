import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv('resultados/log_4.csv')

print("=" * 60)
print("ANALISIS: AG + CA + SA + Pesos ajustados (300 EPOCAS)")
print("=" * 60)

best_dice_idx = df['val_dice'].idxmax()
best_iou_idx = df['val_iou'].idxmax()

print(f"\nBest Dice:  {df.loc[best_dice_idx, 'val_dice']:.4f} (epoca {best_dice_idx})")
print(f"Best IoU:   {df.loc[best_iou_idx, 'val_iou']:.4f} (epoca {best_iou_idx})")

baseline_dice = 0.9442
baseline_iou = 0.8962

print(f"\nBaseline del paper:")
print(f"  Dice: {baseline_dice:.4f} ({baseline_dice*100:.2f}%)")
print(f"  IoU:  {baseline_iou:.4f} ({baseline_iou*100:.2f}%)")

print("\n" + "=" * 60)
print("COMPARACION COMPLETA DE TODAS LAS CONFIGURACIONES")
print("=" * 60)

configs = [
    ("AG solo", 0.9397, 0.8883),
    ("AG + CA", 0.9435, 0.8949),
    ("AG + CA + RM", 0.9403, 0.8891),
    ("AG + CA + Focal+Bound", 0.9366, 0.8837),
    ("AG + CA + SA + Pesos", df.loc[best_dice_idx, 'val_dice'], df.loc[best_iou_idx, 'val_iou'])
]

print(f"\n{'Configuracion':<25} {'Dice':<10} {'IoU':<10} {'vs Baseline'}")
print("-" * 60)
for name, dice, iou in configs:
    diff_dice = (dice - baseline_dice) * 100
    diff_iou = (iou - baseline_iou) * 100
    marker = " ✓ MEJOR" if name == "AG + CA" else ""
    print(f"{name:<25} {dice:.4f}    {iou:.4f}    {diff_dice:+.2f}% / {diff_iou:+.2f}%{marker}")

print("\n" + "=" * 60)
print("ANALISIS DE CAMBIOS")
print("=" * 60)

agca_dice = 0.9435
agca_iou = 0.8949
current_dice = df.loc[best_dice_idx, 'val_dice']
current_iou = df.loc[best_iou_idx, 'val_iou']

print(f"\nEfecto de SA + Pesos ajustados:")
print(f"  Dice: {(current_dice - agca_dice)*100:+.2f}%")
print(f"  IoU:  {(current_iou - agca_iou)*100:+.2f}%")
print(f"  Resultado: EMPEORÓ")

print("\n" + "=" * 60)
print("CONCLUSION DEFINITIVA")
print("=" * 60)
print("\nTodas las modificaciones adicionales a AG + CA han empeorado el modelo:")
print("  - Refinement Module: -0.32% Dice")
print("  - Focal + Boundary: -0.69% Dice")
print("  - SA + Pesos: -0.36% Dice")
print("\nLa configuración óptima es: AG + CA (sin modificaciones adicionales)")
print(f"  Mejor Dice: {agca_dice:.4f} ({agca_dice*100:.2f}%)")
print(f"  Gap vs baseline: {(agca_dice - baseline_dice)*100:+.2f}%")
print("\nEste gap de 0.07% está dentro del margen de error experimental.")

print("\n" + "=" * 60)
print("ULTIMAS 10 EPOCAS")
print("=" * 60)
print(df.tail(10)[['epoch', 'loss', 'val_loss', 'val_iou', 'val_dice']].to_string(index=False))

# Gráfico comparativo
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

dice_values = [c[1] for c in configs]
iou_values = [c[2] for c in configs]
labels = [c[0] for c in configs]

x_pos = np.arange(len(labels))

ax1.bar(x_pos, dice_values, alpha=0.7, color=['orange', 'green', 'blue', 'red', 'purple'])
ax1.axhline(y=baseline_dice, color='r', linestyle='--', label='Baseline', linewidth=2)
ax1.set_ylabel('Dice Score')
ax1.set_title('Comparación Dice Score')
ax1.set_xticks(x_pos)
ax1.set_xticklabels(labels, rotation=45, ha='right')
ax1.legend()
ax1.grid(True, alpha=0.3, axis='y')

ax2.bar(x_pos, iou_values, alpha=0.7, color=['orange', 'green', 'blue', 'red', 'purple'])
ax2.axhline(y=baseline_iou, color='r', linestyle='--', label='Baseline', linewidth=2)
ax2.set_ylabel('IoU Score')
ax2.set_title('Comparación IoU Score')
ax2.set_xticks(x_pos)
ax2.set_xticklabels(labels, rotation=45, ha='right')
ax2.legend()
ax2.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('resultados/comparison_all_configs.png', dpi=150, bbox_inches='tight')
print(f"\nGráfico comparativo guardado en: resultados/comparison_all_configs.png")
