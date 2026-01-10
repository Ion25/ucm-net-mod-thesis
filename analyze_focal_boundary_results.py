import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv('resultados/log_3.csv')

print("=" * 60)
print("ANALISIS: AG + CA + Focal + Boundary (300 EPOCAS)")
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

diff_dice = (df.loc[best_dice_idx, 'val_dice'] - baseline_dice) * 100
diff_iou = (df.loc[best_iou_idx, 'val_iou'] - baseline_iou) * 100

print(f"\nDiferencia vs Baseline:")
print(f"  Dice: {diff_dice:+.2f}%")
print(f"  IoU:  {diff_iou:+.2f}%")

print("\n" + "=" * 60)
print("COMPARACION DE TODAS LAS CONFIGURACIONES")
print("=" * 60)

ag_only_dice = 0.9397
ag_only_iou = 0.8883
agca_dice = 0.9435
agca_iou = 0.8949
agca_rm_dice = 0.9403
agca_rm_iou = 0.8891
agca_fb_dice = df.loc[best_dice_idx, 'val_dice']
agca_fb_iou = df.loc[best_iou_idx, 'val_iou']

print(f"\n1. AG solo:                Dice={ag_only_dice:.4f}, IoU={ag_only_iou:.4f}")
print(f"2. AG + CA:                Dice={agca_dice:.4f}, IoU={agca_iou:.4f} ✓ MEJOR")
print(f"3. AG + CA + RM:           Dice={agca_rm_dice:.4f}, IoU={agca_rm_iou:.4f}")
print(f"4. AG + CA + Focal+Bound:  Dice={agca_fb_dice:.4f}, IoU={agca_fb_iou:.4f}")

print(f"\nDiferencia Focal+Boundary vs AG+CA:")
print(f"  Dice: {(agca_fb_dice - agca_dice)*100:+.2f}%")
print(f"  IoU:  {(agca_fb_iou - agca_iou)*100:+.2f}%")

print("\n" + "=" * 60)
print("ANALISIS POR FASES")
print("=" * 60)

phases = [
    (0, 99, "Fase 1 (0-99)"),
    (100, 199, "Fase 2 (100-199)"),
    (200, 299, "Fase 3 (200-299)")
]

for start, end, label in phases:
    phase_df = df.iloc[start:end+1]
    print(f"\n{label}:")
    print(f"  Dice: {phase_df['val_dice'].min():.4f} -> {phase_df['val_dice'].max():.4f} (ganancia: {(phase_df['val_dice'].max()-phase_df['val_dice'].min())*100:.2f}%)")
    print(f"  IoU:  {phase_df['val_iou'].min():.4f} -> {phase_df['val_iou'].max():.4f} (ganancia: {(phase_df['val_iou'].max()-phase_df['val_iou'].min())*100:.2f}%)")

print("\n" + "=" * 60)
print("ULTIMAS 20 EPOCAS - ANALISIS DE TENDENCIA")
print("=" * 60)

last_20 = df.tail(20)
dice_trend = np.polyfit(range(20), last_20['val_dice'].values, 1)[0]
iou_trend = np.polyfit(range(20), last_20['val_iou'].values, 1)[0]

print(f"\nTendencia lineal (ultimas 20 epocas):")
print(f"  Dice: {dice_trend:+.6f} por epoca ({dice_trend*100:+.4f}%)")
print(f"  IoU:  {iou_trend:+.6f} por epoca ({iou_trend*100:+.4f}%)")

print("\n" + "=" * 60)
print("CONCLUSION")
print("=" * 60)
print("\nFocal + Boundary Loss NO mejora el rendimiento.")
print("La mejor configuracion sigue siendo: AG + CA (sin loss adicional)")
print(f"Mejor resultado: Dice={agca_dice:.4f} ({agca_dice*100:.2f}%)")
print(f"Gap vs baseline: {(agca_dice - baseline_dice)*100:+.2f}%")

print("\n" + "=" * 60)
print("ULTIMAS 10 EPOCAS")
print("=" * 60)
print(df.tail(10)[['epoch', 'loss', 'val_loss', 'val_iou', 'val_dice']].to_string(index=False))
