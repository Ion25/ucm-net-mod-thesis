import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv('resultados/log_2.csv')

print("=" * 60)
print("ANALISIS: AG + CA + RM (300 EPOCAS)")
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
print("COMPARACION CON VERSIONES ANTERIORES")
print("=" * 60)

ag_only_dice = 0.9397
ag_only_iou = 0.8883
agca_dice = 0.9435
agca_iou = 0.8949

print(f"\nAG solo:            Dice={ag_only_dice:.4f}, IoU={ag_only_iou:.4f}")
print(f"AG + CA:            Dice={agca_dice:.4f}, IoU={agca_iou:.4f}")
print(f"AG + CA + RM:       Dice={df.loc[best_dice_idx, 'val_dice']:.4f}, IoU={df.loc[best_iou_idx, 'val_iou']:.4f}")

print(f"\nMejora AG+CA+RM vs AG+CA:")
print(f"  Dice: {(df.loc[best_dice_idx, 'val_dice'] - agca_dice)*100:+.2f}%")
print(f"  IoU:  {(df.loc[best_iou_idx, 'val_iou'] - agca_iou)*100:+.2f}%")

print(f"\nMejora AG+CA+RM vs AG solo:")
print(f"  Dice: {(df.loc[best_dice_idx, 'val_dice'] - ag_only_dice)*100:+.2f}%")
print(f"  IoU:  {(df.loc[best_iou_idx, 'val_iou'] - ag_only_iou)*100:+.2f}%")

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

if dice_trend > 0:
    print("\n  Estado: AUN MEJORANDO")
else:
    print("\n  Estado: DECRECIENDO / ESTABLE")

print("\n" + "=" * 60)
print("ULTIMAS 10 EPOCAS")
print("=" * 60)
print(df.tail(10)[['epoch', 'loss', 'val_loss', 'val_iou', 'val_dice']].to_string(index=False))

fig, axes = plt.subplots(2, 2, figsize=(15, 10))

axes[0, 0].plot(df['epoch'], df['val_dice'], label='AG+CA+RM', linewidth=2, color='blue')
axes[0, 0].axhline(y=baseline_dice, color='r', linestyle='--', label='Baseline', linewidth=2)
axes[0, 0].axhline(y=agca_dice, color='green', linestyle='--', label='AG+CA', linewidth=2)
axes[0, 0].axhline(y=ag_only_dice, color='orange', linestyle='--', label='AG solo', linewidth=2)
axes[0, 0].set_xlabel('Epoca')
axes[0, 0].set_ylabel('Dice Score')
axes[0, 0].set_title('Dice Score - Comparacion de Arquitecturas')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

axes[0, 1].plot(df['epoch'], df['val_iou'], label='AG+CA+RM', linewidth=2, color='blue')
axes[0, 1].axhline(y=baseline_iou, color='r', linestyle='--', label='Baseline', linewidth=2)
axes[0, 1].axhline(y=agca_iou, color='green', linestyle='--', label='AG+CA', linewidth=2)
axes[0, 1].axhline(y=ag_only_iou, color='orange', linestyle='--', label='AG solo', linewidth=2)
axes[0, 1].set_xlabel('Epoca')
axes[0, 1].set_ylabel('IoU Score')
axes[0, 1].set_title('IoU Score - Comparacion de Arquitecturas')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

axes[1, 0].plot(df['epoch'], df['loss'], label='Train Loss', linewidth=2)
axes[1, 0].plot(df['epoch'], df['val_loss'], label='Val Loss', linewidth=2)
axes[1, 0].set_xlabel('Epoca')
axes[1, 0].set_ylabel('Loss')
axes[1, 0].set_title('Training vs Validation Loss')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

window = 10
df['dice_smooth'] = df['val_dice'].rolling(window=window).mean()
df['iou_smooth'] = df['val_iou'].rolling(window=window).mean()
axes[1, 1].plot(df['epoch'], df['dice_smooth'], label='Dice (suavizado)', linewidth=2)
axes[1, 1].plot(df['epoch'], df['iou_smooth'], label='IoU (suavizado)', linewidth=2)
axes[1, 1].set_xlabel('Epoca')
axes[1, 1].set_ylabel('Score')
axes[1, 1].set_title(f'Metricas Suavizadas (ventana={window})')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('resultados/agca_rm_analysis_300ep.png', dpi=150, bbox_inches='tight')
print(f"\nGraficos guardados en: resultados/agca_rm_analysis_300ep.png")
