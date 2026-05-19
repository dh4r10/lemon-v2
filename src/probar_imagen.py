"""
Uso: python src/probar_imagen.py <ruta_imagen>
"""
import sys
from pathlib import Path
from ultralytics import YOLO

MODEL_PATH = 'runs/detect/runs/lemon/entrenamiento_v3-5/weights/best.pt'

if len(sys.argv) < 2:
    print("Uso: python src/probar_imagen.py <ruta_imagen>")
    sys.exit(1)

img_path = Path(sys.argv[1])
if not img_path.exists():
    print(f"Imagen no encontrada: {img_path}")
    sys.exit(1)

model = YOLO(MODEL_PATH)
r = model(str(img_path), conf=0.4, verbose=False)[0]

boxes = r.boxes
es_malo = len(boxes) > 0

print(f"Imagen   : {img_path.name}")
print(f"Resultado: {'MALO' if es_malo else 'BUENO'}")
print(f"Defectos : {len(boxes)}")
if es_malo:
    for i, b in enumerate(boxes):
        print(f"  [{i+1}] conf={float(b.conf[0]):.2f}  bbox={[round(v) for v in b.xyxy[0].tolist()]}")
