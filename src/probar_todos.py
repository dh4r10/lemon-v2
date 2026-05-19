"""
Prueba todas las imagenes en examples/ y muestra resumen de aciertos.
Estructura:
  examples/good_lemon/       (amarillos buenos)
  examples/bad_lemon/        (amarillos malos)
  examples/good_lemon_green/ (verdes sanos)
  examples/bad_lemon_green/  (verdes con defectos)
"""
from pathlib import Path
from ultralytics import YOLO

MODEL_PATH = 'runs/detect/runs/lemon/entrenamiento_v3-5/weights/best.pt'

model = YOLO(MODEL_PATH)
resultados = []

CARPETAS = [
    ('good_lemon',       'good'),
    ('bad_lemon',        'bad'),
    ('good_lemon_green', 'good'),
    ('bad_lemon_green',  'bad'),
]

for carpeta, expected in CARPETAS:
    folder = Path(f'examples/{carpeta}')
    if not folder.exists():
        continue
    for img in sorted(p for ext in ('*.jpg', '*.png') for p in folder.glob(ext)):
        r = model(str(img), conf=0.4, verbose=False)[0]
        n_defectos = len(r.boxes)
        pred = 'bad' if n_defectos > 0 else 'good'
        ok = pred == expected
        resultados.append((img.name, carpeta, expected, pred, n_defectos, ok))

print(f"\n{'Imagen':<35} {'Carpeta':<22} {'Real':<6} {'Pred':<6} {'Defectos':<10} {'OK'}")
print("-" * 86)
for nombre, carpeta, real, pred, n, ok in resultados:
    tick = "V" if ok else "X"
    print(f"{nombre:<35} {carpeta:<22} {real:<6} {pred:<6} {n:<10} {tick}")

total = len(resultados)
if total == 0:
    print("Sin imagenes.")
else:
    correctos = sum(1 for *_, ok in resultados if ok)
    print("-" * 86)
    print(f"\nTotal: {correctos}/{total} correctos ({correctos/total:.0%})")
    for carpeta, _ in CARPETAS:
        grupo = [r for r in resultados if r[1] == carpeta]
        if grupo:
            ok_count = sum(1 for r in grupo if r[5])
            print(f"  {carpeta:<22}: {ok_count}/{len(grupo)} ({ok_count/len(grupo):.0%})")
