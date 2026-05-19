from ultralytics import YOLO

model = YOLO('runs/detect/runs/lemon/entrenamiento_v3-5/weights/best.pt')
metricas = model.val()

print(f"mAP@50:    {metricas.box.map50:.3f}")
print(f"mAP@50-95: {metricas.box.map:.3f}")
print(f"Precision: {metricas.box.mp:.3f}")
print(f"Recall:    {metricas.box.mr:.3f}")
