from ultralytics import YOLO
import torch

device = 0 if torch.cuda.is_available() else 'cpu'
print(f"Device: {'GPU - ' + torch.cuda.get_device_name(0) if device == 0 else 'CPU'}")

modelo = YOLO('yolo26n.pt')

modelo.train(
    data='dataset.yaml',
    epochs=80,
    imgsz=640,
    batch=16 if device == 0 else 8,   # 6GB VRAM aguanta batch=16 a 640px
    device=device,
    patience=15,
    project='runs/lemon',
    name='entrenamiento_v3',
    save=True,
    plots=True,
    workers=0,          # Windows multiprocessing fix
    degrees=15,
    flipud=0.3,
    fliplr=0.5,
    hsv_h=0.02,
    hsv_s=0.5,
    hsv_v=0.3,
)

print("Entrenamiento completo.")
print("Modelo: runs/detect/runs/lemon/entrenamiento_v3/weights/best.pt")
