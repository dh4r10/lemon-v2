import csv
import sys
from datetime import datetime

import cv2
from ultralytics import YOLO

MODEL_PATH = 'runs/detect/runs/lemon/entrenamiento_v3-5/weights/best.pt'
DEFAULT_URL = "http://192.168.1.XX:8080/video"
CONF = 0.4

modelo = YOLO(MODEL_PATH)
url = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_URL
cap = cv2.VideoCapture(url)

if not cap.isOpened():
    print(f"No se pudo abrir camara: {url}")
    sys.exit(1)

csv_file = open('detecciones.csv', 'a', newline='')
writer = csv.writer(csv_file)

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Sin senal de camara")
            break

        resultados = modelo(frame, conf=CONF, verbose=False)[0]
        boxes = resultados.boxes
        es_malo = len(boxes) > 0

        color = (0, 0, 255) if es_malo else (0, 255, 0)
        n = len(boxes)
        label = f"MALO  ({n} defecto{'s' if n != 1 else ''})" if es_malo else "BUENO"

        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(frame, f"defecto {conf:.0%}", (x1, max(y1 - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        cv2.rectangle(frame, (0, 0), (frame.shape[1], 55), (0, 0, 0), -1)
        cv2.putText(frame, label, (15, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3)

        writer.writerow([datetime.now().isoformat(), "MALO" if es_malo else "BUENO", n])

        cv2.imshow("Detector de Limones", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            path = f"captura_{cv2.getTickCount()}.jpg"
            cv2.imwrite(path, frame)
            print(f"Captura: {path}")

finally:
    cap.release()
    csv_file.close()
    cv2.destroyAllWindows()
