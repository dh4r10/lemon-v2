import cv2
import sys

url = sys.argv[1] if len(sys.argv) > 1 else "http://192.168.1.XX:8080/video"

cap = cv2.VideoCapture(url)
ret, frame = cap.read()

if ret:
    print(f"Conexion OK - Resolucion: {frame.shape[1]}x{frame.shape[0]}")
    cv2.imshow("Test camara", frame)
    cv2.waitKey(3000)
else:
    print("No se pudo conectar. Verifica la URL/IP del celular.")

cap.release()
cv2.destroyAllWindows()
