# Plan de Proyecto: Detección de Limones Buenos y Malos con IA

## Objetivo del Proyecto

Detectar defectos en limones en tiempo real (vía cámara del celular):

- **MALO** → modelo detecta al menos un defecto visible (bbox)
- **BUENO** → modelo no detecta ningún defecto (por omisión)

**Insight clave:** un limón verde sano es BUENO. Un limón verde con moho/mancha es MALO. El color no determina calidad — los defectos sí. Un limón verde que se malogra primero se amarilla y luego desarrolla defectos físicos iguales a los de uno amarillo.

**Insight mAP@50 vs uso real:** mAP@50 mide localización exacta de cada bbox (IoU > 0.50). Para clasificar BUENO/MALO por imagen basta con `len(boxes) > 0`. Un mAP@50 de 0.36 no equivale a 36% de acierto BUENO/MALO — la métrica real es acierto por imagen, medida con `probar_todos.py`.

---

## Stack Tecnológico

- Python 3.11
- Ultralytics YOLO26n (detección de objetos, 1 clase: `defecto`)
- OpenCV (video en tiempo real)
- PyTorch 2.6.0+cu124 (GPU local: RTX 2060 6.4GB)
- Colab T4 (entrenamiento principal)
- Dataset: SoftwareMill lemon-dataset (2690 imágenes, MIT)

---

## Enfoque Correcto: Detección de Defectos (1 clase)

**Por qué NO clasificación (bueno/malo):**

- Dataset tiene 2603 malos vs 87 buenos → imbalance extremo
- Clasificación aprendió "verde = malo" porque `greening` era defecto
- Modelo v2 clasificaba limones verdes sanos como malos

**Por qué SÍ detección de defectos:**

- Dataset tiene bbox reales de defectos: `mould`, `blemish`, `gangrene`, `illness`, `dark_style_remains`, `artifact`, `greening`
- 87 imágenes sin defectos = backgrounds naturales (sin label) → YOLO los maneja nativamente
- Inferencia: `len(boxes) > 0` → MALO | `len(boxes) == 0` → BUENO
- Verde sano sin defectos en dataset → 0 boxes → BUENO automáticamente

---

## Estructura del Proyecto

```
lemon-ai-v2/
├── venv/                          # Python 3.11, PyTorch cu124
├── lemon-dataset/                 # Dataset original SoftwareMill
│   └── data/lemon-dataset/
│       ├── images/                # 2690 imágenes 1056x1056
│       └── annotations/instances_default.json
├── dataset_yolo/                  # Dataset convertido (detección)
│   ├── images/train/ (2152)
│   ├── images/val/   (538)
│   ├── labels/train/ (txt YOLO)
│   └── labels/val/
├── examples/
│   ├── good_lemon/       (10 amarillos buenos)
│   ├── bad_lemon/        (10 amarillos malos)
│   ├── good_lemon_green/ (4 verdes sanos, Wikimedia)
│   └── bad_lemon_green/  (5 verdes con mold/rot, Wikimedia, jpg+png)
├── runs/
│   └── detect/runs/lemon/entrenamiento_v3-5/weights/best.pt  ← local (mAP=0.22)
├── src/
│   ├── convertir_dataset.py   # COCO → YOLO detección 1 clase
│   ├── entrenar.py            # Entrena yolo26n.pt, auto GPU/CPU
│   ├── validar.py             # mAP50, P, R
│   ├── test_camara.py         # Verifica stream celular
│   ├── detectar_limones.py    # Detección en tiempo real (v3 detection)
│   ├── probar_imagen.py       # Prueba 1 imagen por ruta (v3 detection)
│   └── probar_todos.py        # Prueba carpeta examples/ (v3 detection, jpg+png)
├── dataset.yaml               # nc=1, names: defecto
├── requirements.txt
├── lemon-dataset.zip          # dataset_yolo/ comprimido para Colab
└── colab_entrenar.ipynb       # Notebook Colab (GPU T4)
```

**Modelo activo (pendiente descarga):**
`Google Drive → lemon_runs/entrenamiento_v4-2/weights/best.pt`
→ copiar a `runs/detect/runs/lemon/entrenamiento_v4-2/weights/best.pt`
→ actualizar `MODEL_PATH` en todos los scripts src/

---

## Estado Actual

| Versión | Enfoque | Estado | Resultado |
|---------|---------|--------|-----------|
| v1 | Clasificación (imbalanced) | Cancelado | Siempre predecía "malo" |
| v2 | Clasificación (oversample 30x) | Completo | 97% malos / 65% buenos. Verde falla |
| v3 | Detección defectos (local RTX 2060) | Completo (24 épocas, patience paró) | mAP@50=0.22 |
| **v4** | **Detección defectos (Colab T4)** | **Completo (150 épocas)** | **mAP@50=0.358** |

### Progreso v4 (Colab T4, batch=32, imgsz=640, epochs=150, patience=30)

Run: `entrenamiento_v4-2` en Google Drive → `lemon_runs/entrenamiento_v4-2/`

| Época | mAP@50 | Precision | Recall |
|-------|--------|-----------|--------|
| 1 | 0.063 | 0.012 | 0.270 |
| 17 | 0.211 | 0.347 | 0.267 |
| 37 | 0.250 | 0.385 | 0.295 |
| 58 | 0.285 | 0.408 | 0.331 |
| 75 | 0.297 | 0.420 | 0.329 |
| 93 | 0.325 | 0.439 | 0.356 |
| 101 | 0.337 | 0.444 | 0.364 |
| 110 | 0.346 | 0.470 | 0.373 |
| 117 | 0.354 | 0.473 | 0.377 |
| 120 | 0.355 | 0.471 | 0.376 |
| **124** | **0.358** | **0.484** | **0.376** |
| 125 | 0.354 | 0.478 | 0.374 |

---

## Próximos Pasos Inmediatos

1. **Descargar best.pt** de Google Drive:
   `lemon_runs/entrenamiento_v4-2/weights/best.pt`

2. **Copiarlo localmente:**
   ```
   runs/detect/runs/lemon/entrenamiento_v4-2/weights/best.pt
   ```

3. **Actualizar MODEL_PATH** en los 3 scripts:
   ```python
   MODEL_PATH = 'runs/detect/runs/lemon/entrenamiento_v4-2/weights/best.pt'
   ```
   Archivos: `src/probar_imagen.py`, `src/probar_todos.py`, `src/detectar_limones.py`, `src/validar.py`

4. **Probar acierto real BUENO/MALO:**
   ```powershell
   .\venv\Scripts\python.exe src\probar_todos.py
   ```
   Métrica que importa: % correcto por carpeta, especialmente `good_lemon_green`.

5. **Probar cámara en tiempo real:**
   ```powershell
   .\venv\Scripts\python.exe src\detectar_limones.py http://TU_IP:8080/video
   ```

---

## Comandos Principales

```powershell
# Convertir dataset
.\venv\Scripts\python.exe src\convertir_dataset.py

# Entrenar local (auto-detecta GPU)
.\venv\Scripts\python.exe src\entrenar.py

# Validar métricas del modelo
.\venv\Scripts\python.exe src\validar.py

# Probar una imagen
.\venv\Scripts\python.exe src\probar_imagen.py examples\bad_lemon\0003_F_H_135_C.jpg

# Probar todas las de examples/
.\venv\Scripts\python.exe src\probar_todos.py

# Detección en tiempo real (celular)
.\venv\Scripts\python.exe src\detectar_limones.py http://TU_IP:8080/video
```

---

## Lógica de Inferencia

```python
resultados = modelo(frame, conf=0.4)
boxes = resultados[0].boxes
es_malo = len(boxes) > 0   # defecto detectado = MALO
```

Threshold `conf=0.4` ajustable:

- Más alto (0.6+) → menos falsos positivos, puede perder defectos leves
- Más bajo (0.3) → más sensible, más falsos positivos

---

## Mejoras Futuras

### Para mejorar generalización a limones verdes

Fotografiar 100-200 limones propios (verdes y amarillos, buenos y malos) → anotar en Roboflow (drag & drop, gratis) → exportar YOLOv8 → reentrenar mezclado con dataset SoftwareMill.

### Roadmap largo plazo

1. Detección de tipo de defecto específico (no solo bueno/malo)
2. Conteo automático en línea de producción
3. API REST con FastAPI
4. Exportar a TFLite para Android / CoreML para iPhone
5. Dashboard web con estadísticas en tiempo real

---

## Dataset

**SoftwareMill lemon-dataset** — MIT License

- 2690 imágenes 1056x1056px, fondo negro, laboratorio
- Defectos anotados: mould, blemish, gangrene, greening, dark_style_remains, illness, artifact
- 87 imágenes sin defectos (buenos)
- https://github.com/softwaremill/lemon-dataset

**Limitación conocida:** fondo negro de laboratorio. Rendimiento en entornos reales mejora añadiendo fotos propias.
