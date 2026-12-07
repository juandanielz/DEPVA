import os
os.environ["QT_QPA_PLATFORM"] = "xcb"

import time
import cv2
from picamera2 import Picamera2
from ultralytics import YOLO
from calibracion_utils import CalibracionCamara

# Clases de COCO con mayor riesgo de colisión o tropiezo en desplazamiento
CLASES_RIESGO = [
    0,          # persona
    1, 2, 3, 5, 7,  # bicicleta, auto, moto, bus, camión
]

# Altura promedio aproximada en metros para estimar distancia por bounding box
ALTURAS_CLASE_M = {
    0: 1.65,   # persona
    1: 1.05,   # bicicleta
    2: 1.45,   # auto
    3: 1.15,   # moto
    5: 3.00,   # bus
    7: 3.20,   # camión
}
ALTURA_DEFAULT_M = 1.00

ANCHO, ALTO = 640, 480
AREA_TOTAL = ANCHO * ALTO
COOLDOWN_SEG = 2.5
ultimo_aviso = {}

cal = CalibracionCamara()
model = YOLO("yolo11n.pt")
picam2 = Picamera2()
picam2.configure(picam2.create_preview_configuration(main={"format": "RGB888", "size": (ANCHO, ALTO)}))
picam2.start()


def obtener_zona(cx):
    if cx < ANCHO / 3:
        return "a la izquierda"
    elif cx > (2 * ANCHO) / 3:
        return "a la derecha"
    return "al frente"


while True:
    frame = picam2.capture_array()
    results = model.predict(
        source=frame,
        imgsz=320,
        conf=0.55,
        classes=CLASES_RIESGO,
        verbose=False,
    )

    ahora = time.time()
    annotated = results[0].plot()

    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        cx = (x1 + x2) / 2
        ratio_area = ((x2 - x1) * (y2 - y1)) / AREA_TOTAL

        altura_m = ALTURAS_CLASE_M.get(cls_id, ALTURA_DEFAULT_M)
        distancia_m = cal.estimar_distancia_altura(x1, y1, x2, y2, altura_m)

        # Filtrar solo objetos lo suficientemente grandes (cercanos) para ser riesgo de choque
        if ratio_area >= 0.08:
            zona = obtener_zona(cx)
            etiqueta_dist = f"{distancia_m:.2f}m" if distancia_m is not None else "N/A"
            cv2.putText(
                annotated,
                f"cls:{cls_id} {zona} {etiqueta_dist}",
                (int(x1), max(20, int(y1) - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2,
            )

    cv2.imshow("DEPVA Detector", annotated)
    if (cv2.waitKey(1) & 0xFF) == ord("q"):
        break

picam2.stop()
cv2.destroyAllWindows()
