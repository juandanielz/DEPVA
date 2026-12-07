import os
os.environ["QT_QPA_PLATFORM"] = "xcb"

import time
import cv2
import numpy as np
from picamera2 import Picamera2
from ultralytics import YOLO

CLASES_RIESGO = [
    0,              # persona
    1, 2, 3, 5, 7,  # bicicleta, auto, moto, bus, camión
    10, 11,         # hidrante, señal
    15, 16,         # gato, perro
    24, 25, 28,     # mochila, paraguas, maleta
    56, 57, 58, 60  # silla, sofá, maceta, mesa
]

ETIQUETAS_ES = {
    0: "persona", 1: "bicicleta", 2: "auto", 3: "moto",
    5: "autobús", 7: "camión", 10: "hidrante", 11: "señal",
    15: "gato", 16: "perro", 24: "mochila", 25: "paraguas",
    28: "maleta", 56: "silla", 57: "sofá", 58: "maceta", 60: "mesa"
}

ANCHO, ALTO = 640, 480
AREA_TOTAL = ANCHO * ALTO
COOLDOWN_SEG = 2.5
ultimo_aviso = {}

GAMMA = 1.15
TABLA_GAMMA = np.array([((i / 255.0) ** (1.0 / GAMMA)) * 255 for i in range(256)], dtype="uint8")
CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

def mejorar_iluminacion(frame_rgb):
    suave = cv2.LUT(frame_rgb, TABLA_GAMMA)
    lab = cv2.cvtColor(suave, cv2.COLOR_RGB2LAB)
    l_canal, a_canal, b_canal = cv2.split(lab)
    l_ecualizado = CLAHE.apply(l_canal)
    lab_mejorado = cv2.merge((l_ecualizado, a_canal, b_canal))
    return cv2.cvtColor(lab_mejorado, cv2.COLOR_LAB2RGB)

def obtener_zona(cx):
    if cx < ANCHO * 0.35:
        return "a la izquierda"
    elif cx > ANCHO * 0.65:
        return "a la derecha"
    return "al frente"

model = YOLO("yolo11n.pt")
picam2 = Picamera2()
picam2.configure(picam2.create_preview_configuration(main={"format": "RGB888", "size": (ANCHO, ALTO)}))
picam2.start()

usar_filtro = True
print("Controles: [f] activar/desactivar filtro de luz | [q] salir")

while True:
    frame = picam2.capture_array()
    entrada = mejorar_iluminacion(frame) if usar_filtro else frame

    results = model.predict(
        source=entrada,
        imgsz=320,
        conf=0.55,
        classes=CLASES_RIESGO,
        verbose=False,
    )

    ahora = time.time()
    annotated = results[0].plot()
    estado_txt = "Filtro Luz: ON" if usar_filtro else "Filtro Luz: OFF"
    cv2.putText(annotated, estado_txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        cx = (x1 + x2) / 2
        ratio_area = ((x2 - x1) * (y2 - y1)) / AREA_TOTAL

        if ratio_area >= 0.08:
            zona = obtener_zona(cx)
            nombre = ETIQUETAS_ES.get(cls_id, "obstáculo")
            clave = f"{nombre}_{zona}"

            if ahora - ultimo_aviso.get(clave, 0) > COOLDOWN_SEG:
                ultimo_aviso[clave] = ahora
                urgencia = "MUY CERCA" if ratio_area >= 0.22 else "cerca"
                print(f"[ALERTA] {nombre.capitalize()} {zona} ({urgencia})")

    cv2.imshow("DEPVA - Navegacion", annotated)
    tecla = cv2.waitKey(1) & 0xFF
    if tecla == ord("q"):
        break
    elif tecla == ord("f"):
        usar_filtro = not usar_filtro

cv2.destroyAllWindows()
picam2.stop()
