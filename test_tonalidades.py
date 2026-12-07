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

def tabla_gamma(gamma):
    return np.array([((i / 255.0) ** (1.0 / gamma)) * 255 for i in range(256)], dtype="uint8")

LUT_SOMBRAS = tabla_gamma(1.45)
LUT_BRILLOS = tabla_gamma(0.85)
CLAHE_MEDIO = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
CLAHE_SUAVE = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8))

def aplicar_tonalidad(frame_rgb, modo):
    if modo == "1":
        return frame_rgb, "1: Original"

    if modo == "2":
        # Levanta sombras + CLAHE en canal L
        suave = cv2.LUT(frame_rgb, LUT_SOMBRAS)
        lab = cv2.cvtColor(suave, cv2.COLOR_RGB2LAB)
        l_c, a_c, b_c = cv2.split(lab)
        l_c = CLAHE_MEDIO.apply(l_c)
        return cv2.cvtColor(cv2.merge((l_c, a_c, b_c)), cv2.COLOR_LAB2RGB), "2: Sombras + CLAHE"

    if modo == "3":
        # Reduce luces fuertes + contraste suave
        osc = cv2.LUT(frame_rgb, LUT_BRILLOS)
        lab = cv2.cvtColor(osc, cv2.COLOR_RGB2LAB)
        l_c, a_c, b_c = cv2.split(lab)
        l_c = CLAHE_SUAVE.apply(l_c)
        return cv2.cvtColor(cv2.merge((l_c, a_c, b_c)), cv2.COLOR_LAB2RGB), "3: Anti-reflejo"

    if modo == "4":
        # Escala de grises ecualizada convertida de vuelta a 3 canales RGB
        gris = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
        eq = CLAHE_MEDIO.apply(gris)
        return cv2.cvtColor(eq, cv2.COLOR_GRAY2RGB), "4: Gris ecualizado"

    if modo == "5":
        # Tono cálido controlado (sube R, baja B levemente) + sombras suaves
        calido = frame_rgb.astype(np.float32)
        calido[:, :, 0] = np.clip(calido[:, :, 0] * 1.12, 0, 255)  # R
        calido[:, :, 2] = np.clip(calido[:, :, 2] * 0.90, 0, 255)  # B
        calido = cv2.LUT(calido.astype(np.uint8), LUT_SOMBRAS)
        return calido, "5: Calido + Sombras"

    return frame_rgb, "1: Original"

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

modo_actual = "2"
conf_actual = 0.27
print("Teclas: [1-5] cambiar tonalidad | [ / ] bajar/subir conf | [q] salir")

while True:
    frame = picam2.capture_array()
    entrada, nombre_modo = aplicar_tonalidad(frame, modo_actual)

    results = model.predict(
        source=entrada,
        imgsz=320,
        conf=conf_actual,
        classes=CLASES_RIESGO,
        verbose=False,
    )

    ahora = time.time()
    annotated = results[0].plot()
    info = f"{nombre_modo} | conf:{conf_actual:.2f} | det:{len(results[0].boxes)}"
    cv2.putText(annotated, info, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        cx = (x1 + x2) / 2
        ratio_area = ((x2 - x1) * (y2 - y1)) / AREA_TOTAL

        if ratio_area >= 0.06:
            zona = obtener_zona(cx)
            nombre = ETIQUETAS_ES.get(cls_id, "obstáculo")
            clave = f"{nombre}_{zona}"

            if ahora - ultimo_aviso.get(clave, 0) > COOLDOWN_SEG:
                ultimo_aviso[clave] = ahora
                urgencia = "MUY CERCA" if ratio_area >= 0.22 else "cerca"
                print(f"[ALERTA] {nombre.capitalize()} {zona} ({urgencia}, conf={conf:.2f})")

    cv2.imshow("DEPVA - Test Tonalidades", annotated)
    tecla = cv2.waitKey(1) & 0xFF
    if tecla == ord("q"):
        break
    elif tecla in (ord("1"), ord("2"), ord("3"), ord("4"), ord("5")):
        modo_actual = chr(tecla)
    elif tecla == ord("["):
        conf_actual = max(0.15, round(conf_actual - 0.05, 2))
    elif tecla == ord("]"):
        conf_actual = min(0.85, round(conf_actual + 0.05, 2))

cv2.destroyAllWindows()
picam2.stop()
