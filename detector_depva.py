import os
os.environ["QT_QPA_PLATFORM"] = "xcb"

import subprocess
import sys
import time
import cv2
import numpy as np
from picamera2 import Picamera2
from ultralytics import YOLO
from calibracion_utils import CalibracionCamara

CLASES_RIESGO = [
    0,               # persona
    1, 2, 3, 5, 7,   # bicicleta, auto, moto, bus, camión
    56,              # silla
]

ETIQUETAS_ES = {
    0: "persona",
    1: "bicicleta",
    2: "auto",
    3: "moto",
    5: "bus",
    7: "camión",
    56: "silla",
}

ALTURAS_CLASE_M = {
    0: 1.65,
    1: 1.05,
    2: 1.45,
    3: 1.15,
    5: 3.00,
    7: 3.20,
    56: 0.85,
}
ALTURA_DEFAULT_M = 1.00

ANCHO, ALTO = 640, 480
AREA_TOTAL = ANCHO * ALTO
RATIO_AREA_MIN = 0.08
RATIO_MUY_CERCA = 0.22
COOLDOWN_SEG = 2.5

RUTA_SCRIPT_CALIB = os.path.expanduser("~/depva/calibracion/calibrar_ov5647.py")
RUTA_NPZ_CALIB = os.path.expanduser("~/depva/calibracion/calibracion_ov5647.npz")

ultimo_aviso = {}
usar_filtro = True
modo_filtro = "2"
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

# Tabla gamma precalculada (gamma < 1 aclara sombras con poca luz)
GAMMA = 0.75
TABLA_GAMMA = np.array(
    [((i / 255.0) ** GAMMA) * 255 for i in range(256)], dtype=np.uint8
)

NOMBRES_FILTRO = {
    "1": "1:Original",
    "2": "2:CLAHE-LAB",
    "3": "3:Eq-Gris",
    "4": "4:Gamma",
    "5": "5:Nitidez",
}


def aplicar_filtro(frame_rgb, modo):
    if modo == "1":
        return frame_rgb
    elif modo == "2":
        lab = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2LAB)
        l_canal, a_canal, b_canal = cv2.split(lab)
        l_eq = clahe.apply(l_canal)
        return cv2.cvtColor(cv2.merge((l_eq, a_canal, b_canal)), cv2.COLOR_LAB2RGB)
    elif modo == "3":
        gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
        eq = cv2.equalizeHist(gray)
        return cv2.cvtColor(eq, cv2.COLOR_GRAY2RGB)
    elif modo == "4":
        return cv2.LUT(frame_rgb, TABLA_GAMMA)
    elif modo == "5":
        blur = cv2.GaussianBlur(frame_rgb, (0, 0), 1.5)
        return cv2.addWeighted(frame_rgb, 1.5, blur, -0.5, 0)
    return frame_rgb


def obtener_zona(cx):
    if cx < ANCHO * 0.35:
        return "a la izquierda"
    elif cx > ANCHO * 0.65:
        return "a la derecha"
    return "al frente"


cal = CalibracionCamara(RUTA_NPZ_CALIB)
model = YOLO("yolo11n.pt")
picam2 = Picamera2()
picam2.configure(
    picam2.create_preview_configuration(main={"format": "RGB888", "size": (ANCHO, ALTO)})
)
picam2.start()


def recalibrar_y_recargar():
    global cal, picam2
    print("\n[CALIBRACION] Liberando camara para calibrar tablero de ajedrez...")
    cv2.destroyAllWindows()
    try:
        picam2.stop()
    except Exception:
        pass
    try:
        picam2.close()
    except Exception:
        pass
    time.sleep(0.5)

    subprocess.run([sys.executable, RUTA_SCRIPT_CALIB], check=False)

    picam2 = Picamera2()
    picam2.configure(
        picam2.create_preview_configuration(main={"format": "RGB888", "size": (ANCHO, ALTO)})
    )
    picam2.start()
    cal = CalibracionCamara(RUTA_NPZ_CALIB)
    print(f"[CALIBRACION] Recargada. fy={cal.fy:.2f} | error={cal.error}")


print("Controles: [1-5] filtros | [f] ON/OFF filtro | [k] calibrar tablero | [q] salir")

try:
    while True:
        frame = picam2.capture_array()
        modo_activo = modo_filtro if usar_filtro else "1"
        entrada = aplicar_filtro(frame, modo_activo)

        results = model.predict(
            source=entrada,
            imgsz=320,
            conf=0.40,
            classes=CLASES_RIESGO,
            verbose=False,
        )

        ahora = time.time()
        annotated = results[0].plot()

        nombre_filtro = NOMBRES_FILTRO.get(modo_filtro, modo_filtro)
        estado_txt = f"Filtro: {nombre_filtro} ({'ON' if usar_filtro else 'OFF'}) | [1-5] [K]"
        cv2.putText(
            annotated,
            estado_txt,
            (12, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
        )

        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cx = (x1 + x2) / 2
            ratio_area = ((x2 - x1) * (y2 - y1)) / AREA_TOTAL

            if ratio_area >= RATIO_AREA_MIN:
                zona = obtener_zona(cx)
                nombre = ETIQUETAS_ES.get(cls_id, "obstáculo")
                clave = f"{nombre}_{zona}"

                altura_m = ALTURAS_CLASE_M.get(cls_id, ALTURA_DEFAULT_M)
                distancia_m = cal.estimar_distancia_altura(x1, y1, x2, y2, altura_m)
                dist_txt = f" ~{distancia_m:.2f}m" if distancia_m is not None else ""

                cv2.putText(
                    annotated,
                    f"{nombre} {zona}{dist_txt}",
                    (int(x1), max(45, int(y1) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    2,
                )

                if ahora - ultimo_aviso.get(clave, 0) > COOLDOWN_SEG:
                    ultimo_aviso[clave] = ahora
                    urgencia = "MUY CERCA" if ratio_area >= RATIO_MUY_CERCA else "cerca"
                    print(f"[ALERTA] {nombre.capitalize()} {zona} ({urgencia}){dist_txt}")

        cv2.imshow("DEPVA Navegacion", annotated)
        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord("q"):
            break
        elif tecla in (ord("1"), ord("2"), ord("3"), ord("4"), ord("5")):
            modo_filtro = chr(tecla)
            usar_filtro = True
            print(f"[FILTRO] Modo cambiado a {NOMBRES_FILTRO[modo_filtro]}")
        elif tecla == ord("f"):
            usar_filtro = not usar_filtro
            print(f"[FILTRO] Filtro: {'ON' if usar_filtro else 'OFF'}")
        elif tecla == ord("k"):
            recalibrar_y_recargar()
finally:
    cv2.destroyAllWindows()
    picam2.stop()
