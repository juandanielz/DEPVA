import os
import cv2
import numpy as np
from picamera2 import Picamera2

CHECKERBOARD = (8, 6)
SQUARE_SIZE = 0.025
BASE_DIR = os.path.expanduser("~/depva/calibracion")
SALIDA_NPZ = os.path.join(BASE_DIR, "calibracion_ov5647.npz")
FOTOS_DIR = os.path.join(BASE_DIR, "capturas")
os.makedirs(FOTOS_DIR, exist_ok=True)

objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
objp *= SQUARE_SIZE

objpoints = []
imgpoints = []

picam2 = Picamera2()
config = picam2.create_preview_configuration(main={"size": (640, 480), "format": "RGB888"})
picam2.configure(config)
picam2.start()

criterio = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
capturas = 0

print("ESPACIO: capturar | C: calibrar y guardar | Q: salir")

while True:
    frame = picam2.capture_array()
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    vista = frame.copy()

    ok, esquinas = cv2.findChessboardCorners(
        gray,
        CHECKERBOARD,
        cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK + cv2.CALIB_CB_NORMALIZE_IMAGE,
    )

    if ok:
        esquinas_finas = cv2.cornerSubPix(gray, esquinas, (11, 11), (-1, -1), criterio)
        cv2.drawChessboardCorners(vista, CHECKERBOARD, esquinas_finas, ok)
        texto = f"DETECTADO | Capturas: {capturas}"
        color = (0, 255, 0)
    else:
        texto = f"BUSCANDO TABLERO | Capturas: {capturas}"
        color = (0, 0, 255)

    cv2.putText(vista, texto, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.imshow("Calibracion OV5647", vista)

    tecla = cv2.waitKey(1) & 0xFF
    if tecla == ord(" ") and ok:
        objpoints.append(objp)
        imgpoints.append(esquinas_finas)
        capturas += 1
        ruta_foto = os.path.join(FOTOS_DIR, f"calib_{capturas:02d}.png")
        cv2.imwrite(ruta_foto, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        print(f"Foto #{capturas} guardada en {ruta_foto}")
    elif tecla == ord("c"):
        if capturas < 12:
            print("Captura al menos 12-15 fotos en distintos angulos y distancias.")
        else:
            ret, mtx, dist, _, _ = cv2.calibrateCamera(
                objpoints, imgpoints, gray.shape[::-1], None, None
            )
            np.savez(SALIDA_NPZ, cameraMatrix=mtx, distCoeffs=dist, error=ret)
            print(f"Guardado en {SALIDA_NPZ} | Error: {ret:.4f} px")
            print("cameraMatrix:\n", mtx)
            break
    elif tecla == ord("q"):
        break

picam2.stop()
cv2.destroyAllWindows()
