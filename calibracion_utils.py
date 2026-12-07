import os
import cv2
import numpy as np

RUTA_CALIBRACION_DEFAULT = os.path.expanduser(
    "~/depva/calibracion/calibracion_ov5647.npz"
)


class CalibracionCamara:
    def __init__(self, ruta_npz=RUTA_CALIBRACION_DEFAULT):
        if not os.path.exists(ruta_npz):
            raise FileNotFoundError(f"No se encontró el archivo de calibración: {ruta_npz}")
        datos = np.load(ruta_npz)
        self.camera_matrix = datos["cameraMatrix"]
        self.dist_coeffs = datos["distCoeffs"]
        self.error = float(datos["error"]) if "error" in datos else None
        self.fx = float(self.camera_matrix[0, 0])
        self.fy = float(self.camera_matrix[1, 1])
        self.cx = float(self.camera_matrix[0, 2])
        self.cy = float(self.camera_matrix[1, 2])

    def estimar_distancia_altura(self, x1, y1, x2, y2, altura_real_m):
        if altura_real_m <= 0:
            return None
        cx_box = (float(x1) + float(x2)) / 2.0
        puntos = np.array(
            [[[cx_box, float(y1)]], [[cx_box, float(y2)]]], dtype=np.float32
        )
        corregidos = cv2.undistortPoints(
            puntos, self.camera_matrix, self.dist_coeffs, P=self.camera_matrix
        )
        alto_px = abs(float(corregidos[1][0][1]) - float(corregidos[0][0][1]))
        if alto_px <= 1e-6:
            return None
        return (self.fy * float(altura_real_m)) / alto_px
