from calibracion_utils import CalibracionCamara

cal = CalibracionCamara()
distancia_m = cal.estimar_distancia_altura(120, 140, 220, 340, altura_real_m=0.50)
print(f"Distancia estimada: {distancia_m:.2f} m")
