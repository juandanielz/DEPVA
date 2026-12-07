import os
os.environ["QT_QPA_PLATFORM"] = "xcb"

import cv2
from picamera2 import Picamera2
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
picam2 = Picamera2()
picam2.configure(picam2.create_preview_configuration(main={"format": "RGB888", "size": (640, 480)}))
picam2.start()

print("Presiona q en la ventana para salir.")
while True:
    frame = picam2.capture_array()
    results = model.predict(source=frame, imgsz=320, conf=0.5, verbose=False)
    cv2.imshow("DEPVA - OV5647", results[0].plot())
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cv2.destroyAllWindows()
picam2.stop()
