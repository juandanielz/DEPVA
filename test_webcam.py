import cv2
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("No se pudo abrir la webcam USB.")
    raise SystemExit(1)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    results = model.predict(source=frame, imgsz=320, conf=0.5, verbose=False)
    cv2.imshow("DEPVA - Webcam", results[0].plot())
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
