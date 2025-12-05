from ultralytics import YOLO
import cv2

yolo_model = YOLO("yolov8n.pt")

def detect_objects(frame):
    results = yolo_model(frame)
    detections = []

    for result in results:
        boxes = result.boxes
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            cls = int(box.cls[0])
            conf = float(box.conf[0])

            detections.append({
                'bbox': (int(x1), int(y1), int(x2), int(y2)),
                'class': cls,
                'confidence': conf
            })

    return detections
