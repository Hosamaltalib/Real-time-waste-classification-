import cv2
import numpy as np
import tensorflow as tf
from yolo_detector import detect_objects


model = tf.keras.models.load_model('waste_classifier_optimized.keras')
class_names = ['plastic', 'metal', 'paper', 'glass', 'organic']

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    
    yolo_detections = detect_objects(frame)

    hand_box = None
    object_box = None

    
    for det in yolo_detections:
        if det['class'] == 0:  
            hand_box = det['bbox']
        if det['confidence'] > 0.6 and det['class'] in [39, 41, 76]: 
            object_box = det['bbox']

    
    if hand_box:
        x_min, y_min, x_max, y_max = hand_box
        cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (255, 0, 0), 2)

   
    if object_box:
        x1, y1, x2, y2 = object_box
        item_crop = frame[y1:y2, x1:x2]
        if item_crop.size > 0:
            item_resized = cv2.resize(item_crop, (224, 224))
            item_normalized = item_resized / 255.0
            item_input = np.expand_dims(item_normalized, axis=0)

            predictions = model.predict(item_input, verbose=0)
            class_idx = np.argmax(predictions[0])
            class_label = class_names[class_idx]
            confidence = predictions[0][class_idx]

            cv2.putText(frame, f'{class_label} {confidence:.2f}', (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    cv2.imshow('Hand Waste Classifier', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
