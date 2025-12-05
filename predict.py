import cv2
import numpy as np
import os
import sys
from tensorflow.keras.models import load_model

if getattr(sys, 'frozen', False):
    base_path = sys._MEIPASS
else:
    base_path = os.path.dirname(__file__)

model_path = os.path.join(base_path, 'waste_classifier.h5')
model = load_model(model_path)
labels = ['Paper', 'Plastic', 'Metal', 'Glass', 'Organic']

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img = cv2.resize(frame, (224, 224))
    img_array = np.expand_dims(img, axis=0) / 255.0

    predictions = model.predict(img_array, verbose=0)
    class_index = np.argmax(predictions[0])
    confidence = predictions[0][class_index]
    label_text = f"{labels[class_index]}: {confidence:.2f}"

    cv2.putText(frame, label_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.imshow("Waste Classifier Optimized", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
