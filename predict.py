import cv2
import numpy as np
from tensorflow.keras.models import load_model

IMG_WIDTH = 30
IMG_HEIGHT = 30

model = load_model("model.h5")

labels = [
"Speed Limit",
"No Parking",
"No Entry",
"Turn Right",
"Turn Left",
"U Turn",
"Stop",
"Go Straight",
"Keep Left",
"Keep Right",
"Roundabout",
"Speed Breaker",
"School Zone"
]

img = cv2.imread("test.jpg")

img = cv2.resize(img,(IMG_WIDTH,IMG_HEIGHT))
img = img/255.0
img = np.reshape(img,(1,IMG_WIDTH,IMG_HEIGHT,3))

prediction = model.predict(img,verbose=0)
class_id = np.argmax(prediction)

print("Prediction:", labels[class_id])