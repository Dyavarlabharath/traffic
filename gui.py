import tkinter as tk
from tkinter import filedialog
import cv2
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model

IMG_WIDTH = 30
IMG_HEIGHT = 30

# Load trained model
model = load_model("model.h5")

# Load labels from CSV
df = pd.read_csv("IndianTrafficDataset/traffic_sign.csv")

labels = dict(zip(df["ClassId"], df["Name"]))


def predict(img):

    img = cv2.resize(img,(IMG_WIDTH,IMG_HEIGHT))
    img = img/255.0
    img = np.reshape(img,(1,IMG_WIDTH,IMG_HEIGHT,3))

    pred = model.predict(img,verbose=0)

    class_id = np.argmax(pred)

    return labels.get(class_id, "Unknown")


def upload_image():

    file = filedialog.askopenfilename()

    if file == "":
        return

    img = cv2.imread(file)

    result = predict(img)

    label.config(text="Prediction: " + result)


def open_camera():

    cap = cv2.VideoCapture(0)

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        result = predict(frame)

        cv2.putText(frame,result,(20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,(0,255,0),2)

        cv2.imshow("Traffic Detection",frame)

        if cv2.waitKey(1) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


root = tk.Tk()
root.title("Traffic Sign Recognition")

btn1 = tk.Button(root,text="Upload Image",
command=upload_image,width=25)
btn1.pack(pady=10)

btn2 = tk.Button(root,text="Open Webcam",
command=open_camera,width=25)
btn2.pack(pady=10)

label = tk.Label(root,text="Prediction will appear here",
font=("Arial",14))
label.pack(pady=20)

root.mainloop()