import cv2
from mtcnn.mtcnn import MTCNN
from keras.models import load_model
from keras_preprocessing.image import img_to_array
import numpy as np
import os

# 1. Absolyut jol (path) ushın tiykardı anıqlaw
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

frame = cv2.VideoCapture(1)

detector = MTCNN()

# 2. Modellerdiń jolların dál hám absolyut túrde anıqlaw
emotion_model = os.path.join(BASE_DIR, "data", "_mini_XCEPTION.106-0.65.hdf5")
ageProto = os.path.join(BASE_DIR, "data", "age_deploy.prototxt")
ageModel = os.path.join(BASE_DIR, "data", "age_net.caffemodel")
genderProto = os.path.join(BASE_DIR, "data", "gender_deploy.prototxt")
genderModel = os.path.join(BASE_DIR, "data", "gender_net.caffemodel")
face_cascade_path = os.path.join(BASE_DIR, "data", "haarcascade_frontalface_default.xml")

MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)
ageList = ['(0-2)', '(4-6)', '(8-12)', '(15-20)', '(25-32)', '(38-43)', '(48-53)', '(60-100)']
genderList = ['Male', 'Female']
Emotions = ["angry", "disgust", "scared", "happy", "sad", "surprised", "neutral"]

# 3. Kaskadlar hám modellerdi absolyut jollar arqalı júklew
face_cascade = cv2.CascadeClassifier(face_cascade_path)
emotion_classifier = load_model(emotion_model, compile=False)
ageNet = cv2.dnn.readNet(ageModel, ageProto)
genderNet = cv2.dnn.readNet(genderModel, genderProto)


def ageAndgender():

    while True:
        ret, img = frame.read()
        default_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        face = face_cascade.detectMultiScale(image=default_img, scaleFactor=1.3, minNeighbors=5)
        for x, y, w, h in face:
            roi = default_img[y:y + h, x:x + w]
            blob = cv2.dnn.blobFromImage(roi, 1.0, (227, 227), MODEL_MEAN_VALUES, swapRB=False)
            genderNet.setInput(blob)
            genderPreds = genderNet.forward()
            gender = genderList[genderPreds[0].argmax()]
            ageNet.setInput(blob)
            agePreds = ageNet.forward()
            age = ageList[agePreds[0].argmax()]
            cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.putText(img, f"{gender}, {age} year", (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255))

        cv2.imshow("Gender and Age Prediction", img)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
                break
    cv2.destroyAllWindows()

def emotion():

    while True:
        ret, img = frame.read()
        #img2 = cv2.imread("./data/emojis/sad.png")*/
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        face = face_cascade.detectMultiScale(image=gray, scaleFactor=1.3, minNeighbors=5)

        for x, y, w, h in face:

            roi = gray[y:y + h, x:x + w]
            roi = cv2.resize(roi, (48, 48))
            roi = roi.astype("float") / 255.0
            roi = img_to_array(roi)
            roi = np.expand_dims(roi, axis=0)
            preds = emotion_classifier.predict(roi)[0]
            emotion_probability = np.max(preds)
            label = Emotions[preds.argmax()]
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(img, f"{label}", (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0))
            #cv2.face.drawFacemarks(img,)

        cv2.imshow("Gender and Age Prediction", img)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
                break
    cv2.destroyAllWindows()