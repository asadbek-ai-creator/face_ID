# Face Recognition GUI Application - Architecture

## Project Overview

This is a Face Recognition GUI application built with Python that allows users to:

- Capture and store face data for multiple users
- Train custom face classifiers using machine learning
- Detect and recognize faces in real-time
- Predict age, gender, and emotions of detected faces
- Track attendance with timestamps

---

## Directory Structure

```
FaceRecognition-GUI-APP/
├── app-gui.py                    # Main GUI application entry point (Tkinter)
├── Detector.py                   # Face detection and recognition engine
├── create_dataset.py             # Face data capture module
├── create_classifier.py          # Face classifier training module
├── gender_prediction.py          # Age, gender, and emotion detection
├── predict.py                    # Prediction utilities
├── demo.py                       # Demo script
├──
├── data/                         # Data directory
│   ├── classifiers/              # Trained classifier XML files
│   │   └── {name}_classifier.xml # User-specific classifiers
│   ├── {username}/               # User face datasets
│   │   └── 0{username}.jpg       # Individual face images
│   │   └── 1{username}.jpg
│   │   └── ... (up to 300 images)
│   ├── haarcascade_frontalface_default.xml  # Pre-trained Haar Cascade
│   ├── age_deploy.prototxt       # Age detection model (Caffe)
│   ├── age_net.caffemodel        # Age detection weights
│   ├── gender_deploy.prototxt    # Gender detection model (Caffe)
│   ├── gender_net.caffemodel     # Gender detection weights
│   ├── _mini_XCEPTION.106-0.65.hdf5  # Emotion detection model (Keras)
│   └── WIN_20230920_07_56_11_Pro.mp4 # Sample video file
│
├── Attendance.csv                # Attendance logs (Name, Time, Date)
├── nameslist.txt                 # List of registered users
├── requirements.txt              # Python dependencies
├── README.md                     # Documentation
├── ARCHITECTURE.md               # This file
│
├── .venv/                        # Virtual environment
├── __pycache__/                  # Python cache files
└── [UI Images]
    ├── homepagepic.png          # Home page image
    ├── end.png                  # End page image
    ├── icon.ico                 # Application icon
    └── 2.png                    # UI element image
```

---

## Core Modules

### 1. **app-gui.py** - Main GUI Application

**Purpose:** Tkinter-based graphical user interface with multi-page navigation

**Key Classes:**

- `MainUI(tk.Tk)`: Root application window managing page navigation
- `StartPage`: Home page with Sign up, Check User, and Quit buttons
- `PageOne`: User registration/name entry
- `PageTwo`: Face detection/recognition page
- `PageThree`: Classifier training page
- `PageFour`: Advanced features (age/gender/emotion detection)

**Key Functions:**

- `show_frame()`: Navigate between pages
- `on_closing()`: Save user names before exit

**Workflow:**

```
StartPage → PageOne (Enter Name) → PageTwo (Capture Data) → PageThree (Train) → PageFour (Detect)
```

---

### 2. **create_dataset.py** - Face Data Acquisition

**Purpose:** Capture face images from webcam or video file

**Key Functions:**

- `start_capture(name)`:
  - Captures up to 300 face images from webcam
  - Uses Haar Cascade detector for face localization
  - Saves images to `./data/{name}/` directory
  - Returns number of images captured

- `take_video(name, video)`:
  - Extracts face frames from video file
  - Stores frames in user-specific directory
  - Alternative to live webcam capture

**Technical Details:**

- Uses OpenCV's `CascadeClassifier` for face detection
- Face detection parameters: `scaleFactor=1.1`, `minNeighbors=5`
- Image naming: `{index}{username}.jpg`
- ESC or 'q' key to stop capture

---

### 3. **create_classifier.py** - Model Training

**Purpose:** Train custom LBPH (Local Binary Patterns Histograms) face classifier

**Key Functions:**

- `train_classifer(name)`:
  - Reads all captured face images for a user
  - Converts images to grayscale
  - Extracts face IDs from image filenames
  - Trains LBPH classifier using OpenCV
  - Saves trained model to `./data/classifiers/{name}_classifier.xml`

**Technical Details:**

- Uses OpenCV's `cv2.face.LBPHFaceRecognizer_create()`
- LBPH algorithm: Fast, efficient, good for face recognition
- Training is performed per-user (separate classifier for each person)

---

### 4. **Detector.py** - Face Recognition & Attendance

**Purpose:** Real-time face detection, recognition, and attendance tracking

**Key Functions:**

- `mark_attendance(name)`:
  - Logs user attendance to `Attendance.csv`
  - Prevents duplicate entries on same day
  - Records: Name, Time (HH:MM:SS), Date (DD-MM-YYYY)

- `main_app()`:
  - Loads all trained classifiers from `./data/classifiers/`
  - Captures webcam feed
  - Detects faces using Haar Cascade
  - Recognizes faces using trained classifiers
  - Draws bounding boxes and labels on detected faces
  - Calls `mark_attendance()` on recognition

**Technical Details:**

- Haar Cascade parameters: `scaleFactor=1.3`, `minNeighbors=5`
- Confidence threshold for recognition (adjustable)
- Real-time video feed processing

---

### 5. **gender_prediction.py** - Age, Gender & Emotion Detection

**Purpose:** Predict demographic attributes and emotions of detected faces

**Key Functions:**

- `ageAndgender()`:
  - Detects faces in webcam feed
  - Predicts age group and gender
  - Uses pre-trained Caffe models
  - Displays results on video feed

- `emotion()`:
  - Detects facial emotions (angry, disgust, scared, happy, sad, surprised, neutral)
  - Uses Keras/TensorFlow model (\_mini_XCEPTION)
  - Returns emotion predictions

**Models Used:**

- **Age Detection:** Caffe DNN (age_net.caffemodel)
- **Gender Detection:** Caffe DNN (gender_net.caffemodel)
- **Emotion Detection:** Keras model (\_mini_XCEPTION.106-0.65.hdf5)

**Age Groups:**
`(0-2), (4-6), (8-12), (15-20), (25-32), (38-43), (48-53), (60-100)`

**Genders:** `Male, Female`

---

## Data Flow Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    FACE RECOGNITION SYSTEM                      │
└─────────────────────────────────────────────────────────────────┘

1. DATA ACQUISITION PHASE
   ┌──────────────┐
   │   Webcam     │
   └──────┬───────┘
          │ (Live video feed)
          ▼
   ┌──────────────────────────┐
   │  create_dataset.py       │
   │  - Haar Cascade Detection│
   │  - Face Localization     │
   └──────┬───────────────────┘
          │ (Face Regions)
          ▼
   ┌──────────────────────────┐
   │  ./data/{username}/      │
   │  - 0username.jpg         │
   │  - 1username.jpg         │
   │  - ... (300 images)      │
   └──────────────────────────┘

2. MODEL TRAINING PHASE
   ┌──────────────────────────┐
   │  create_classifier.py    │
   │  - Load face images      │
   │  - Extract face IDs      │
   │  - Train LBPH classifier │
   └──────┬───────────────────┘
          │ (Trained model)
          ▼
   ┌──────────────────────────┐
   │  ./data/classifiers/     │
   │  - {name}_classifier.xml │
   └──────────────────────────┘

3. FACE RECOGNITION PHASE
   ┌──────────────┐
   │   Webcam     │
   └──────┬───────┘
          │ (Live video)
          ▼
   ┌──────────────────────────┐
   │  Detector.py             │
   │  - Haar Cascade Detection│
   │  - Load classifiers      │
   │  - LBPH Recognition      │
   └──────┬───────────────────┘
          │ (Identified faces)
          ▼
   ┌──────────────────────────┐
   │  mark_attendance()       │
   │  - Log to CSV            │
   │  - Record: Name, Time    │
   └──────┬───────────────────┘
          │
          ▼
   ┌──────────────────────────┐
   │  Attendance.csv          │
   │  - Name, Time, Date      │
   └──────────────────────────┘

4. ATTRIBUTE PREDICTION PHASE (Optional)
   ┌──────────────┐
   │   Webcam     │
   └──────┬───────┘
          │
          ▼
   ┌──────────────────────────┐
   │  gender_prediction.py    │
   │  - Age prediction        │
   │  - Gender prediction     │
   │  - Emotion detection     │
   └──────┬───────────────────┘
          │ (Predictions)
          ▼
   ┌──────────────────────────┐
   │  Display on Video Feed   │
   │  - Bounding boxes        │
   │  - Labels                │
   │  - Age/Gender/Emotion    │
   └──────────────────────────┘
```

---

## Technology Stack

| Component                | Technology       | Purpose                          |
| ------------------------ | ---------------- | -------------------------------- |
| **GUI Framework**        | Tkinter          | Cross-platform GUI               |
| **Computer Vision**      | OpenCV 4.2+      | Image processing, face detection |
| **Face Recognition**     | LBPH (OpenCV)    | Face recognition algorithm       |
| **Age/Gender Detection** | Caffe DNN        | Pre-trained models               |
| **Emotion Detection**    | Keras/TensorFlow | Deep learning model              |
| **Data Processing**      | NumPy, Pillow    | Image manipulation               |
| **Cascade Detector**     | Haar Cascade     | Face detection                   |
| **Data Storage**         | CSV, XML         | Attendance logs, trained models  |

---

## Key Algorithms & Models

### 1. **Haar Cascade Classifier**

- Pre-trained model for face detection
- Fast and efficient
- File: `haarcascade_frontalface_default.xml`

### 2. **LBPH (Local Binary Patterns Histograms)**

- Used for face recognition
- Per-user trained classifiers
- Fast inference time

### 3. **Caffe DNN**

- Pre-trained models for age and gender
- Robust deep learning models
- Deployed models: age_net.caffemodel, gender_net.caffemodel

### 4. **Mini XCEPTION (Keras)**

- CNN for emotion detection
- Model file: \_mini_XCEPTION.106-0.65.hdf5
- 7-class emotion classification

---

## Dependencies

```
opencv-python==4.2.0.34
opencv-contrib-python==4.2.0.34
Pillow==9.0.1
h5py==2.10.0
imutils==0.5.3
mtcnn==1.0.0
keras==2.13.1
tensorflow==2.13.0
keras-preprocessing==1.1.2
numpy>=1.22
```

---

## Workflow Summary

### User Registration & Face Capture:

1. User enters name in PageOne
2. System captures 300 face images via webcam (PageTwo)
3. Images saved to `./data/{username}/`

### Classifier Training:

1. All captured images loaded and processed
2. LBPH classifier trained on extracted faces
3. Trained model saved to `./data/classifiers/{username}_classifier.xml`

### Face Recognition:

1. All trained classifiers loaded
2. Real-time webcam feed processed
3. Faces detected using Haar Cascade
4. Detected faces matched against trained classifiers
5. Recognized faces marked in attendance log
6. (Optional) Age, gender, emotion predictions displayed

---

## File I/O Operations

| Operation  | File/Directory            | Purpose                    |
| ---------- | ------------------------- | -------------------------- |
| **Read**   | nameslist.txt             | Load registered usernames  |
| **Write**  | nameslist.txt             | Save new user names        |
| **Read**   | ./data/classifiers/\*.xml | Load trained models        |
| **Write**  | ./data/classifiers/\*.xml | Save trained classifiers   |
| **Write**  | ./data/{username}/\*.jpg  | Store captured face images |
| **Append** | Attendance.csv            | Log attendance records     |

---

## Execution Flow

```
START
  │
  ├─→ Load app-gui.py
  │   ├─→ Initialize Tkinter window
  │   ├─→ Load registered names from nameslist.txt
  │   └─→ Display StartPage
  │
  ├─→ User clicks "Sign up"
  │   ├─→ Display PageOne (Enter name)
  │   └─→ User input validated
  │
  ├─→ User clicks "Next"
  │   ├─→ Call create_dataset.start_capture(name)
  │   ├─→ Capture webcam feed
  │   ├─→ Detect faces using Haar Cascade
  │   └─→ Save 300 images to ./data/{name}/
  │
  ├─→ User clicks "Train Classifier"
  │   ├─→ Call create_classifier.train_classifer(name)
  │   ├─→ Load all captured images
  │   ├─→ Train LBPH model
  │   └─→ Save classifier to ./data/classifiers/{name}_classifier.xml
  │
  ├─→ User clicks "Check User"
  │   ├─→ Call Detector.main_app()
  │   ├─→ Load all trained classifiers
  │   ├─→ Capture webcam feed
  │   ├─→ Detect and recognize faces
  │   ├─→ Call mark_attendance(recognized_name)
  │   └─→ Display real-time video with labels
  │
  └─→ Exit
```

---

## Performance Considerations

- **Face Detection:** Real-time via Haar Cascade (GPU optional)
- **Face Recognition:** LBPH is lightweight and fast
- **Memory Usage:** Minimal for LBPH classifiers
- **Scalability:** Linear with number of trained users
- **Latency:** ~100-200ms per frame on standard hardware

---

## Future Enhancement Possibilities

1. Add face verification (1:1 matching) for security
2. Implement face identification (1:N matching) improvements
3. Support multiple face datasets per user
4. Add database backend (SQLite/PostgreSQL) instead of CSV
5. Implement API for remote access
6. Add real-time multi-face recognition
7. Implement face liveness detection (anti-spoofing)
8. Support for mask-face detection
9. Integration with access control systems
10. Mobile app companion

---

**Created:** 2026-05-20  
**Last Updated:** 2026-05-20
