# Real-Time Sign Language Recognition using MediaPipe and LSTM

A real-time sign language recognition system built from scratch using **MediaPipe Tasks API** and **TensorFlow LSTM**. The project detects hand landmarks from a webcam, extracts meaningful features, and recognizes both static and dynamic hand gestures in real time.

Unlike a basic landmark classification project, this implementation focuses on feature engineering. During development, the feature extraction pipeline was refined by introducing wrist normalization, scale normalization, and velocity-based features, resulting in significantly better real-time performance.

---

## About the Project

This project was developed to explore the complete pipeline of real-time hand gesture recognition using deep learning.

It includes custom dataset collection, feature engineering, model training, and real-time prediction instead of relying solely on publicly available datasets.

> **Project Scope:** This project focuses on isolated gesture recognition, where a single gesture is recognized  from a fixed-length sequence of hand landmarks.
---
## Supported Gestures

Currently, the model recognizes the following eight gestures:

- A
- B
- C
- HELLO
- YES
- NO
- THANKS
- Z

The dataset contains both static and dynamic gestures, allowing the LSTM model to learn temporal patterns in addition to hand shapes.

---

## Features

- Real-time webcam prediction
- MediaPipe Tasks API for hand landmark detection
- LSTM-based sequence classification
- Wrist normalization
- Scale normalization
- Velocity feature extraction
- Confidence-based prediction
- Custom dataset collection tool
- Dataset inspection and visualization tool
- Early stopping during training
- Clean and modular project structure


## Project Structure

```
Sign-Language-Recognition/
│
├── data/
│   └── raw/                        # Collected gesture samples (.npy)
│
├── models/
│   └── sign_language_lstm.keras    # Trained LSTM model
│
├── feature_extractor.py            # Feature engineering pipeline
├── hand_landmarker.task            # MediaPipe hand landmark model
├── inspect_sample.py               # Dataset visualization and debugging
├── label_map.json                  # Class index mapping
├── landmark_capture.py             # Dataset collection script
├── load_dataset.py                 # Dataset loading and preprocessing
├── predict.py                      # Real-time gesture prediction
├── train.py                        # Model training
├── requirements.txt                # Project dependencies
├── .gitignore
└── README.md
```

---


## How It Works

The complete recognition pipeline is shown below:

```text
Webcam
   │
   ▼
MediaPipe Hand Landmarker
   │
   ▼
21 Hand Landmarks
(63 Raw Features)
   │
   ▼
Feature Engineering
   ├── Wrist Normalization
   ├── Scale Normalization
   └── Velocity Feature Extraction
        │
        ▼
126 Features per Frame
        │
        ▼
30 Frame Sequence
        │
        ▼
LSTM Network
        │
        ▼
Gesture Prediction
```

### 1. Hand Landmark Detection

The webcam feed is processed using the **MediaPipe Tasks API**, which detects 21 hand landmarks for every frame. Each landmark contains three coordinates `(x, y, z)`.

### 2. Feature Engineering

Instead of directly training on the raw landmark coordinates, the landmarks are transformed into a more robust representation.

The feature extraction pipeline includes:

- **Wrist Normalization** to remove the effect of hand position inside the camera frame.
- **Scale Normalization** to reduce the effect of different distances from the camera.
- **Velocity Features** computed between consecutive frames to better capture motion in dynamic gestures.

After feature extraction, every frame contains **126 features**:

- 63 normalized position features
- 63 velocity features

### 3. Sequence Generation

Each recorded gesture is stored as a sequence of **30 consecutive frames**.

These sequences are used as the input to the LSTM model.

### 4. LSTM Classification

The LSTM learns both the hand shape and its temporal movement across the sequence before predicting the final gesture class.

### 5. Real-Time Prediction

During inference, the webcam continuously collects the latest 30 frames, extracts features using the same pipeline, and feeds them to the trained LSTM model to perform real-time gesture recognition.

## Model Architecture

Gesture recognition is treated as a sequence classification problem. Since a single frame does not fully describe a dynamic gesture, an LSTM (Long Short-Term Memory) network is used to learn temporal relationships across multiple frames.

The model architecture is shown below:

```text
Input Sequence
(30 × 126)
      │
      ▼
LSTM (64 Units)
      │
      ▼
Dropout (0.3)
      │
      ▼
LSTM (64 Units)
      │
      ▼
Dropout (0.3)
      │
      ▼
Dense (32, ReLU)
      │
      ▼
Output Layer (Softmax)
```

### Input

Each gesture consists of **30 consecutive frames**.

Every frame contains **126 features**:

- 63 normalized landmark coordinates
- 63 velocity features

Input shape:

```text
(30, 126)
```

### Training Configuration

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam |
| Loss Function | Categorical Crossentropy |
| Batch Size | 16 |
| Maximum Epochs | 50 |
| Early Stopping | Enabled |
| Model Checkpoint | Enabled |
| ReduceLROnPlateau | Enabled |

To improve training stability, the model uses **Early Stopping**, **Model Checkpoint**, and **ReduceLROnPlateau** callbacks.

- **Early Stopping** restores the best model when validation performance stops improving.
- **Model Checkpoint** saves the best-performing model during training.
- **ReduceLROnPlateau** automatically reduces the learning rate when the validation loss plateaus, helping the model converge more effectively.
---

## Dataset

The dataset used for training was collected manually using the custom dataset collection tool included in this repository.

### Dataset Summary

| Gesture | Samples |
|----------|--------:|
| A | 50 |
| B | 50 |
| C | 50 |
| HELLO | 50 |
| YES | 50 |
| NO | 50 |
| THANKS | 50 |
| Z | 50 |

**Total Samples:** 400

Each sample contains:

- 30 frames
- 126 features per frame

The dataset includes both **static** and **dynamic** gestures and was recorded using the right hand under different hand positions and distances from the camera.

The raw dataset is not included in this repository because it significantly increases the repository size. However, a new dataset can be collected using `landmark_capture.py`.

## Results

The model was evaluated on both a held-out test split and through real-time webcam testing.

### Performance

The trained model consistently recognized the supported gestures during real-time webcam testing under the same recording conditions used for dataset collection.
In real-time use, the system correctly recognizes the supported gestures with approximately **95% accuracy** under the same recording conditions used during dataset collection.

Compared to the initial implementation, the second version of the feature extraction pipeline produced significantly more stable predictions, particularly for dynamic gestures such as **HELLO**, **YES**, **NO**, **THANKS**, and **Z**.
### Improvements in Version 2

The second version of the project introduced several improvements over the initial implementation:

- Wrist normalization to remove dependency on hand position.
- Scale normalization to reduce the effect of distance from the camera.
- Velocity feature extraction to better capture hand motion.
- Improved feature representation from **63 features** to **126 features** per frame.
- Better stability during real-time prediction.

### Current Limitations

The current implementation has a few known limitations:

- The model was trained only on **right-hand** samples.
- Recognition accuracy decreases when gestures are performed using the left hand.
- Only eight gestures are currently supported.
- The dataset was collected by a single person under similar lighting conditions.

These limitations provide opportunities for future improvements.

## Tech Stack

The project was developed using the following technologies and libraries:

| Technology               |
|--------------------------|
| Python                   |
| TensorFlow / Keras       |
| MediaPipe Tasks API      |
| OpenCV                   |
| NumPy                    |
| Scikit-learn |
| Matplotlib |

---

## Future Improvements

Although the current implementation successfully recognizes eight gestures in real time, there are several directions in which the project can be extended:

- Add support for both left-hand and right-hand gesture recognition.
- Expand the dataset to include the complete sign language alphabet.
- Recognize continuous words and sentences instead of isolated gestures.
- Integrate text-to-speech for spoken output.
- Improve generalization using data augmentation and a larger dataset.
- Deploy the application as a desktop or web application with an interactive user interface.

---

## Conclusion

This project was built to understand the complete workflow of developing a real-time sign language recognition system—from collecting a custom dataset to designing an effective feature extraction pipeline, training an LSTM model, and performing live gesture prediction.

One of the key learnings from this project was that feature engineering plays a significant role in real-time performance. Introducing wrist normalization, scale normalization, and velocity-based features resulted in noticeably more stable predictions compared to training directly on raw hand landmarks.

The current implementation provides a solid foundation for future work on larger vocabularies, continuous sign language recognition, and more robust real-world deployment.

---

## Author

**Harsh Chauhan**

B.Tech in Computer Science and Engineering  
Indian Institute of Information Technology (IIIT) Surat

This project was developed as part of my learning journey in Computer Vision, Deep Learning, and Human-Computer Interaction. 