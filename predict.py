import cv2
import json
import numpy as np
import mediapipe as mp
import tensorflow as tf

from collections import  deque

from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from feature_extractor import extract_features

model= tf.keras.models.load_model('models/sign_language_lstm.keras')

with open("label_map.json","r") as file:
    label_map = json.load(file)

# Create Detector

base_options = python.BaseOptions( model_asset_path = "hand_landmarker.task" )

options = vision.HandLandmarkerOptions (base_options = base_options, num_hands=1)

detector = vision.HandLandmarker.create_from_options(options)

sequence = deque(maxlen=30)
frame_count=0

previous_features = None
VELOCITY_THRESHOLD = 0.005

prediction_history = deque(maxlen=5)

current_label = ""
current_confidence = 0.0

#open webcam

cap = cv2.VideoCapture(0)

# width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
# height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
#
# print(width, height)

cap.set(cv2.CAP_PROP_FRAME_WIDTH,640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)

while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    frame_count += 1

    # Convert BGR -> RGB
    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # Create MediaPipe Image
    mp_image = mp.Image(

        image_format=mp.ImageFormat.SRGB,

        data=rgb_frame

    )

    # Detect Hand
    result = detector.detect(
        mp_image
    )

    # Draw Landmarks
    if result.hand_landmarks:

        hand = result.hand_landmarks[0]

        h, w, _ = frame.shape

        for i, lm in enumerate(hand):
            cx = int(lm.x * w)
            cy = int(lm.y * h)

            cv2.circle(
                frame,
                (cx, cy),
                5,
                (0, 255, 0),
                -1
            )

        # Current Frame Features
        current_features = extract_features(hand)

        # Velocity
        if previous_features is None:
            velocity = np.zeros_like(current_features)
        else:
            velocity = current_features - previous_features

            velocity[np.abs(velocity) < VELOCITY_THRESHOLD] = 0

        # Final Feature Vector

        final_features = np.concatenate(
            [
                current_features,
                velocity
            ]
        )

        previous_features = current_features.copy()
        print(final_features.shape)
        sequence.append(final_features)
        #print(len(sequence))

        # Prediction

        if len(sequence) == 30 and frame_count % 5 ==0:
            input_data = np.array(sequence)

            input_data = np.expand_dims(
                input_data,
                axis=0
            )

            prediction = model.predict(
                input_data,
                verbose=0
            )

            class_index = np.argmax(prediction)

            confidence = np.max(prediction)

            label = label_map[str(class_index)]

            if confidence > 0.60:
                prediction_history.append(label)

                current_label = max(

                    set(prediction_history),

                    key=prediction_history.count

                )
                current_confidence = confidence
    else:
        previous_features = None

    if current_label != "":
        cv2.putText(
            frame,
            current_label,
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Confidence: {current_confidence * 100:.1f}%",
            (20, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    cv2.imshow(
        "Prediction",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()

cv2.destroyAllWindows()

