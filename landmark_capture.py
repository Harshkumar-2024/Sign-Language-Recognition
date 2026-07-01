import os
import cv2
import numpy as np
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from feature_extractor import extract_features

# Create HandLandmarker
base_options = python.BaseOptions(
    model_asset_path="hand_landmarker.task"
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1
)

detector = vision.HandLandmarker.create_from_options(
    options
)

# Dataset Information
gesture_name = input("Enter Gesture Name : ").upper()

dataset_path = os.path.join(
    "data",
    "raw",
    gesture_name
)

os.makedirs(dataset_path, exist_ok=True)

sample_count = len(
    [
        file
        for file in os.listdir(dataset_path)
        if file.endswith(".npy")
    ]
)

print(f"Gesture : {gesture_name}")
print(f"Existing Samples : {sample_count}")

# Webcam
cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

recording = False
sequence = []

previous_features = None

while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    result = detector.detect(mp_image)

    # Draw landmarks and collect data

    if result.hand_landmarks:

        hand = result.hand_landmarks[0]

        h, w, _ = frame.shape

        # Draw landmarks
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

            cv2.putText(
                frame,
                str(i),
                (cx + 5, cy - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 0, 0),
                1
            )

        if recording:

            # Current Frame Features
            current_features = extract_features(hand)

            # First Frame
            if previous_features is None:
                velocity = np.zeros_like(current_features)
            else:
                velocity = current_features - previous_features

            velocity[np.abs(velocity) < 0.005] = 0
            # Final Feature Vector
            final_features = np.concatenate(

                [
                    current_features,
                    velocity
                ]

            )

            previous_features = current_features.copy()


            sequence.append(final_features)

            if len(sequence) == 30:
                sample_count += 1

                file_name = f"sample_{sample_count:03d}.npy"

                save_path = os.path.join(
                    dataset_path,
                    file_name
                )

                np.save(
                    save_path,
                    np.array(sequence)
                )

                print(f"Saved : {file_name}")

                recording = False
                sequence = []

                previous_features = None

    status = "READY"
    if recording:
        status = f"RECORDING ({len(sequence)}/30)"

    cv2.putText(
        frame,
        f"Gesture : {gesture_name}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Samples : {sample_count}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Status : {status}",
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2
    )

    cv2.putText(
        frame,
        "Press S : Record",
        (20, 170),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "Press Q : Quit",
        (20, 205),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )
    cv2.imshow(
        "Landmark Capture",
        frame
    )

    key = cv2.waitKey(1) & 0xFF

    if key == ord("s") and not recording:
        recording = True
        sequence = []

        previous_features = None

        print("Recording Started")

    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()