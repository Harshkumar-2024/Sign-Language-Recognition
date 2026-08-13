import os
import json
import numpy as np

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split


def load_dataset(dataset_path="data/raw"):

    # Store Data
    X = []
    y = []

    # Read Gesture Folders
    gesture_names = sorted(
        os.listdir(dataset_path)
    )

    print("\nClasses Found:\n")

    for gesture in gesture_names:

        gesture_path = os.path.join(
            dataset_path,
            gesture
        )

        sample_files = sorted(

            [
                file
                for file in os.listdir(gesture_path)
                if file.endswith(".npy")
            ]

        )

        print(
            f"{gesture} : {len(sample_files)} samples"
        )

        # Read Every Sample
        for sample in sample_files:

            sample_path = os.path.join(
                gesture_path,
                sample
            )

            data = np.load(sample_path)

            if data.shape != (30, 126):
                print(
                    f"Skipping {sample_path}"
                    f" because shape is {data.shape}"
                )
                continue

            X.append(data)
            y.append(gesture)

    # Convert to NumPy
    X = np.array(X)
    y = np.array(y)

    # Label Encoding
    label_encoder = LabelEncoder()

    y = label_encoder.fit_transform(y)

    # Save Label Map
    label_map = {}

    for index, label in enumerate(
        label_encoder.classes_
    ):

        label_map[index] = label

    with open("label_map.json","w") as file:
        json.dump(
            label_map,
            file,
            indent=4
        )

    # Train Test Split
    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.20,stratify=y,random_state=42,shuffle=True)

# Here stratify preserve the same class proportions in training and testing
    # Print Information
    print("\n")

    print("=" * 50)

    print("Dataset Loaded Successfully\n")

    print("X_train :", X_train.shape)
    print("X_test  :", X_test.shape)

    print()

    print("y_train :", y_train.shape)
    print("y_test  :", y_test.shape)

    print("=" * 50)

    # Return
    return (X_train,X_test,y_train,y_test,label_encoder)


# Run Only If Executed Directly
if __name__ == "__main__":

    load_dataset()