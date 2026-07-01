import tensorflow as tf
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras import optimizers
from tensorflow.keras.layers import LSTM,Dropout,Dense
from tensorflow.keras.models import Sequential
from tensorflow.keras.utils import to_categorical
from load_dataset import load_dataset
from tensorflow.keras.layers import Input
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.callbacks import ReduceLROnPlateau

# Load Dataset
X_train, X_test, y_train, y_test, label_encoder = load_dataset()

# One Hot Encoding
num_classes = len(label_encoder.classes_)

y_train = to_categorical(
    y_train,
    num_classes=num_classes
)

y_test = to_categorical(
    y_test,
    num_classes=num_classes
)

print()

print("Training Data")

print("X_train :", X_train.shape)
print("y_train :", y_train.shape)

print()

print("Testing Data")

print("X_test :", X_test.shape)
print("y_test :", y_test.shape)

# Build Model

model = Sequential([
    Input(shape=(30,126)),
    LSTM(64, return_sequences=True),
    Dropout(0.3),
    LSTM(64),
    Dropout(0.3),
    Dense(32, activation="relu"),
    Dense(num_classes, activation="softmax")
])

# Compile
optimizer = keras.optimizers.Adam(
    learning_rate=0.001
)

model.compile(
    optimizer=optimizer,
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# Summary
#model.summary()

# Train Model
early_stop = EarlyStopping( monitor="val_loss", patience=7, restore_best_weights=True )

checkpoint = ModelCheckpoint(
    "sign_language_lstm.keras",
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=3,
    min_lr=1e-5,
    verbose=1
)

history=model.fit( X_train,y_train,validation_data=(X_test,y_test),epochs=50,batch_size=16,verbose=1,callbacks=[early_stop,checkpoint,reduce_lr])

# Evaluate Model
loss, accuracy = model.evaluate(X_test, y_test, verbose=0 )

print()
print("=" * 50)
print(f"Test Loss     : {loss:.4f}")
print(f"Test Accuracy : {accuracy:.4f}")
print("=" * 50)

# Save Model

model.save( "models/sign_language_lstm.keras" )

print()

# Predictions on Test Set
y_pred = model.predict(
    X_test,
    verbose=0
)

y_pred = np.argmax(
    y_pred,
    axis=1
)

y_true = np.argmax(
    y_test,
    axis=1
)

print("\nClassification Report\n")

print(
    classification_report(
        y_true,
        y_pred,
        target_names=label_encoder.classes_
    )
)

print("Model Saved Successfully!")