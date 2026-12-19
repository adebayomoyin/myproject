"""Fashion-MNIST image classifier.

A fully connected neural network (256-128-64 units) that classifies 28x28 greyscale
clothing images into 10 classes. Uses early stopping and plots training curves.

The dataset downloads automatically through Keras.
"""

import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras.layers import Dense, Flatten, Input

# Load the data
(x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()

# Check the data has the expected shape
assert x_train.shape == (60000, 28, 28)
assert x_test.shape == (10000, 28, 28)
assert y_train.shape == (60000,)
assert y_test.shape == (10000,)

# Scale pixel values to between 0 and 1
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# One-hot encode the labels
y_train = keras.utils.to_categorical(y_train, 10)
y_test = keras.utils.to_categorical(y_test, 10)

# Stop training when validation loss stops improving, and keep the best weights
early_stopping = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)

# Build the model
model = keras.Sequential([
    Input(shape=(28, 28)),
    Flatten(),
    Dense(units=256, activation="relu"),
    Dense(units=128, activation="relu"),
    Dense(units=64, activation="relu"),
    Dense(units=10, activation="softmax"),
])

model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

# Fix: validate on 10% of the training data instead of the test set,
# so the test set stays unseen until the final evaluation.
history = model.fit(
    x_train, y_train,
    epochs=20,
    validation_split=0.1,
    callbacks=[early_stopping],
)

# Final, unbiased evaluation on the test set
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"Test accuracy: {test_acc:.4f}  |  Test loss: {test_loss:.4f}")

# Plot accuracy
plt.plot(history.history["accuracy"])
plt.plot(history.history["val_accuracy"])
plt.title("Model accuracy")
plt.ylabel("Accuracy")
plt.xlabel("Epoch")
plt.legend(["train", "validation"], loc="upper left")
plt.show()

# Plot loss
plt.plot(history.history["loss"])
plt.plot(history.history["val_loss"])
plt.title("Model loss")
plt.ylabel("Loss")
plt.xlabel("Epoch")
plt.legend(["train", "validation"], loc="upper left")
plt.show()
