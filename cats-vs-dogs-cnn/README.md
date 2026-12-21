# Cats vs Dogs Image Classifier (CNN)

A convolutional neural network that tells photos of cats from photos of dogs, trained from scratch with TensorFlow/Keras.

## What the notebook does

1. **Downloads the data automatically:** a public 3,000-image subset of the Kaggle *Dogs vs. Cats* dataset hosted by Google (no login needed).
2. **Keeps three separate sets:** training, validation (for early stopping) and an unseen **test set** used only once at the end.
3. **Data augmentation:** random flips, rotations, zooms and shifts so the model learns shapes rather than memorising pictures.
4. **CNN:** three ReLU convolution + max-pooling blocks, dropout, a dense layer and a sigmoid output, trained with binary cross-entropy and the Adam optimiser.
5. **Early stopping** on validation loss, keeping the best weights.
6. **Evaluation:** test accuracy, precision/recall per class, a confusion matrix, training curves and example predictions with confidence.

## Results

| Metric | Test set |
|---|---|
| Accuracy | *run notebook* |

## How to run

Click the **Open in Colab** badge at the top of the notebook, switch to a GPU runtime (Runtime → Change runtime type → T4 GPU) and run all cells.

## What I improved from my original coursework version

- The original used `categorical_crossentropy` with a single sigmoid output, which does not train a binary classifier properly. It now uses `binary_crossentropy`.
- Convolution layers had no activation function; they now use ReLU.
- Added a validation split, early stopping and a held-out test set (the original only tracked training accuracy).
- Test predictions are now kept in a fixed order so they can be compared with the true labels.

## Next steps

- Transfer learning from a pre-trained network such as MobileNetV2.
- Train on the full 25,000-image dataset.

## Tools

Python, TensorFlow/Keras, NumPy, scikit-learn, Matplotlib.
