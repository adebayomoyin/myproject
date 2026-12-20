# Fashion-MNIST Image Classifier

A fully connected neural network that classifies 28×28 greyscale images of clothing into 10 categories
(T-shirt, trouser, pullover, dress, coat, sandal, shirt, sneaker, bag, ankle boot).

## Approach
- Pixel values scaled to 0–1, labels one-hot encoded.
- Network: Flatten → Dense 256 → Dense 128 → Dense 64 (ReLU) → Dense 10 (softmax).
- Adam optimiser, categorical cross-entropy, early stopping (patience 3, best weights restored).
- Accuracy and loss curves plotted for training and validation.

## Results
Run in Google Colab on 20 December 2026: **87.6% accuracy on the 10,000 unseen test images** (test loss 0.346).
Early stopping ended training after 7 epochs and kept the best weights. For comparison, guessing at random scores 10%.

## Fixes in this version
- **The test set is no longer used during training.** It was used as validation data for early stopping, which
  leaks test information into model selection. Training now validates on 10% of the training data, and the test set
  is used once at the end for a fair accuracy score.
- Removed duplicated and mixed `keras` / `tensorflow.keras` imports.

## How to run
Open `fashion_mnist_mlp.ipynb` in Google Colab
([open in Colab](https://colab.research.google.com/github/adebayomoyin/myproject/blob/main/fashion-mnist-classifier/fashion_mnist_mlp.ipynb))
and run all cells, or run the script version locally:

```bash
python fashion_mnist_mlp.py
```
The dataset downloads automatically.
