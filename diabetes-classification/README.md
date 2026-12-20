# Diabetes Prediction with a Keras Neural Network

Predicts whether a patient has diabetes from 8 health measurements (pregnancies, glucose, blood pressure,
skin thickness, insulin, BMI, diabetes pedigree function, age).

## Approach
- **Data:** the public [Pima Indians Diabetes dataset](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)
  (768 patients), downloaded automatically from a public copy, so no Kaggle login is needed. Stratified 70/15/15 split into train, validation and test sets.
- **Model:** Keras functional API with one input per feature, each normalised with statistics learned from the
  training data, then Dense 32 (ReLU) → Dropout 0.5 → sigmoid output.
- **Training:** Adam, binary cross-entropy, early stopping on validation loss.
- **Evaluation:** accuracy, ROC AUC, precision/recall and a confusion matrix on the unseen test set, compared with
  the "always predict no diabetes" baseline.

## Results
Run in Google Colab on 20 December 2026, on 116 unseen test patients:

| Metric | Score |
|---|---|
| Accuracy | 75.0% |
| ROC AUC | 0.85 |
| Baseline (always predict "no diabetes") | 64.7% |

The model beats the baseline by about 10 points. Early stopping ended training after 57 epochs.

## Fixes in this version
Originally written for coursework with an anonymised version of this kind of data (features `A1`–`A8`).
- **Training and validation data were the same.** The function that built each dataset ignored its input and always
  used the full dataset, so validation accuracy was measured on data the model had trained on. Each split is now separate.
- Added a held-out test set and a majority-class baseline, so the score can be judged fairly.
- The single-patient prediction no longer says "heart disease".
- Removed the submission step that turned probabilities into whole numbers (every prediction became 0).

## How to run
Open `diabetes_classification.ipynb` in Google Colab (badge at the top) and run all cells.
