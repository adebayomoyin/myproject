# Stroke Prediction

Predicts whether a patient has had a stroke from 10 health and lifestyle factors, and shows why accuracy is the wrong score when the event is rare.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/adebayomoyin/myproject/blob/main/stroke-prediction/stroke_prediction.ipynb)

## Data

[Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) on Kaggle: 5,110 patients, 12 columns (age, hypertension, heart disease, average glucose level, BMI, smoking status and others). Only 249 patients (4.9%) had a stroke. The notebook downloads the data automatically with `kagglehub`.

## Steps

1. **Look at the data:** 201 missing BMI values, "Unknown" in 30% of smoking status, one "Other" gender row, 5 text columns.
2. **Clean:** dropped the id column and the single "Other" row, kept "Unknown" smoking as its own group, one-hot encoded the text columns.
3. **Split:** 80/20, stratified so both sets keep the same 4.9% stroke rate. Missing BMI filled with the training median only, to avoid leakage.
4. **Train:** logistic regression and random forest, both with balanced class weights.
5. **Evaluate:** against a baseline that always predicts "no stroke".

## Results (test set: 1,022 patients, 50 strokes)

| Model | Accuracy | Recall | Precision | Strokes missed |
|---|---|---|---|---|
| Always "no stroke" (baseline) | 95.1% | 0% | – | 50 |
| **Logistic regression** | 73.9% | **80%** | 13.5% | **10** |
| Random forest | 91.1% | 30% | 21.1% | 35 |

**Logistic regression is the better model for this problem.** The random forest has much higher accuracy, but it misses 35 of the 50 stroke patients. For screening, a missed stroke is the costly mistake, while a false alarm means an extra check-up, so recall matters more than accuracy.

## Limitations

A learning project on a small public dataset with only 249 stroke cases. It is not a medical tool.

## Tools

Python, pandas, scikit-learn, Google Colab
