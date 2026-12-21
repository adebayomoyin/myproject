# Fraud Detection on Mobile Money Transactions

Final MSc project. Predicts whether a mobile-money transaction is fraudulent.

## Approach
1. **Exploratory analysis** – which transaction types, amounts and balance changes are linked to fraud.
2. **Class balancing** – equal numbers of fraud and non-fraud transactions.
3. **Preparation** – drop ID columns, encode transaction type, stratified 80/20 train/test split.
4. **Scaling and PCA** – standardise features and use PCA to remove the strong multicollinearity found with VIF.
5. **Models** – Decision Tree, Random Forest and linear SVM, compared with accuracy, precision/recall, ROC AUC and confusion matrices.
6. **Tuning** – 5-fold cross-validated search (randomised search over 20 settings for the Random Forest, full grid search for the Decision Tree), then a final test-set evaluation of the tuned models.

## Results
Run in Google Colab on 21 December 2026 on the full PaySim data (6.36 million transactions), balanced to
16,426 transactions (half fraud, half not) and tested on a held-out 20% (3,286 transactions):

| Model | Accuracy | ROC AUC |
|---|---|---|
| Random Forest (tuned) | 97.4% | 0.997 |
| Random Forest | 97.5% | 0.997 |
| Decision Tree (tuned) | 96.2% | 0.980 |
| Linear SVM | 87.7% | – |

Because the test set is balanced, guessing would score 50%. The Random Forest catches 98% of fraud cases with 97%
precision. These scores are on balanced data; in real use fraud is about 0.13% of transactions, so precision
would be much lower and the decision threshold would need tuning.

## Fixes in this version
- **Test data now goes through the same scaling and PCA as the training data.** Previously the models were trained
  on scaled, PCA-transformed data but tested on raw data, which made results unreliable (the Random Forest predicted
  only one class). Re-run the notebook to get corrected results.
- The balanced dataset is saved to a new file instead of overwriting the original data.
- Stratified train/test split; PCA components are named `PC1`–`PC7`.
- Removed `max_features='auto'`, which recent scikit-learn no longer accepts.
- "% of balance lost" is now a real percentage; removed a cell that had no effect.

## How to run
Open `fraud_detection.ipynb` in Google Colab (badge at the top) and run all cells. The data cell downloads a
public copy of the [PaySim dataset](https://www.kaggle.com/datasets/ealaxi/paysim1) automatically, with no Kaggle login needed. To use your own
copy, put `fraudDetection.csv` in `fraud-detection/data/` first.
