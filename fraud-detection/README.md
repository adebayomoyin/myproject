# Fraud Detection on Mobile Money Transactions

Final MSc project. Predicts whether a mobile-money transaction is fraudulent.

## Approach
1. **Exploratory analysis** – which transaction types, amounts and balance changes are linked to fraud.
2. **Class balancing** – equal numbers of fraud and non-fraud transactions.
3. **Preparation** – drop ID columns, encode transaction type, stratified 80/20 train/test split.
4. **Scaling and PCA** – standardise features and use PCA to remove the strong multicollinearity found with VIF.
5. **Models** – Decision Tree, Random Forest and linear SVM, compared with accuracy, precision/recall, ROC AUC and confusion matrices.
6. **Tuning** – 5-fold cross-validated search (randomised search over 20 settings for the Random Forest, full grid search for the Decision Tree), then a final test-set evaluation of the tuned models.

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
