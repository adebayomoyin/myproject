# Tweet Sentiment Classification

Classifies tweets by sentiment label using classical NLP and a Support Vector Machine.

## Approach
- **Cleaning** – lower-casing, link removal, `@handle` removal, punctuation and number removal, lemmatisation, stop-word removal.
- **Features** – TF-IDF vectors (sublinear term frequency).
- **Model** – RBF-kernel SVM with balanced class weights to handle class imbalance.
- **Evaluation** – accuracy and a confusion matrix on a stratified 30% validation split; predictions for the test set are written to `submission1.json`.

## Fixes in this version
- **Stop words are now actually removed.** The cleaning function checked the whole tweet instead of each word and
  returned the unfiltered text, so the stop-word step did nothing.
- `@handles` are now stripped (punctuation was previously removed before the tokenizer could detect them), and links are removed.
- Data paths point to a `data/` folder; results print when run as a script.

## How to run
Put `train.csv` (`id, tweet, label`) and `test.csv` (`id, tweet`) in `tweet-sentiment/data/`, then from inside the
`tweet-sentiment` folder:

```bash
python tweet_sentiment.py
```
