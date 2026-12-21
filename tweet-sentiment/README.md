# Tweet Classification: Detecting Racist or Sexist Tweets

Flags racist or sexist tweets (label 1) versus other tweets (label 0) using classical NLP and a Support Vector Machine.
Data: the [Analytics Vidhya Twitter dataset on Kaggle](https://www.kaggle.com/datasets/arkhoshghalb/twitter-sentiment-analysis-hatred-speech) (about 32,000 labelled tweets; contains offensive language).

## Approach
- **Cleaning** – lower-casing, link removal, `@handle` removal, punctuation and number removal, lemmatisation, stop-word removal.
- **Features** – TF-IDF vectors (sublinear term frequency).
- **Model** – RBF-kernel SVM with balanced class weights to handle class imbalance.
- **Evaluation** – accuracy and a confusion matrix on a stratified 30% validation split; predictions for the test set are written to `submission1.json`.

## Results
Run in Google Colab on 21 December 2026: **96.5% accuracy** on a stratified 30% validation split (about 9,600 tweets).
Only about 7% of tweets are labelled racist or sexist, so a model that always predicts "not" would already score about
93%. The confusion matrix in the notebook shows how many of the minority class the model actually catches, which is the
more useful measure here.

## Fixes in this version
- **Stop words are now actually removed.** The cleaning function checked the whole tweet instead of each word and
  returned the unfiltered text, so the stop-word step did nothing.
- `@handles` are now stripped (punctuation was previously removed before the tokenizer could detect them), and links are removed.
- Data paths point to a `data/` folder; results print when run as a script.

## How to run
Open `tweet_sentiment.ipynb` in Google Colab
([open in Colab](https://colab.research.google.com/github/adebayomoyin/myproject/blob/main/tweet-sentiment/tweet_sentiment.ipynb))
and run all cells. The dataset downloads automatically from a public copy, so no Kaggle login is needed. To run the script locally instead, from inside the
`tweet-sentiment` folder:

```bash
python tweet_sentiment.py
```
