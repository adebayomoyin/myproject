# Amazon Review Sentiment Analysis with an LSTM

Predicts whether an Amazon food review is positive (4–5 stars) or negative (1–3 stars).

## Approach
- **Cleaning** – remove HTML, expand contractions, remove punctuation, stop words and short words.
- **Sequences** – keep the 10,000 most frequent words, pad/truncate reviews to 80 words (chosen from the length histogram).
- **Model** – word embedding (128 dimensions, padding masked) → LSTM (128 units) → dense layer with L2 regularisation → dropout → sigmoid output.
- **Training** – Adam optimiser, binary cross-entropy, early stopping on validation loss.

## Results
Run in Google Colab (T4 GPU) on 21 December 2026, on 100,000 reviews, validated on a held-out 10%:

| Metric | Score |
|---|---|
| Accuracy | 87.4% |
| Baseline (always "positive") | 77.3% |
| Negative reviews: precision / recall | 0.78 / 0.62 |
| Positive reviews: precision / recall | 0.90 / 0.95 |

The model beats the baseline by 10 points. It still misses about 4 in 10 negative reviews, which is the main
thing to improve next (for example with class weights or pre-trained word embeddings).

## Fixes in this version
- **The model was not learning.** Its validation accuracy stayed at exactly 77.28%, the share of positive reviews,
  meaning it predicted "positive" for every review. Reviews were padded with zeros at the end, so the LSTM read
  dozens of zeros last and its final state carried almost no information. Padding now goes at the start, and the
  embedding masks the padding.
- Vocabulary raised from 500 to 10,000 words, and the embedding sized to match (it had 17 million weights for words
  the tokenizer never used).
- Smaller LSTM without recurrent dropout, so Colab's fast GPU version is used.
- Evaluation now prints the "always positive" baseline and precision/recall for each class.
- **The model now outputs one prediction per review.** The LSTM had `return_sequences=True`, so it produced a
  prediction for every word position instead of a single positive/negative label. Re-run to get corrected accuracy.
- Labels are created in one clear step (`Score >= 4` → positive).
- Uses `tf-keras` so `Tokenizer` and `pad_sequences` work on current TensorFlow versions.
- Data path points to a `data/` folder; printing the first reviews no longer breaks after rows are dropped.

## How to run
Open the notebook in Google Colab (badge at the top), choose a GPU runtime and run all cells. The data cell downloads
a public copy of the [Amazon Fine Food Reviews dataset](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews)
(no Kaggle login needed) and uses the first 100,000 reviews. To use your own copy, put `AmazonReviews.zip` in `amazon-review-sentiment-lstm/data/`.
