# Amazon Review Sentiment Analysis with an LSTM

Predicts whether an Amazon food review is positive (4–5 stars) or negative (1–3 stars).

## Approach
- **Cleaning** – remove HTML, expand contractions, remove punctuation, stop words and short words.
- **Sequences** – keep the 500 most frequent words, pad/truncate reviews to 80 words (chosen from the length histogram).
- **Model** – word embedding (300 dimensions) → LSTM (500 units, recurrent dropout) → dense layer with L2 regularisation → dropout → sigmoid output.
- **Training** – Adam optimiser, binary cross-entropy, early stopping on validation loss.

## Fixes in this version
- **The model now outputs one prediction per review.** The LSTM had `return_sequences=True`, so it produced a
  prediction for every word position instead of a single positive/negative label. Re-run to get corrected accuracy.
- Labels are created in one clear step (`Score >= 4` → positive).
- Uses `tf-keras` so `Tokenizer` and `pad_sequences` work on current TensorFlow versions.
- Data path points to a `data/` folder; printing the first reviews no longer breaks after rows are dropped.

## How to run
Put `AmazonReviews.zip` (the Amazon Fine Food Reviews CSV, zipped, with `Score`, `Text` and `Summary` columns) in
`amazon-review-sentiment-lstm/data/` and run the notebook, ideally in Google Colab with a GPU.
